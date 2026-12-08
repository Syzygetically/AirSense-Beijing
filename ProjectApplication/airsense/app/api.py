"""FastAPI backend: ``/health``, ``/now``, ``/forecast`` and ``/chat``.

Keys stay on the server; logs keep a question's hash, never its text.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from airsense import __version__
from airsense.app.bias import QuantileMap, StationMap
from airsense.app.chat import ChatService
from airsense.app.forecast import LiveForecaster
from airsense.app.history import HistoricalContext
from airsense.app.live import (
    FixtureSource,
    LiveSource,
    LiveUnavailable,
    SnapshotSource,
)
from airsense.app.today import forecast_records, now_record
from airsense.config import DataSpec, Settings, get_settings, load_data_spec
from airsense.data.era5 import station_coordinates
from airsense.stack.runtime import StackUnavailable

log = logging.getLogger(__name__)

# ChatRequest field limits bound the useful size far below this
MAX_BODY_BYTES = 32 * 1024


def _whole_characters(value: Any) -> Any:
    """Drop lone surrogates (half an emoji), which are invalid UTF-8."""
    return (
        value.encode("utf-8", "ignore").decode("utf-8")
        if isinstance(value, str)
        else value
    )


class ChatTurn(BaseModel):
    """One earlier turn; ``ChatService.messages`` drops empty ones."""

    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=2000)

    _clean = field_validator("content", mode="before")(_whole_characters)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)

    _clean = field_validator("question", mode="before")(_whole_characters)


def build_components(
    settings: Settings, spec: DataSpec
) -> tuple[
    SnapshotSource,
    LiveForecaster | None,
    HistoricalContext | None,
    dict[str, str],
]:
    """Snapshot source, forecaster, history and station name aliases."""
    coords = station_coordinates(settings.external_dir)
    aliases = {
        str(row.get("name_zh", "")): str(name)
        for name, row in coords.iterrows()
        if row.get("name_zh")
    }
    source: SnapshotSource
    if settings.live_fixture is not None:
        source = FixtureSource(settings.live_fixture)
        log.warning(
            "serving the frozen capture %s instead of Open-Meteo",
            settings.live_fixture,
        )
    else:
        token = settings.waqi_token
        source = LiveSource(
            coords,
            ttl_s=settings.snapshot_ttl_s,
            waqi_token=token.get_secret_value() if token else None,
        )
        if token is None:
            log.warning(
                "no AIRSENSE_WAQI_TOKEN: live mode shows the CAMS field "
                "instead of the stations' measurements"
            )
    qmap = (
        QuantileMap.load(settings.bias_map_path)
        if settings.bias_map_path.exists()
        else None
    )
    if qmap is None:
        log.warning(
            "no quantile map at %s; forecast inputs are not bias-corrected",
            settings.bias_map_path,
        )
    station_map = (
        StationMap.load(settings.station_map_path)
        if settings.station_map_path.exists()
        else None
    )
    if station_map is None:
        log.warning(
            "no station map at %s; forecast weather is not mapped to the "
            "station instruments",
            settings.station_map_path,
        )
    forecaster: LiveForecaster | None
    try:
        forecaster = LiveForecaster.load(
            settings, spec, qmap=qmap, station_map=station_map
        )
    except StackUnavailable as exc:
        log.warning(
            "forecaster unavailable (%s); model values and tools are disabled",
            exc,
        )
        forecaster = None
    history = HistoricalContext.from_data_dir(settings.data_dir, spec)
    return source, forecaster, history, aliases


def _sse(event: str, payload: Any) -> str:
    return (
        f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    )


def create_app(
    settings: Settings | None = None,
    *,
    source: SnapshotSource | None = None,
    forecaster: LiveForecaster | None = None,
    history: HistoricalContext | None = None,
    client: Any = None,
    spec: DataSpec | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    spec = spec or load_data_spec()
    if source is None:
        source, loaded_forecaster, loaded_history, aliases = build_components(
            settings, spec
        )
        forecaster = forecaster or loaded_forecaster
        history = history or loaded_history
    else:
        aliases = {}
    chat = ChatService(
        settings,
        spec,
        source=source,
        forecaster=forecaster,
        history=history,
        client=client,
        aliases=aliases,
    )

    app = FastAPI(title="AirSense Beijing API", version=__version__)
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limited(
        request: Request, exc: RateLimitExceeded
    ) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={"detail": f"rate limit exceeded: {exc.detail}"},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["content-type"],
    )

    @app.middleware("http")
    async def _cap_body(request: Request, call_next: Any) -> Any:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413, content={"detail": "request body too large"}
            )
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        snapshot_age: float | None = None
        snapshot_now: str | None = None
        try:
            snap = source.get()
            snapshot_age, snapshot_now = (
                round(snap.age_seconds()),
                snap.now.isoformat(),
            )
        except LiveUnavailable:
            pass
        return {
            "status": "ok",
            "version": __version__,
            "model_run": forecaster.version if forecaster else None,
            "bias_corrected": bool(forecaster and forecaster.qmap is not None),
            "station_mapped": bool(
                forecaster and forecaster.station_map is not None
            ),
            "history_loaded": history is not None,
            "snapshot_now": snapshot_now,
            "snapshot_age_s": snapshot_age,
            "chat_backend": chat.backend,
            "chat_available": chat.available,
            "claude_model": settings.claude_model,
            "chat_used_today": chat.counter.used_today,
            "chat_daily_cap": settings.chat_daily_cap,
        }

    @app.get("/now")
    def now() -> dict[str, Any]:
        try:
            snap = source.get()
        except LiveUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return now_record(snap, forecaster, spec)

    @app.get("/forecast")
    def forecast(hours: int = 24) -> dict[str, Any]:
        if not 1 <= hours <= 72:
            raise HTTPException(
                status_code=422, detail="hours must be between 1 and 72"
            )
        try:
            snap = source.get()
        except LiveUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return forecast_records(snap, forecaster, spec, hours=hours)

    def _check_chat() -> None:
        if not chat.available:
            raise HTTPException(
                status_code=503,
                detail="chat disabled: set ANTHROPIC_API_KEY on the server "
                "(or AIRSENSE_CHAT_BACKEND=mock for a tool-only demo)",
            )
        if not chat.counter.take():
            raise HTTPException(
                status_code=429,
                detail="daily question cap reached; try tomorrow",
            )

    @app.post("/chat")
    @limiter.limit(settings.chat_rate_limit)
    def chat_endpoint(request: Request, body: ChatRequest) -> dict[str, Any]:
        _check_chat()
        history_turns = [(t.role, t.content) for t in body.history]
        try:
            result = chat.answer(body.question, history_turns)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return result.to_dict()

    @app.post("/chat/stream")
    @limiter.limit(settings.chat_rate_limit)
    def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
        _check_chat()
        history_turns = [(t.role, t.content) for t in body.history]

        def events() -> Iterator[str]:
            try:
                for kind, payload in chat.stream(body.question, history_turns):
                    if kind == "done":
                        yield _sse("done", payload.to_dict())
                    elif kind == "text":
                        yield _sse("text", {"text": payload})
                    else:
                        yield _sse(kind, payload)
            # the stream is already open: report instead of a 500
            except Exception as exc:
                log.exception("chat stream failed")
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    return app
