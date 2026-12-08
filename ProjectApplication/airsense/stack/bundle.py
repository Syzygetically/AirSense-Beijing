"""Loading and running the stacked models.

Model files are pickles. ``load_bundle`` resolves only the 22 exact
(module, name) pairs in ``ALLOWED_GLOBALS``, reads object arrays only
when they hold text and refuses compressed files. The server checks the
SHA-256 in ``configs/stack.lock.json`` before unpickling.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import io
import logging
import pickle
import threading
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from airsense.stack.contract import FEATURES, POLLUTANTS, STATIONS
from airsense.stack.runtime import StackUnavailable, require_xgboost

log = logging.getLogger(__name__)

LOCK_NAME = "stack.lock.json"
MEMBERS: tuple[str, ...] = ("hgb", "xgb", "cat")
BUNDLE_KEYS: frozenset[str] = frozenset(
    {*MEMBERS, "ridge", "features", "station_categories"}
)
PINNED_LIBRARIES: tuple[str, ...] = (
    "scikit-learn",
    "xgboost",
    "catboost",
    "numpy",
    "joblib",
)
ARRAY_WRAPPER: tuple[str, str] = ("joblib.numpy_pickle", "NumpyArrayWrapper")
ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ARRAY_WRAPPER,
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.random._pcg64", "PCG64"),
        ("numpy.random._pickle", "__bit_generator_ctor"),
        ("numpy.random._pickle", "__generator_ctor"),
        ("numpy.random.bit_generator", "SeedSequence"),
        ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"),
        ("sklearn._loss._loss", "CyHalfSquaredError"),
        ("sklearn._loss.link", "IdentityLink"),
        ("sklearn._loss.link", "Interval"),
        ("sklearn._loss.loss", "HalfSquaredError"),
        ("sklearn.ensemble._hist_gradient_boosting.binning", "_BinMapper"),
        (
            "sklearn.ensemble._hist_gradient_boosting.gradient_boosting",
            "HistGradientBoostingRegressor",
        ),
        (
            "sklearn.ensemble._hist_gradient_boosting.predictor",
            "TreePredictor",
        ),
        ("sklearn.linear_model._ridge", "Ridge"),
        ("xgboost.core", "Booster"),
        ("xgboost.sklearn", "XGBRegressor"),
        ("catboost.core", "CatBoostRegressor"),
    }
)
"""Exact (module, name) pairs of every name the model files reference.

A prefix rule such as "anything in numpy" is not enough: the pickle
protocol resolves dotted names, so ``("sklearn", "os.system")`` would
pass it. A delivery that needs another class is refused with its name;
add the pair here after reading what it is.
"""


def bundle_filename(pollutant: str) -> str:
    return f"stack_{pollutant}.joblib"


def sha256_file(path: Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def installed_versions(
    names: Iterable[str] = PINNED_LIBRARIES,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


class BundleEntry(BaseModel):
    file: str
    sha256: str
    bytes: int
    ridge_coef: list[float] = Field(
        description="blend weights for hgb, xgb, cat"
    )
    ridge_intercept: float
    rounds: dict[str, int] = Field(
        default_factory=dict, description="trees used per member"
    )


class DataEntry(BaseModel):
    sha256: str
    bytes: int
    rows: int | None = None


class StackLock(BaseModel):
    """Which model files the server may load, and their provenance."""

    version: str
    imported_at: str
    source: str = Field(
        description="folder name and notebook the bundles came from"
    )
    libraries: dict[str, str] = Field(
        description="library versions the bundles were vetted with"
    )
    features: list[str]
    bundles: dict[str, BundleEntry]
    data: dict[str, DataEntry] = Field(default_factory=dict)
    globals_seen: list[str] = Field(
        default_factory=list,
        description="every name the six pickles reference (informational)",
    )
    parity: dict[str, Any] = Field(
        default_factory=dict,
        description="recomputed vs saved notebook predictions at import",
    )
    skill: dict[str, Any] = Field(
        default_factory=dict,
        description="airsense.stack.skill.skill_tables on the test half-year",
    )

    @classmethod
    def read(cls, path: Path) -> StackLock:
        if not path.exists():
            raise StackUnavailable(
                f"{path} is missing: run "
                "`airsense stack import --from <>` first"
            )
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(path.name + ".tmp")
        staged.write_text(
            self.model_dump_json(indent=1) + "\n", encoding="utf-8"
        )
        staged.replace(path)
        return path


def load_bundle(
    data: bytes,
    name: str,
    *,
    allowed: frozenset[tuple[str, str]] = ALLOWED_GLOBALS,
) -> tuple[Any, list[str]]:
    """Unpickle one model file, resolving only the names in ``allowed``.

    Returns the object and the sorted names it used. Object arrays go
    through the same list and must hold text.
    """
    from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler

    seen: set[str] = set()

    def check(module: str, global_name: str) -> None:
        if (module, global_name) not in allowed:
            raise StackUnavailable(
                f"{name} references {module}.{global_name}, which is not on "
                "the list of names a model file may use "
                "(airsense.stack.bundle.ALLOWED_GLOBALS)"
            )
        seen.add(f"{module}.{global_name}")

    class Nested(pickle.Unpickler):
        def find_class(self, module: str, global_name: str) -> Any:
            check(module, global_name)
            return super().find_class(module, global_name)

    class ListedArrayWrapper(NumpyArrayWrapper):  # type: ignore[misc]
        def read(self, unpickler: Any, *args: Any, **kwargs: Any) -> Any:
            if not getattr(self.dtype, "hasobject", True):
                return super().read(unpickler, *args, **kwargs)
            array = Nested(unpickler.file_handle).load()
            if not isinstance(array, np.ndarray) or not all(
                isinstance(item, str) for item in array.ravel()
            ):
                raise StackUnavailable(
                    f"{name} holds an array of Python objects other than "
                    "text: not a model file"
                )
            return array

    class Vetting(NumpyUnpickler):  # type: ignore[misc]
        def find_class(self, module: str, global_name: str) -> Any:
            check(module, global_name)
            if (module, global_name) == ARRAY_WRAPPER:
                return ListedArrayWrapper
            return super().find_class(module, global_name)

    if data[:1] != b"\x80":
        raise StackUnavailable(f"{name} is not an uncompressed joblib pickle")
    params = inspect.signature(NumpyUnpickler.__init__).parameters
    kwargs = (
        {"ensure_native_byte_order": True}
        if "ensure_native_byte_order" in params
        else {}
    )
    obj = Vetting(name, io.BytesIO(data), **kwargs).load()
    return obj, sorted(seen)


def check_bundle(pollutant: str, bundle: Any) -> None:
    """Structural checks shared by the import and the server."""
    if not isinstance(bundle, dict) or set(bundle) != BUNDLE_KEYS:
        raise StackUnavailable(
            f"{pollutant}: bundle must be a dict with keys "
            f"{sorted(BUNDLE_KEYS)}"
        )
    if list(bundle["features"]) != list(FEATURES):
        raise StackUnavailable(
            f"{pollutant}: the bundle's feature list differs from "
            "airsense.stack.contract.FEATURES"
        )
    if list(bundle["station_categories"]) != list(STATIONS):
        raise StackUnavailable(
            f"{pollutant}: the bundle's station codes differ from "
            "airsense.stack.contract.STATIONS"
        )
    for member in (*MEMBERS, "ridge"):
        if not hasattr(bundle[member], "predict"):
            raise StackUnavailable(
                f"{pollutant}: member {member!r} has no predict method"
            )
    coef = np.asarray(bundle["ridge"].coef_, dtype="float64").ravel()
    if coef.shape != (len(MEMBERS),) or (coef < 0).any():
        raise StackUnavailable(
            f"{pollutant}: the blender needs three non-negative weights"
        )


def _minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def check_libraries(lock: StackLock) -> list[str]:
    """Raise if scikit-learn's major.minor differs; warn about the rest.

    scikit-learn's tree pickles are not portable across minor versions.
    """
    warnings: list[str] = []
    current = installed_versions(lock.libraries)
    for name, wanted in lock.libraries.items():
        have = current[name]
        if have == wanted:
            continue
        message = (
            f"{name} {have} is installed; "
            f"the bundles were vetted with {wanted}"
        )
        if name == "scikit-learn" and _minor(have) != _minor(wanted):
            raise StackUnavailable(message + " (install the matching version)")
        if _minor(have) != _minor(wanted):
            warnings.append(message)
    return warnings


class StackForecaster:
    """The six stacked models behind one ``predict``."""

    def __init__(
        self,
        bundles: Mapping[str, Mapping[str, Any]],
        *,
        version: str = "unversioned",
        lock: StackLock | None = None,
    ) -> None:
        missing = [p for p in POLLUTANTS if p not in bundles]
        if missing:
            raise StackUnavailable(f"no bundle for {missing}")
        for pollutant in POLLUTANTS:
            check_bundle(pollutant, bundles[pollutant])
        self.bundles = {p: dict(bundles[p]) for p in POLLUTANTS}
        self.version = version
        self.lock = lock
        self._guard = threading.Lock()

    @classmethod
    def load(cls, directory: Path, lock: StackLock) -> StackForecaster:
        """Load the six files named in ``lock`` from ``directory``.

        Each file is read once, so the bytes hashed are those unpickled.
        """
        require_xgboost()
        for warning in check_libraries(lock):
            log.warning("%s", warning)
        if list(lock.features) != list(FEATURES):
            raise StackUnavailable(
                "the lock file's feature list differs from the contract"
            )
        bundles: dict[str, Any] = {}
        for pollutant in POLLUTANTS:
            entry = lock.bundles.get(pollutant)
            if entry is None:
                raise StackUnavailable(
                    f"the lock file has no entry for {pollutant}"
                )
            path = directory / entry.file
            if not path.exists():
                raise StackUnavailable(
                    f"{path} is missing: run "
                    "`airsense stack import --from <>`"
                )
            data = path.read_bytes()
            if (
                len(data) != entry.bytes
                or hashlib.sha256(data).hexdigest() != entry.sha256
            ):
                raise StackUnavailable(
                    f"{path.name} does not match its checksum in {LOCK_NAME}; "
                    " run "
                    "`airsense stack import` and review the lock diff"
                )
            bundles[pollutant], _ = load_bundle(data, path.name)
        log.info(
            "stacked forecaster %s loaded from %s", lock.version, directory
        )
        return cls(bundles, version=lock.version, lock=lock)

    def _check_matrix(self, X: pd.DataFrame) -> None:
        if list(X.columns) != list(FEATURES):
            raise ValueError(
                "X must have the contract's 73 columns in training order"
            )

    def predict_members(
        self, X: pd.DataFrame, pollutant: str, *, threads: int | None = None
    ) -> pd.DataFrame:
        """Clipped member and stacked forecasts for one pollutant.

        ``threads`` caps OpenMP threads: a few rows run fastest on one.
        """
        self._check_matrix(X)
        bundle = self.bundles[pollutant]
        if len(X) == 0:
            return pd.DataFrame(
                columns=[*MEMBERS, "stack"], index=X.index, dtype="float64"
            )
        if threads is None:
            limit: Any = nullcontext()
        else:
            from threadpoolctl import threadpool_limits

            limit = threadpool_limits(limits=threads, user_api="openmp")
        with self._guard, limit:
            base = np.column_stack(
                [
                    np.clip(
                        np.asarray(bundle[m].predict(X), dtype="float64"),
                        0.0,
                        None,
                    )
                    for m in MEMBERS
                ]
            )
            stack = np.clip(
                np.asarray(bundle["ridge"].predict(base), dtype="float64"),
                0.0,
                None,
            )
        out = pd.DataFrame(base, columns=list(MEMBERS), index=X.index)
        out["stack"] = stack
        return out

    def predict(
        self,
        X: pd.DataFrame,
        pollutants: Iterable[str] = POLLUTANTS,
        *,
        chunk_rows: int = 200_000,
        threads: int | None = None,
    ) -> pd.DataFrame:
        """Stacked forecasts (ug/m3, CO too), a column per pollutant."""
        self._check_matrix(X)
        wanted = list(pollutants)
        parts: dict[str, list[np.ndarray]] = {
            pollutant: [] for pollutant in wanted
        }
        for start in range(0, len(X), chunk_rows):
            part = X.iloc[start : start + chunk_rows]
            for pollutant in wanted:
                members = self.predict_members(
                    part, pollutant, threads=threads
                )
                parts[pollutant].append(members["stack"].to_numpy())
        return pd.DataFrame(
            {
                p: np.concatenate(v) if v else np.empty(0, dtype="float64")
                for p, v in parts.items()
            },
            index=X.index,
        )
