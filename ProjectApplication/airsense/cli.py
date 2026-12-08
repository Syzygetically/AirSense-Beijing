"""Command line: download, build, era5, stack, export and serve."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from airsense.config import get_settings, load_data_spec
from airsense.data.download import download_stations
from airsense.data.era5 import fetch_all_stations, station_coordinates
from airsense.data.load import load_stations, write_interim
from airsense.data.validate import DataValidationError, validate_stations
from airsense.stack.runtime import StackUnavailable, restart_with_openmp

console = Console()
# commands that load the models; on macOS they may restart once
# (stack.runtime)
OPENMP_COMMANDS = frozenset({"serve", "stack", "backtest"})


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False)],
    )


def cmd_download(args: argparse.Namespace) -> int:
    settings = get_settings()
    spec = load_data_spec()
    files = download_stations(
        settings.data_dir,
        spec,
        force=args.force,
        from_dir=Path(args.from_dir) if args.from_dir else None,
    )
    stations_dir = settings.data_dir / spec.raw.stations_dir
    console.print(
        f"[green]{len(files)} raw station files ready in {stations_dir}"
    )
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    settings = get_settings()
    spec = load_data_spec()
    df = load_stations(settings.data_dir / spec.raw.stations_dir, spec)
    try:
        report = validate_stations(df, spec, strict=True)
    except DataValidationError as exc:
        console.print(f"[red]validation failed:\n{exc}")
        return 1
    for warning in report.warnings:
        console.print(f"[yellow]warning: {warning}")
    path = write_interim(df, settings.data_dir, spec)
    console.print(
        f"[green]wrote {path}: {len(df):,} rows x {len(df.columns)} columns"
    )
    return 0


def cmd_era5(args: argparse.Namespace) -> int:
    settings = get_settings()
    spec = load_data_spec()
    out_dir = settings.raw_dir / "era5"
    files = fetch_all_stations(
        station_coordinates(settings.external_dir),
        out_dir,
        spec.period.start[:10],
        spec.period.end[:10],
        skip_existing=not args.force,
    )
    console.print(f"[green]{len(files)} ERA5 station files in {out_dir}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from airsense.app.export import export_explorer

    out, n_files = export_explorer(
        args.start,
        args.end,
        out_dir=Path(args.out) if args.out else None,
    )
    console.print(
        f"[green]{n_files} day files, stations.json and meta.json in {out}"
    )
    return 0


def cmd_stack_import(args: argparse.Namespace) -> int:
    from airsense.stack.archive import DEFAULT_LEADS
    from airsense.stack.importer import import_team_folder

    lock = import_team_folder(
        Path(args.source), get_settings(), progress=console.print
    )
    pm25 = lock.skill["pollutants"]["PM2.5"]
    errors = ", ".join(
        f"{pm25[str(h)]['mae']:.1f} ug/m3 at {h} h" for h in DEFAULT_LEADS
    )
    console.print(
        f"[green]{lock.version}: test MAE of PM2.5 {errors}; next: "
        "`airsense stack archive`, then `airsense export`"
    )
    return 0


def cmd_stack_archive(args: argparse.Namespace) -> int:
    from airsense.stack.archive import (
        DEFAULT_LEADS,
        archive_forecasts,
        write_archive,
    )
    from airsense.stack.bundle import StackForecaster, StackLock
    from airsense.stack.dataset import load_master
    from airsense.stack.importer import check_master_copy

    settings = get_settings()
    lock = StackLock.read(settings.stack_lock_path)
    check_master_copy(settings, lock)
    forecaster = StackForecaster.load(settings.stack_path, lock)
    master = load_master(settings.team_master_path)
    table = archive_forecasts(
        master, forecaster, list(DEFAULT_LEADS), progress=console.print
    )
    path = write_archive(table, settings.stack_archive_path)
    console.print(
        f"[green]{len(table):,} forecasts ({lock.version}) -> {path}"
    )
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from airsense.app.backtest import run
    from airsense.stack.archive import DEFAULT_LEADS

    result = run(
        get_settings(),
        load_data_spec(),
        out_dir=Path(args.out) if args.out else None,
        force=args.force,
        progress=console.print,
    )
    for name, by_lead in result["scores"].items():
        cells = [
            f"{h} h {s['mae']:.0f} (persistence {s['persistence_mae']:.0f})"
            for h, s in by_lead.items()
            if int(h) in DEFAULT_LEADS
        ]
        console.print(f"{name}: MAE ug/m3 " + ", ".join(cells))
    console.print(
        f"[green]{result['days']} day files and meta.json in "
        f"{result['out_dir']}"
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "airsense.app.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airsense", description="AirSense Beijing"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_download = sub.add_parser(
        "download", help="fetch the UCI archive into data/raw/stations"
    )
    p_download.add_argument(
        "--force", action="store_true", help="re-download even if files exist"
    )
    p_download.add_argument(
        "--from-dir", help="copy matching CSVs from a local folder instead"
    )
    p_download.set_defaults(func=cmd_download)

    p_build = sub.add_parser(
        "build",
        help="validate raw files and write data/interim/stations.parquet",
    )
    p_build.set_defaults(func=cmd_build)

    p_era5 = sub.add_parser(
        "era5",
        help="fetch the ERA5 archive of every station into data/raw/era5",
    )
    p_era5.add_argument(
        "--force",
        action="store_true",
        help="re-fetch stations that already exist",
    )
    p_era5.set_defaults(func=cmd_era5)

    p_exp = sub.add_parser(
        "export", help="write the day files of the web explorer"
    )
    p_exp.add_argument("--start", required=True, help="YYYY-MM-DD")
    p_exp.add_argument("--end", required=True, help="YYYY-MM-DD")
    p_exp.add_argument(
        "--out", help="output directory (default web/public/data)"
    )
    p_exp.set_defaults(func=cmd_export)

    p_stack = sub.add_parser("stack", help="the stacked forecaster")
    stack_sub = p_stack.add_subparsers(dest="stack_command", required=True)
    p_import = stack_sub.add_parser(
        "import",
        help="vet and copy the model files, check parity, "
        "write the lock",
    )
    p_import.add_argument(
        "--from",
        dest="source",
        required=True,
        help="the folder (it is only read)",
    )
    p_import.set_defaults(func=cmd_stack_import)
    p_archive = stack_sub.add_parser(
        "archive",
        help="forecasts for every hour of 2013-2017, 3 h and 24 h ahead",
    )
    p_archive.set_defaults(func=cmd_stack_archive)

    p_test = sub.add_parser(
        "backtest",
        help="forecast March 2017 - February 2018 and score it against "
        "the station readings (the explorer's Test mode)",
    )
    p_test.add_argument(
        "--out", help="output directory (default web/public/data/test)"
    )
    p_test.add_argument(
        "--force",
        action="store_true",
        help="forecast again even if this model's forecasts are on disk "
        "(after `make stack-maps`)",
    )
    p_test.set_defaults(func=cmd_backtest)

    p_serve = sub.add_parser(
        "serve", help="run the FastAPI backend (/now, /forecast, /chat)"
    )
    p_serve.add_argument(
        "--host", default="127.0.0.1", help="default %(default)s"
    )
    p_serve.add_argument(
        "--port", type=int, default=8000, help="default %(default)s"
    )
    p_serve.add_argument(
        "--reload", action="store_true", help="auto-reload on code changes"
    )
    p_serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if argv is None and args.command in OPENMP_COMMANDS:
        # replaces the process once on macOS without libomp
        restart_with_openmp()
    _configure_logging(args.verbose)
    try:
        result: int = args.func(args)
    except StackUnavailable as exc:
        console.print(f"[red]{exc}")
        return 1
    return result


if __name__ == "__main__":
    sys.exit(main())
