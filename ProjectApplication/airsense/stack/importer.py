"""``airsense stack import``: bring the models into the app."""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airsense.config import Settings
from airsense.stack.archive import feature_tables
from airsense.stack.bundle import (
    MEMBERS,
    BundleEntry,
    DataEntry,
    StackForecaster,
    StackLock,
    bundle_filename,
    check_bundle,
    installed_versions,
    load_bundle,
    sha256_file,
)
from airsense.stack.contract import FEATURES, POLLUTANTS, design_matrix
from airsense.stack.dataset import (
    MASK_CSV,
    MASTER_CSV,
    MODELS_DIR,
    NOTEBOOK,
    PREDICTIONS_CSV,
    read_team_master,
    write_master,
)
from airsense.stack.runtime import StackUnavailable, require_xgboost
from airsense.stack.skill import read_test_predictions, skill_tables

log = logging.getLogger(__name__)

PARITY_ATOL = 1e-6  # ug/m3; observed differences are of the order of 1e-12


def _rounds(bundle: dict[str, Any]) -> dict[str, int]:
    """Trees each member uses at prediction time (informational)."""
    out: dict[str, int] = {}
    probes: dict[str, Callable[[Any], int]] = {
        "hgb": lambda m: int(m.n_iter_),
        "xgb": lambda m: int(m.best_iteration) + 1,
        "cat": lambda m: int(m.tree_count_),
    }
    for member in MEMBERS:
        try:
            out[member] = probes[member](bundle[member])
        except Exception:  # a member without that attribute: leave it out
            continue
    return out


def check_parity(
    forecaster: StackForecaster,
    master: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    rows: int = 20_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Recompute a random sample of the notebook's test predictions.

    Raises when any pollutant differs by more than ``PARITY_ATOL``.
    """
    sample = predictions.sample(
        n=min(rows, len(predictions)), random_state=seed
    )
    keys = sample[["station", "issue_time", "horizon"]].reset_index(drop=True)
    issue, target = feature_tables(master)
    X, servable = design_matrix(issue, target, keys)
    if not servable.all():
        raise StackUnavailable(
            f"{int((~servable).sum())} sampled rows of {PREDICTIONS_CSV} "
            f"cannot be rebuilt from {MASTER_CSV}: the two files do not "
            "belong together"
        )
    ours = forecaster.predict(X)
    worst: dict[str, float] = {}
    for pollutant in POLLUTANTS:
        theirs = sample[f"pred_{pollutant}"].to_numpy(dtype="float64")
        worst[pollutant] = float(
            np.max(np.abs(ours[pollutant].to_numpy() - theirs))
        )
    if max(worst.values()) > PARITY_ATOL:
        raise StackUnavailable(
            "forecasts recomputed by the app differ from the notebook's "
            "saved predictions (largest absolute difference per "
            f"pollutant: {worst}); the feature contract in "
            "airsense/stack/contract.py no longer matches the notebook"
        )
    return {
        "rows": len(sample),
        "seed": seed,
        "max_abs_diff": worst,
        "tolerance": PARITY_ATOL,
    }


MASTER_KEY = "interim/team_master.parquet"
"""Lock entry of the app's Parquet copy of the cleaned table.

``airsense stack archive`` checks it, so forecasts are never archived
from a table of another delivery.
"""


def _inside(path: Path, folder: Path) -> bool:
    """True when ``path`` is ``folder`` or lies in it.

    Parents are compared as files, not strings: ``models`` and
    ``Models`` are one folder on a case-insensitive volume.
    """
    for candidate in (path, *path.absolute().parents):
        if candidate.exists() and os.path.samefile(candidate, folder):
            return True
    return False


def _replace_bytes(data: bytes, destination: Path) -> None:
    """Write ``data`` to a temp file, then rename it into place."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(destination.name + ".tmp")
    staged.write_bytes(data)
    staged.chmod(0o644)
    staged.replace(destination)


def import_team_folder(
    team_dir: Path,
    settings: Settings,
    *,
    progress: Callable[[str], None] | None = None,
    parity_rows: int = 20_000,
) -> StackLock:
    """Run the import and return the lock it wrote."""
    say = progress or (lambda _message: None)
    team_dir = team_dir.expanduser().resolve()
    if not team_dir.is_dir():
        raise StackUnavailable(f"{team_dir} is not a folder")
    for target in (settings.stack_path, settings.team_master_path):
        if _inside(target, team_dir):
            raise StackUnavailable(
                f"{target} lies inside the folder, which is only read: "
                "run the import from the repository folder (or point "
                "AIRSENSE_DATA_DIR / AIRSENSE_STACK_DIR elsewhere)"
            )
    sources = {
        p: team_dir / MODELS_DIR / bundle_filename(p) for p in POLLUTANTS
    }
    needed = [
        *sources.values(),
        *(team_dir / f for f in (MASTER_CSV, MASK_CSV, PREDICTIONS_CSV)),
    ]
    absent = [str(p.relative_to(team_dir)) for p in needed if not p.exists()]
    if absent:
        raise StackUnavailable(f"{team_dir} lacks {absent}")
    require_xgboost()

    # 1. Check everything; nothing of the app is replaced yet.
    master = read_team_master(team_dir)
    say(
        f"cleaned table: {len(master):,} rows, derived inputs and split dates "
        "as in the contract"
    )
    bundles: dict[str, Any] = {}
    payloads: dict[str, bytes] = {}
    entries: dict[str, BundleEntry] = {}
    seen: set[str] = set()
    for pollutant, source in sources.items():
        data = source.read_bytes()
        bundle, used = load_bundle(data, source.name)
        check_bundle(pollutant, bundle)
        bundles[pollutant], payloads[pollutant] = bundle, data
        seen.update(used)
        ridge = bundle["ridge"]
        entries[pollutant] = BundleEntry(
            file=source.name,
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
            ridge_coef=[float(c) for c in np.asarray(ridge.coef_).ravel()],
            ridge_intercept=float(np.asarray(ridge.intercept_).ravel()[0]),
            rounds=_rounds(bundle),
        )
        say(f"{pollutant}: vetted ({len(data) / 1e6:.1f} MB)")

    newest = max(source.stat().st_mtime for source in sources.values())
    stamp = dt.datetime.fromtimestamp(newest, dt.UTC).strftime("%Y%m%d")
    joined = "".join(entries[p].sha256 for p in POLLUTANTS).encode()
    version = f"team-stack-{stamp}-{hashlib.sha256(joined).hexdigest()[:8]}"
    forecaster = StackForecaster(bundles, version=version)

    predictions = read_test_predictions(team_dir)
    parity = check_parity(forecaster, master, predictions, rows=parity_rows)
    say(
        f"parity with the notebook on {parity['rows']:,} saved predictions: "
        f"largest difference {max(parity['max_abs_diff'].values()):.1e} ug/m3"
    )
    skill = skill_tables(predictions, master)

    data_entries: dict[str, DataEntry] = {}
    for relative, rows in (
        (MASTER_CSV, len(master)),
        (MASK_CSV, len(master)),
        (PREDICTIONS_CSV, len(predictions)),
        (NOTEBOOK, None),
    ):
        path = team_dir / relative
        if path.exists():
            data_entries[relative] = DataEntry(
                sha256=sha256_file(path), bytes=path.stat().st_size, rows=rows
            )

    # 2. Every check passed: replace the app's copies, the lock last.
    for pollutant in POLLUTANTS:
        _replace_bytes(
            payloads[pollutant], settings.stack_path / entries[pollutant].file
        )
    table_path = write_master(master, settings.team_master_path)
    data_entries[MASTER_KEY] = DataEntry(
        sha256=sha256_file(table_path),
        bytes=table_path.stat().st_size,
        rows=len(master),
    )
    say(f"model files -> {settings.stack_path}; cleaned table -> {table_path}")
    lock = StackLock(
        version=version,
        imported_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        source=f"{team_dir.name}/{NOTEBOOK}",
        libraries=installed_versions(),
        features=list(FEATURES),
        bundles=entries,
        data=data_entries,
        globals_seen=sorted(seen),
        parity=parity,
        skill=skill,
    )
    lock.write(settings.stack_lock_path)
    say(f"lock written: {settings.stack_lock_path} ({version})")
    return lock


def check_master_copy(settings: Settings, lock: StackLock) -> None:
    """Refuse a table copy that does not belong to ``lock``.

    That happens after a refused or half-finished import.
    """
    entry = lock.data.get(MASTER_KEY)
    path = settings.team_master_path
    if not path.exists() or entry is None or sha256_file(path) != entry.sha256:
        raise StackUnavailable(
            f"{path} is missing or does not belong to {lock.version}: "
            "run `airsense stack import --from <>` again"
        )
