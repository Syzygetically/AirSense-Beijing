"""Fetch or copy the raw UCI station files and verify checksums."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import zipfile
from fnmatch import fnmatch
from pathlib import Path

import requests

from airsense.config import DataSpec

log = logging.getLogger(__name__)

CHECKSUMS_NAME = "CHECKSUMS"
DOWNLOAD_TIMEOUT_S = 120


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_checksums(files: list[Path], root: Path, out: Path) -> None:
    """Write ``<sha256>  <path>`` lines that ``sha256sum -c`` reads."""
    lines = [
        f"{sha256_of(f)}  {f.relative_to(root).as_posix()}"
        for f in sorted(files)
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_checksums(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, rel = line.partition("  ")
        result[rel.strip()] = digest.strip()
    return result


def verify_checksums(root: Path, checksums_path: Path) -> list[str]:
    """Return the problems; empty when every listed file matches."""
    problems: list[str] = []
    for rel, expected in read_checksums(checksums_path).items():
        path = root / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif sha256_of(path) != expected:
            problems.append(f"checksum mismatch: {rel}")
    return problems


def download_file(
    url: str, dest: Path, *, timeout: int = DOWNLOAD_TIMEOUT_S
) -> Path:
    log.info("downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    return dest


def extract_matching(
    zip_path: Path, dest_dir: Path, pattern: str
) -> list[Path]:
    """Extract files matching ``pattern``, also inside nested zips."""
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if fnmatch(name, pattern):
                target = dest_dir / name
                with archive.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
            elif name.lower().endswith(".zip"):
                with tempfile.TemporaryDirectory() as tmp:
                    inner = Path(tmp) / name
                    with archive.open(info) as src, open(inner, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted.extend(
                        extract_matching(inner, dest_dir, pattern)
                    )
    return extracted


def download_stations(
    data_dir: Path,
    spec: DataSpec,
    *,
    force: bool = False,
    from_dir: Path | None = None,
) -> list[Path]:
    """Ensure the 12 raw station files are present and match CHECKSUMS.

    ``from_dir`` copies them from a local folder instead of downloading.
    """
    stations_dir = data_dir / spec.raw.stations_dir
    stations_dir.mkdir(parents=True, exist_ok=True)
    checksums_path = data_dir / "raw" / CHECKSUMS_NAME
    existing = sorted(stations_dir.glob(spec.raw.file_glob))

    if existing and len(existing) >= len(spec.stations) and not force:
        log.info(
            "%d raw files already present in %s", len(existing), stations_dir
        )
    elif from_dir is not None:
        sources = sorted(Path(from_dir).glob(spec.raw.file_glob))
        if len(sources) < len(spec.stations):
            raise FileNotFoundError(
                f"{from_dir} holds {len(sources)} matching files, "
                f"need {len(spec.stations)}"
            )
        for src in sources:
            shutil.copy2(src, stations_dir / src.name)
        log.info("copied %d files from %s", len(sources), from_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            archive = download_file(spec.raw.uci_url, Path(tmp) / "uci.zip")
            files = extract_matching(archive, stations_dir, spec.raw.file_glob)
        if len(files) < len(spec.stations):
            raise RuntimeError(
                f"archive contained {len(files)} station files, "
                f"expected {len(spec.stations)}"
            )

    files = sorted(stations_dir.glob(spec.raw.file_glob))
    if checksums_path.exists():
        problems = verify_checksums(data_dir / "raw", checksums_path)
        if problems:
            raise RuntimeError(
                "raw data does not match CHECKSUMS:\n" + "\n".join(problems)
            )
        log.info("checksums verified for %d files", len(files))
    else:
        write_checksums(files, data_dir / "raw", checksums_path)
        log.info("wrote %s", checksums_path)
    return files
