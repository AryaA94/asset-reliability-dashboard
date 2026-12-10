"""Download the NASA C-MAPSS dataset and verify it with a SHA-256 checksum.

The raw data is never committed to git. This module fetches the official zip,
refuses it if the checksum does not match, and extracts it safely.
"""

from __future__ import annotations

import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

CMAPSS_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
# SHA-256 of CMAPSSData.zip as downloaded from CMAPSS_URL on 2026-12-09.
CMAPSS_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
# Files the rest of the project needs (FD001 first, per the spec).
REQUIRED_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


class ChecksumError(RuntimeError):
    """Raised when a downloaded file does not match its expected hash."""


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA-256 of a file, read in chunks so memory stays small."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, expected_sha256: str) -> None:
    """Raise ChecksumError if the file's hash differs from the expected one."""
    actual = sha256_of(path)
    if actual != expected_sha256:
        raise ChecksumError(
            f"{path.name}: expected SHA-256 {expected_sha256}, got {actual}"
        )


def fetch(url: str, dest: Path, attempts: int = 4, wait_seconds: float = 10.0) -> None:
    """Download url to dest via a temporary file, so a failed download leaves nothing behind.

    The NASA server is sometimes slow, so network errors are retried with a
    growing wait (10 s, 20 s, 40 s) before giving up.
    """
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.replace(dest)
            return
        except OSError:  # URLError, timeouts and connection resets are all OSErrors
            if attempt == attempts:
                raise
            time.sleep(wait_seconds * 2 ** (attempt - 1))
        finally:
            tmp.unlink(missing_ok=True)


def safe_extract(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract a zip, refusing any entry that would land outside out_dir."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (out_dir / member.filename).resolve()
            if not target.is_relative_to(out_dir):
                raise ValueError(f"unsafe path in zip: {member.filename}")
            zf.extract(member, out_dir)
            extracted.append(target)
    return extracted


def download_cmapss(
    raw_dir: Path,
    url: str = CMAPSS_URL,
    expected_sha256: str = CMAPSS_SHA256,
    force: bool = False,
) -> Path:
    """Make sure the verified C-MAPSS files are in raw_dir and return that folder.

    Skips the download when a zip with the right checksum is already present.
    A zip with the wrong checksum is deleted and an error is raised.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "CMAPSSData.zip"

    if force or not zip_path.exists():
        fetch(url, zip_path)
    try:
        verify(zip_path, expected_sha256)
    except ChecksumError:
        zip_path.unlink()
        raise

    data_dir = raw_dir / "CMAPSS"
    safe_extract(zip_path, data_dir)
    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"zip is missing expected files: {missing}")
    return data_dir
