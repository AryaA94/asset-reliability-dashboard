"""Offline tests for the download script, using a small fake zip instead of the real data."""

import hashlib
import zipfile
from pathlib import Path

import pytest

from asset_reliability import download as dl


def make_zip(path: Path, files: dict[str, str]) -> str:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


FAKE_FILES = {name: "1 1 0.0\n" for name in dl.REQUIRED_FILES}


def test_sha256_of_matches_hashlib(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc" * 1000)
    assert dl.sha256_of(p, chunk_size=7) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_verify_raises_on_mismatch(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"data")
    with pytest.raises(dl.ChecksumError):
        dl.verify(p, "0" * 64)


def test_safe_extract_blocks_path_traversal(tmp_path):
    bad = tmp_path / "bad.zip"
    make_zip(bad, {"../evil.txt": "x"})
    with pytest.raises(ValueError):
        dl.safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_download_verifies_and_extracts(tmp_path, monkeypatch):
    source = tmp_path / "source.zip"
    good_hash = make_zip(source, FAKE_FILES)
    calls = []

    def fake_fetch(url, dest):
        calls.append(url)
        dest.write_bytes(source.read_bytes())

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    raw = tmp_path / "raw"
    data_dir = dl.download_cmapss(raw, url="fake://u", expected_sha256=good_hash)

    for name in dl.REQUIRED_FILES:
        assert (data_dir / name).exists()
    assert calls == ["fake://u"]

    # Second run: the verified zip is already there, so nothing is downloaded.
    dl.download_cmapss(raw, url="fake://u", expected_sha256=good_hash)
    assert calls == ["fake://u"]


def test_bad_checksum_deletes_zip(tmp_path, monkeypatch):
    source = tmp_path / "source.zip"
    make_zip(source, FAKE_FILES)
    monkeypatch.setattr(dl, "fetch", lambda url, dest: dest.write_bytes(source.read_bytes()))

    raw = tmp_path / "raw"
    with pytest.raises(dl.ChecksumError):
        dl.download_cmapss(raw, url="fake://u", expected_sha256="0" * 64)
    assert not (raw / "CMAPSSData.zip").exists()


def test_missing_required_file_is_reported(tmp_path, monkeypatch):
    source = tmp_path / "source.zip"
    good_hash = make_zip(source, {"readme.txt": "only a readme"})
    monkeypatch.setattr(dl, "fetch", lambda url, dest: dest.write_bytes(source.read_bytes()))

    with pytest.raises(FileNotFoundError):
        dl.download_cmapss(tmp_path / "raw", url="fake://u", expected_sha256=good_hash)


@pytest.mark.network
def test_real_download(tmp_path):
    """Downloads the real ~12 MB zip. Run with: pytest -m network"""
    data_dir = dl.download_cmapss(tmp_path / "raw")
    lines = (data_dir / "train_FD001.txt").read_text().splitlines()
    assert len(lines) == 20631
