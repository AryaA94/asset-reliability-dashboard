"""Checks against the real downloaded FD001 data. Skipped if the data is not downloaded."""

import pytest

from asset_reliability import etl

needs_data = pytest.mark.skipif(
    not (etl.DEFAULT_RAW / "train_FD001.txt").exists(),
    reason="run python scripts/download_data.py first",
)


@needs_data
def test_database_matches_raw_files(tmp_path):
    db = etl.build_database(etl.DEFAULT_RAW, tmp_path / "real.db")
    n_raw = sum(
        sum(1 for line in open(etl.DEFAULT_RAW / f"{s}_FD001.txt") if line.strip())
        for s in ("train", "test")
    )
    assert etl.read_table("SELECT COUNT(*) n FROM cycles", db).n[0] == n_raw
    fs = etl.run_query("fleet_summary", db).set_index("split")
    assert fs.loc["train", "n_engines"] == 100
    assert fs.loc["test", "n_engines"] == 100
