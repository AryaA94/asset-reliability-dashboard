"""Tests for the SQLite ETL, the views and the .sql analysis queries."""

import pytest

from asset_reliability import etl

from conftest import TEST_LENGTHS, TEST_RUL, TRAIN_LENGTHS


def test_row_counts(db):
    n_rows = sum(TRAIN_LENGTHS.values()) + sum(TEST_LENGTHS.values())
    assert etl.read_table("SELECT COUNT(*) n FROM units", db).n[0] == 4
    assert etl.read_table("SELECT COUNT(*) n FROM cycles", db).n[0] == n_rows
    assert etl.read_table("SELECT COUNT(*) n FROM operating_settings", db).n[0] == n_rows


def test_unit_lifetime_view(db):
    lt = etl.read_table("SELECT * FROM v_unit_lifetime ORDER BY split, unit_number", db)
    train = lt[lt.split == "train"].set_index("unit_number")
    test = lt[lt.split == "test"].set_index("unit_number")
    for u, n in TRAIN_LENGTHS.items():
        assert train.loc[u, "last_cycle"] == n
        assert train.loc[u, "failed"] == 1
        assert train.loc[u, "true_life"] == n
    for u, n in TEST_LENGTHS.items():
        assert test.loc[u, "last_cycle"] == n
        assert test.loc[u, "failed"] == 0          # right-censored
        assert test.loc[u, "true_life"] == n + TEST_RUL[u]


def test_last_cycle_view_returns_final_row(db):
    last = etl.read_table("SELECT * FROM v_last_cycle WHERE split='train' ORDER BY unit_number", db)
    assert list(last.cycle) == [3, 5]
    # s11 = 10*unit + cycle for train
    assert list(last.s11) == [13.0, 25.0]
    assert "setting_1" in last.columns


def test_fleet_summary_group_by(db):
    fs = etl.run_query("fleet_summary", db).set_index("split")
    assert fs.loc["train", "n_engines"] == 2
    assert fs.loc["train", "n_failed"] == 2
    assert fs.loc["test", "n_failed"] == 0
    assert fs.loc["train", "mean_last_cycle"] == pytest.approx(4.0)


def test_rolling_mean_window(db):
    # Train unit 2 is engine_id 2; s11 = 20 + cycle -> 21..25.
    r = etl.run_query("rolling_sensor_mean", db, {"engine_id": 2})
    assert list(r.s11) == [21, 22, 23, 24, 25]
    # Trailing window of up to 5 values: means of 21; 21,22; 21..23; ...
    assert list(r.s11_rolling_5) == pytest.approx([21, 21.5, 22, 22.5, 23])


def test_rank_by_remaining_life(db):
    r = etl.run_query("rank_by_remaining_life", db)
    assert list(r.unit_number) == [2, 1]      # RUL 3 is more urgent than RUL 10
    assert list(r.urgency_rank) == [1, 2]


def test_train_rul_labels(db):
    r = etl.run_query("train_rul_labels", db, {"dataset": "FD001"})
    unit1 = r[r.unit_number == 1]
    assert list(unit1.rul) == [2, 1, 0]


def test_sensor_drift_query_runs(db):
    r = etl.run_query("sensor_drift", db, {"dataset": "FD001"})
    assert list(r.phase) == ["first_20", "last_20"]


def test_rul_count_mismatch_is_an_error(raw_dir, tmp_path):
    (raw_dir / "RUL_FD001.txt").write_text("10\n")
    with pytest.raises(ValueError):
        etl.build_database(raw_dir, tmp_path / "bad.db")


def test_rebuild_is_idempotent(raw_dir, db):
    etl.build_database(raw_dir, db)
    assert etl.read_table("SELECT COUNT(*) n FROM units", db).n[0] == 4
