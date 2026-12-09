"""Shared fixtures: a tiny synthetic C-MAPSS-shaped dataset with known answers."""

import numpy as np
import pytest

from asset_reliability import etl

# Train: unit 1 runs 3 cycles, unit 2 runs 5 cycles (both run to failure).
# Test:  unit 1 stops at 2 cycles (true RUL 10), unit 2 stops at 4 cycles (true RUL 3).
TRAIN_LENGTHS = {1: 3, 2: 5}
TEST_LENGTHS = {1: 2, 2: 4}
TEST_RUL = {1: 10, 2: 3}


def _write_raw(path, lengths, offset):
    rows = []
    for unit, n in lengths.items():
        for cycle in range(1, n + 1):
            settings = [0.001 * cycle, 0.0002, 100.0]
            # s11 = offset + 10*unit + cycle, every other sensor = cycle + i/100.
            sensors = [cycle + i / 100 for i in range(1, 22)]
            sensors[10] = offset + 10 * unit + cycle
            rows.append([unit, cycle, *settings, *sensors])
    np.savetxt(path, np.array(rows), fmt="%.4f")


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    _write_raw(d / "train_FD001.txt", TRAIN_LENGTHS, offset=0)
    _write_raw(d / "test_FD001.txt", TEST_LENGTHS, offset=100)
    (d / "RUL_FD001.txt").write_text("".join(f"{TEST_RUL[u]}\n" for u in sorted(TEST_RUL)))
    return d


@pytest.fixture
def db(raw_dir, tmp_path):
    return etl.build_database(raw_dir, tmp_path / "test.db")
