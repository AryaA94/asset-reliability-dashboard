"""Load raw C-MAPSS text files into a SQLite database.

Tables: units, cycles (sensor readings), operating_settings.
Views:  v_unit_lifetime, v_last_cycle (defined in sql/views.sql).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
DEFAULT_DB = ROOT / "data" / "cmapss.db"
DEFAULT_RAW = ROOT / "data" / "raw" / "CMAPSS"

SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ["unit_number", "cycle", *SETTING_COLS, *SENSOR_COLS]


def read_raw(path: Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS file (26 numeric columns)."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW_COLS):
        raise ValueError(f"{path.name}: expected {len(RAW_COLS)} columns, got {df.shape[1]}")
    df.columns = RAW_COLS
    return df.astype({"unit_number": int, "cycle": int})


def read_rul(path: Path) -> pd.Series:
    """Read RUL_FDxxx.txt: one true RUL per test unit, in unit order 1..n."""
    values = pd.read_csv(path, sep=r"\s+", header=None)[0].astype(int)
    values.index = range(1, len(values) + 1)
    return values


def connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_database(
    raw_dir: Path = DEFAULT_RAW,
    db_path: Path = DEFAULT_DB,
    datasets: tuple[str, ...] = ("FD001",),
) -> Path:
    """Create (or recreate) the SQLite database from the raw files."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = connect(db_path)
    try:
        con.executescript((SQL_DIR / "schema.sql").read_text())
        next_id = 1
        for ds in datasets:
            rul = read_rul(raw_dir / f"RUL_{ds}.txt")
            for split in ("train", "test"):
                raw = read_raw(raw_dir / f"{split}_{ds}.txt")
                unit_numbers = sorted(raw["unit_number"].unique())
                if split == "test" and len(unit_numbers) != len(rul):
                    raise ValueError(f"{ds}: {len(unit_numbers)} test units but {len(rul)} RUL values")
                units = pd.DataFrame({
                    "engine_id": range(next_id, next_id + len(unit_numbers)),
                    "dataset": ds,
                    "split": split,
                    "unit_number": unit_numbers,
                    "true_rul_at_end": [int(rul[u]) if split == "test" else None for u in unit_numbers],
                })
                next_id += len(unit_numbers)
                raw = raw.merge(units[["unit_number", "engine_id"]], on="unit_number")
                units.to_sql("units", con, if_exists="append", index=False)
                raw[["engine_id", "cycle", *SENSOR_COLS]].to_sql("cycles", con, if_exists="append", index=False)
                raw[["engine_id", "cycle", *SETTING_COLS]].to_sql(
                    "operating_settings", con, if_exists="append", index=False
                )
        con.executescript((SQL_DIR / "views.sql").read_text())
        con.commit()
    finally:
        con.close()
    return db_path


def run_query(name: str, db_path: Path = DEFAULT_DB, params: dict | None = None) -> pd.DataFrame:
    """Run sql/queries/<name>.sql and return the result as a DataFrame."""
    sql = (SQL_DIR / "queries" / f"{name}.sql").read_text()
    with closing(connect(db_path)) as con:
        return pd.read_sql_query(sql, con, params=params or {})


def read_table(sql: str, db_path: Path = DEFAULT_DB, params: dict | None = None) -> pd.DataFrame:
    with closing(connect(db_path)) as con:
        return pd.read_sql_query(sql, con, params=params or {})
