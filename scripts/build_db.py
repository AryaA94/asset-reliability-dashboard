"""Build data/cmapss.db from the downloaded raw files and print a summary.

Usage: python scripts/build_db.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asset_reliability import etl  # noqa: E402

if __name__ == "__main__":
    db = etl.build_database()
    print(f"Built {db}")
    for table in ("units", "cycles", "operating_settings"):
        n = etl.read_table(f"SELECT COUNT(*) AS n FROM {table}").n[0]
        print(f"  {table}: {n} rows")
    print(etl.run_query("fleet_summary").to_string(index=False))
