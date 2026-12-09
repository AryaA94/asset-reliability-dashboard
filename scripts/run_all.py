"""Reproduce every result from a clean clone: download -> database -> M2 -> M3 -> M4 -> M6.

Usage: python scripts/run_all.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["download_data.py", "build_db.py", "run_reliability.py", "run_rul.py",
         "run_maintenance.py", "export_excel.py"]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n===== {step} =====", flush=True)
        subprocess.run([sys.executable, str(ROOT / step)], check=True)
    print("\nAll steps finished. Results in outputs/, figures in docs/figures/.")
