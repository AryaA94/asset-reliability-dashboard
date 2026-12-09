"""Fetch NASA C-MAPSS into data/raw/ and check its SHA-256.

Usage: python scripts/download_data.py [--force]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asset_reliability.download import CMAPSS_SHA256, ChecksumError, download_cmapss  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="download again even if present")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    if (args.dest / "CMAPSSData.zip").exists() and not args.force:
        print("Zip already present, skipping download (use --force to fetch again)")
    try:
        data_dir = download_cmapss(args.dest, force=args.force)
    except ChecksumError as err:
        print(f"Checksum mismatch, file removed: {err}", file=sys.stderr)
        return 1
    print(f"OK: SHA-256 {CMAPSS_SHA256} verified")
    print(f"Data extracted to {data_dir}")
    for f in sorted(data_dir.glob("*_FD00*.txt")):
        print(f"  {f.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
