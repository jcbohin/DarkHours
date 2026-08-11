#!/usr/bin/env python3
"""Build the ground-truth SQM spatial index from the public Unihedron database CSV.

Downloads (or reads) the CSV, filters to zenith-pointing readings from the last
5 years, deduplicates by site+date, and writes a columnar NPZ for use by
darkhours.sqm_ground.

Usage:
    python scripts/build_sqm_index.py
    python scripts/build_sqm_index.py --csv /path/to/local.csv
    python scripts/build_sqm_index.py --out cache/sqm_ground.npz
    python scripts/build_sqm_index.py --max-age-days 365
"""

import argparse
import sys
from pathlib import Path

# Ensure the darkhours package is importable from the repo root.
_here = Path(__file__).resolve().parent
_repo = _here.parent
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))


def _default_csv() -> str:
    """Live CSV dump from the Unihedron database."""
    return "https://www.unihedron.com/projects/darksky/database/index.php?csv=true"


def _default_out() -> str:
    """Default output: repo cache dir, matching the convention in osm_poi_builder.py."""
    return str(_repo / "cache" / "sqm_ground.npz")


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build ground-truth SQM spatial index from the Unihedron CSV",
    )
    ap.add_argument(
        "--csv",
        default=_default_csv(),
        help="Unihedron CSV URL or local path (default: live dump)",
    )
    ap.add_argument(
        "--out",
        default=_default_out(),
        help="Output .npz path (default: cache/sqm_ground.npz)",
    )
    ap.add_argument(
        "--max-age-days",
        type=int,
        default=5 * 365,
        help="Maximum age of readings to include (default: %(default)s — 5 years)",
    )
    args = ap.parse_args(argv)

    from darkhours.sqm_ground import build_sqm_index

    build_sqm_index(
        csv_path=args.csv,
        out_path=args.out,
        max_age_days=args.max_age_days,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
