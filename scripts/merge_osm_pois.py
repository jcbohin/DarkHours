#!/usr/bin/env python3
"""Merge two OSM POI H3 NPZ files into one combined index.

OSM POI indices are built by scripts/osm_poi_builder.py — one for CONUS,
one for Europe.  H3 res-7 cells don't overlap between continents, so merging
is concatenation + sort + name-dictionary re-encode.

The merged file (osm_pois_eu+us.npz) is loaded by darksky._poi_h3_path()
which prefers it over the US-only fallback.

Usage:
    python scripts/merge_osm_pois.py cache/osm_pois.npz cache/osm_pois_eu.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def _load_one(path: str) -> dict:
    """Load a single POI NPZ into a dict of arrays + decoded names."""
    with np.load(path) as npz:
        return {
            "cells":      npz["cells"].astype(np.uint64, copy=True),
            "lats":       npz["lats"].astype(np.float32, copy=True),
            "lons":       npz["lons"].astype(np.float32, copy=True),
            "poi_types":  npz["poi_types"].astype(np.uint8, copy=True),
            "name_codes": npz["name_codes"].astype(np.uint32, copy=True),
            "names":      npz["names_blob"].tobytes().decode("utf-8").split("\x00"),
        }


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge two OSM POI H3 NPZ indices into one combined file."
    )
    ap.add_argument("first",  help="First NPZ (e.g. cache/osm_pois.npz — US)")
    ap.add_argument("second", help="Second NPZ (e.g. cache/osm_pois_eu.npz — Europe)")
    ap.add_argument(
        "--out", default=None,
        help="Output path (default: cache/osm_pois_eu+us.npz next to first input)",
    )
    args = ap.parse_args(argv)

    a = _load_one(args.first)
    b = _load_one(args.second)

    # Concatenate arrays
    cells      = np.concatenate([a["cells"],      b["cells"]])
    lats       = np.concatenate([a["lats"],       b["lats"]])
    lons       = np.concatenate([a["lons"],       b["lons"]])
    poi_types  = np.concatenate([a["poi_types"],  b["poi_types"]])

    # Rebuild the name dictionary — each NPZ has its own encoding
    n_a = len(a["names"])
    all_names = a["names"] + b["names"]
    uniq = sorted(set(all_names))
    code_of = {n: i for i, n in enumerate(uniq)}

    # Map old name_codes through the merged dictionary
    a_codes = np.array([code_of[a["names"][int(c)]] for c in a["name_codes"]], dtype=np.uint32)
    b_codes = np.array([code_of[b["names"][int(c)]] for c in b["name_codes"]], dtype=np.uint32)
    name_codes = np.concatenate([a_codes, b_codes])

    # Sort all columns ascending by cell
    order = np.argsort(cells, kind="stable")
    cells      = cells[order]
    lats       = lats[order]
    lons       = lons[order]
    poi_types  = poi_types[order]
    name_codes = name_codes[order]

    names_blob = np.frombuffer("\x00".join(uniq).encode("utf-8"), dtype=np.uint8)

    out_path = args.out or str(Path(args.first).parent / "osm_pois_eu+us.npz")
    np.savez_compressed(
        out_path,
        cells=cells, lats=lats, lons=lons,
        name_codes=name_codes, names_blob=names_blob, poi_types=poi_types,
    )

    size_kb = Path(out_path).stat().st_size / 1024
    print(f"[merge] {len(a['cells']):,} + {len(b['cells']):,} → "
          f"{len(cells):,} POIs, {len(uniq):,} unique names")
    print(f"[merge] wrote {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
