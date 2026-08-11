#!/usr/bin/env python3
"""Merge two light-dome H3 NPZ files into one combined index.

Light-dome indices are built by scripts/build_lightdome_index.py — one for
CONUS, one for Europe.  H3 res-6 cells don't overlap between continents, so
merging is concatenation + sort — no dictionary encoding involved.

The merged file (lightdome_h3_eu+us.npz) is loaded by
light_dome._lightdome_h3_path() which prefers it over the US-only fallback.

Usage:
    python scripts/merge_lightdome.py \
        cache/lightdome_h3.npz cache/lightdome_h3_eu.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(
        description="Merge two light-dome H3 NPZ indices into one combined file."
    )
    ap.add_argument("first",  help="First NPZ (e.g. cache/lightdome_h3.npz — US)")
    ap.add_argument("second", help="Second NPZ (e.g. cache/lightdome_h3_eu.npz — Europe)")
    ap.add_argument(
        "--out", default=None,
        help="Output path (default: cache/lightdome_h3_eu+us.npz next to first input)",
    )
    args = ap.parse_args(argv)

    with np.load(args.first) as us, np.load(args.second) as eu:
        cells      = np.concatenate([us["cells"].astype(np.uint64),
                                     eu["cells"].astype(np.uint64)])
        scores     = np.concatenate([us["scores"].astype(np.float32),
                                     eu["scores"].astype(np.float32)])
        heights    = np.concatenate([us["dome_heights"].astype(np.float32),
                                     eu["dome_heights"].astype(np.float32)])
        dists      = np.concatenate([us["mean_distances"].astype(np.float32),
                                     eu["mean_distances"].astype(np.float32)])
        n_us       = len(us["cells"])
        n_eu       = len(eu["cells"])

    # Sort all columns ascending by cell
    order = np.argsort(cells, kind="stable")
    cells, scores, heights, dists = (
        cells[order], scores[order], heights[order], dists[order])

    out_path = args.out or str(Path(args.first).parent / "lightdome_h3_eu+us.npz")
    np.savez_compressed(
        out_path,
        cells=cells, scores=scores,
        dome_heights=heights, mean_distances=dists,
    )

    size_kb = Path(out_path).stat().st_size / 1024
    print(f"[merge] {n_us:,} + {n_eu:,} → {len(cells):,} cells")
    print(f"[merge] wrote {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
