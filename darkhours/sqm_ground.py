#!/usr/bin/env python3
"""Ground-truth SQM lookups from the public Unihedron database.

The Unihedron database CSV powers lightpollutionmap.info's SQM layer.
This module parses it into a spatial index (numpy KDTree + NPZ persistence)
and exposes a nearest-neighbour query for runtime use in darksky.lookup().
"""

import csv
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Sequence

import numpy as np

from . import _http

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

_CACHE_DIR = Path.home() / ".darkhours"


def _index_path() -> "Path | None":
    """Resolve the SQM index .npz path: env override → repo cache → Lambda → local fallback."""
    env_override = os.environ.get("PYNIGHTSKY_SQM_INDEX_PATH")
    if env_override:
        p = Path(env_override)
        return p if p.exists() else None
    for candidate in (
        Path(__file__).parent.parent / "cache" / "sqm_ground.npz",
        Path("/app/cache") / "sqm_ground.npz",
        Path.home() / ".darkhours" / "sqm_ground.npz",
    ):
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SqmReading:
    """One row from the Unihedron database CSV."""
    lat: float
    lon: float
    sqm: float                    # mag/arcsec²
    datetime_utc: datetime
    meter_type: str               # 'SQM' | 'SQM-L' | 'SQM-LE'
    zenith: str                   # 'Up' | 'Down' | ''
    conditions: str               # e.g. 'clear', '10% cloud cover'
    site_desc: str                # free-text site description
    user: str                     # submitter handle


# ---------------------------------------------------------------------------
# NPZ serialization
# ---------------------------------------------------------------------------

_NPZ_REQUIRED = frozenset({
    "lats",       # float32
    "lons",       # float32
    "sqms",       # float32
    "epochs",     # int64 — UTC timestamps as unix epoch seconds
    "type_codes", # uint8 — 0='SQM', 1='SQM-L', 2='SQM-LE'
    "desc_codes", # uint32 — index into descs_blob
    "descs_blob", # uint8 — NUL-joined site descriptions
})


def _meter_type_code(meter_type: str) -> int:
    """Map meter_type string to uint8 code."""
    return {"SQM": 0, "SQM-L": 1, "SQM-LE": 2}.get(meter_type, 0)


def _meter_type_from_code(code: int) -> str:
    return {0: "SQM", 1: "SQM-L", 2: "SQM-LE"}.get(code, "SQM")


def _encode_npz(out_path: str | Path, readings: Sequence[SqmReading]) -> int:
    """Write a columnar NPZ from a list of SqmReading; returns count written."""
    n = len(readings)
    if n == 0:
        raise ValueError("No readings to encode")

    lats       = np.array([r.lat for r in readings], dtype=np.float32)
    lons       = np.array([r.lon for r in readings], dtype=np.float32)
    sqms       = np.array([r.sqm for r in readings], dtype=np.float32)
    epochs     = np.array([int(r.datetime_utc.timestamp()) for r in readings], dtype=np.int64)
    type_codes = np.array([_meter_type_code(r.meter_type) for r in readings], dtype=np.uint8)

    # Dictionary-encode site descriptions
    descs = [r.site_desc or "" for r in readings]
    uniq  = sorted(set(descs))
    code_of = {d: i for i, d in enumerate(uniq)}
    desc_codes = np.array([code_of[d] for d in descs], dtype=np.uint32)
    descs_blob = np.frombuffer("\x00".join(uniq).encode("utf-8"), dtype=np.uint8)

    np.savez_compressed(
        out_path,
        lats=lats, lons=lons, sqms=sqms, epochs=epochs,
        type_codes=type_codes, desc_codes=desc_codes,
        descs_blob=descs_blob,
    )
    return n


def _decode_npz(path: str | Path) -> list[SqmReading]:
    """Read the columnar NPZ back into a list of SqmReading."""
    with np.load(path) as npz:
        missing = _NPZ_REQUIRED - set(npz.files)
        if missing:
            raise KeyError(f"NPZ missing key(s): {', '.join(sorted(missing))}")
        lats       = npz["lats"].astype(np.float32, copy=False)
        lons       = npz["lons"].astype(np.float32, copy=False)
        sqms       = npz["sqms"].astype(np.float32, copy=False)
        epochs     = npz["epochs"].astype(np.int64, copy=False)
        type_codes = npz["type_codes"].astype(np.uint8, copy=False)
        desc_codes = npz["desc_codes"].astype(np.uint32, copy=False)
        descs_blob = npz["descs_blob"].tobytes()

    descs = descs_blob.decode("utf-8").split("\x00") if descs_blob else []

    readings = []
    for i in range(len(lats)):
        desc_code = int(desc_codes[i])
        readings.append(SqmReading(
            lat=float(lats[i]),
            lon=float(lons[i]),
            sqm=float(sqms[i]),
            datetime_utc=datetime.fromtimestamp(float(epochs[i]), tz=timezone.utc),
            meter_type=_meter_type_from_code(int(type_codes[i])),
            zenith="Up",    # filtered at build time; zenith info not stored
            conditions="",  # not stored in NPZ (build-time filter + size)
            site_desc=descs[desc_code] if desc_code < len(descs) else "",
            user="",        # not stored in NPZ
        ))
    return readings


# ---------------------------------------------------------------------------
# Spatial index
# ---------------------------------------------------------------------------

class SqmIndex:
    """Lightweight KDTree index over ground-truth SQM readings."""

    __slots__ = ("_readings", "_tree")

    def __init__(self, readings: list[SqmReading]):
        self._readings = readings
        if readings:
            pts = np.column_stack(([r.lat for r in readings],
                                   [r.lon for r in readings]))
            self._tree = __import__("scipy.spatial").spatial.KDTree(pts)
        else:
            self._tree = None

    def query(self, lat: float, lon: float, max_distance_km: float = 5.0
              ) -> list[SqmReading]:
        """Return readings within *max_distance_km*, sorted by distance ascending.

        An empty list means nothing was found within range. Never raises.
        """
        if self._tree is None:
            return []
        # Approximate: 1 degree lat ≈ 111.32 km
        max_deg = max_distance_km / 111.32
        indices = self._tree.query_ball_point([lat, lon], max_deg)
        if not indices:
            return []
        results = [self._readings[i] for i in indices]
        results.sort(key=lambda r: _haversine_km(lat, lon, r.lat, r.lon))
        return results

    def save(self, path: str | Path) -> int:
        """Write the index to a compressed NPZ; returns count written."""
        return _encode_npz(path, self._readings)

    @classmethod
    def load(cls, path: str | Path) -> "SqmIndex":
        """Load an index from a compressed NPZ."""
        return cls(_decode_npz(path))

    def __len__(self) -> int:
        return len(self._readings)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    from math import asin, cos, radians, sin, sqrt
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * asin(sqrt(a))


# Midpoint of astronomical night: halfway between sunset and sunrise at the
# equinox on the prime meridian. In practice any reasonable midpoint works
# because we only compare readings from the same site on the same date.
_ASTRO_MIDNIGHT_HOUR = 0  # UTC midnight


def build_sqm_index(
    csv_path: str,
    out_path: str | Path,
    *,
    max_age_days: int = 5 * 365,
) -> SqmIndex:
    """Parse the Unihedron CSV and build a spatial index.

    Filters:
    - zenith == 'Up' (exclude 'Down' pointings from permanent installations)
    - within max_age_days of now
    - dedup: per (lat_rounded, lon_rounded, date), keep reading nearest midnight

    Args:
        csv_path: Path or URL of the Unihedron CSV dump
        out_path: Where to write the .npz
        max_age_days: Maximum age of readings to include

    Returns:
        SqmIndex ready for queries
    """
    now = datetime.now(timezone.utc)
    cutoff = now.timestamp() - (max_age_days * 86400)

    # Fetch CSV (local file or URL)
    if csv_path.startswith(("https://", "http://")):
        log.info("Downloading Unihedron database from %s ...", csv_path)
        resp = _http.urlopen(csv_path, timeout=60)
        raw = resp.read().decode("utf-8", errors="replace")
        # The Unihedron server now wraps the CSV in an HTML page; extract the <pre> block.
        import re
        m = re.search(r"<pre>(.*?)</pre>", raw, re.DOTALL)
        if m:
            raw = m.group(1)
        fh = StringIO(raw)
    else:
        fh = open(csv_path, "r", encoding="utf-8", errors="replace")

    total = 0
    zenith_filtered = 0
    age_filtered = 0
    kept = 0

    # Stage 1: parse + filter
    dedup: dict[tuple, SqmReading] = {}  # key: (lat_int, lon_int, date_str)
    try:
        reader = csv.DictReader(fh, skipinitialspace=True)
        for row in reader:
            total += 1
            # Filter zenith
            zenith = (row.get("Zenith") or "").strip().capitalize()
            if zenith != "Up":
                zenith_filtered += 1
                continue

            # Parse datetime
            dt_str = (row.get("UT_datetime") or "").strip()
            try:
                dt = datetime.fromisoformat(dt_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                continue

            # Filter age
            epoch = dt.timestamp()
            if epoch < cutoff:
                age_filtered += 1
                continue

            # Parse coordinates
            try:
                lat = float(row.get("Latitude") or "")
                lon = float(row.get("Longitude") or "")
            except (ValueError, TypeError):
                continue

            # Parse brightness
            try:
                sqm = float(row.get("Brightness") or "")
            except (ValueError, TypeError):
                continue

            meter_type = (row.get("Type") or "SQM").strip()
            conditions = (row.get("Conditions") or "").strip()
            site_desc  = (row.get("Site description") or "").strip()
            user       = (row.get("User") or "").strip()

            reading = SqmReading(
                lat=lat, lon=lon, sqm=sqm,
                datetime_utc=dt, meter_type=meter_type,
                zenith=zenith, conditions=conditions,
                site_desc=site_desc, user=user,
            )

            # Dedup key: rounded lat/lon (3 decimal places ≈ ~111 m) + date
            key = (round(lat, 3), round(lon, 3), dt.strftime("%Y-%m-%d"))
            existing = dedup.get(key)
            if existing is None:
                dedup[key] = reading
                kept += 1
            else:
                # Keep reading closest to midnight UTC
                def _midnight_dist(r: SqmReading) -> float:
                    h = r.datetime_utc.hour
                    return min(abs(h - _ASTRO_MIDNIGHT_HOUR),
                               24 - abs(h - _ASTRO_MIDNIGHT_HOUR))
                if _midnight_dist(reading) < _midnight_dist(existing):
                    dedup[key] = reading
    finally:
        if hasattr(fh, "close"):
            fh.close()

    log.info("Unihedron CSV: %d total, %d zenith-filtered, %d age-filtered, "
             "%d kept after dedup", total, zenith_filtered, age_filtered, kept)

    readings = list(dedup.values())
    index = SqmIndex(readings)
    n = index.save(out_path)
    log.info("SQM index written: %d readings → %s (%.1f KB)",
             n, out_path, Path(out_path).stat().st_size / 1024)
    return index


# ---------------------------------------------------------------------------
# Runtime lazy-load
# ---------------------------------------------------------------------------

_UNAVAILABLE = object()    # singleton: tried to load, file missing
_index_cache: "SqmIndex | object | None" = None  # None = not yet attempted


def _load_index() -> "SqmIndex | None":
    """Lazy-load the SQM index once per process; return cached instance or None."""
    global _index_cache
    if _index_cache is _UNAVAILABLE:
        return None
    if _index_cache is not None:
        return _index_cache  # type: ignore[return-value]

    path = _index_path()
    if path is None or not path.exists():
        log.debug("SQM index not found at %s; ground SQM unavailable.", path)
        _index_cache = _UNAVAILABLE
        return None

    try:
        _index_cache = SqmIndex.load(path)
        log.debug("SQM index loaded: %d readings.", len(_index_cache))  # type: ignore[arg-type]
    except Exception as exc:
        log.debug("SQM index load failed: %s", exc)
        _index_cache = _UNAVAILABLE
        return None

    return _index_cache  # type: ignore[return-value]


def nearest_reading(lat: float, lon: float, max_km: float = 5.0
                    ) -> SqmReading | None:
    """Convenience: return the nearest SQM reading within *max_km*, or None."""
    index = _load_index()
    if index is None:
        return None
    matches = index.query(lat, lon, max_distance_km=max_km)
    return matches[0] if matches else None
