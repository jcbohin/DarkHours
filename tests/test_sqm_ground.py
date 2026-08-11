"""Tests for sqm_ground.py — SqmReading, SqmIndex build/query, NPZ persistence,
and bortle_score_from_sqm integration."""

import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from darkhours.sqm_ground import (
    SqmReading,
    SqmIndex,
    build_sqm_index,
    nearest_reading,
    _index_path,
    _encode_npz,
    _decode_npz,
)
from darkhours.scoring import bortle_score_from_sqm

# ---------------------------------------------------------------------------
# Fixture: a small inline CSV with varied readings
# ---------------------------------------------------------------------------

_CSV_HEADER = (
    "UT_datetime,Type,Brightness,Zenith,Conditions,Latitude,Longitude,"
    "Moon_alt,Moon_illum,ClearSkyClock,Site description,User\n"
)

# Readings near Dausse, France (44.4, 0.7) plus a distant one
_SAMPLE_ROWS = [
    # (datetime, type, brightness, zenith, conditions, lat, lon, site_desc, user)
    ("2025-08-01T22:00:00Z", "SQM-L", 21.5, "Up",   "clear",  44.400, 0.700, "Dausse field",    "alice"),
    ("2025-07-15T23:30:00Z", "SQM",   21.3, "Up",   "10% cloud cover", 44.410, 0.710, "Dausse hill", "bob"),
    ("2025-06-01T20:00:00Z", "SQM-LE", 19.0, "Down", "overcast", 44.405, 0.705, "Dausse roof",     "carol"),
    ("2025-05-01T01:00:00Z", "SQM-L",  22.0, "Up",   "crystal clear", 44.380, 0.680, "Near Dausse", "dave"),
    ("2025-04-01T02:00:00Z", "SQM",    18.0, "Up",   "hazy",   48.856, 2.352,  "Paris centre",    "eve"),
    ("2025-03-01T22:00:00Z", "SQM-L",  21.0, "Up",   "clear",  44.402, 0.698, "Dausse meadow",    "frank"),
    # Duplicate: same site+date as row 0 but further from midnight
    ("2025-08-01T12:00:00Z", "SQM-L",  21.7, "Up",   "clear",  44.400, 0.700, "Dausse field noon", "alice"),
    # Very old reading (should be filtered at default 5-year cutoff if we set a short window)
    ("2017-01-01T00:00:00Z", "SQM",    21.0, "Up",   "clear",  44.400, 0.700, "Ancient reading",  "old"),
]


def _write_sample_csv(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(_CSV_HEADER)
        for row in _SAMPLE_ROWS:
            f.write(",".join(str(v) for v in row) + "\n")


# ---------------------------------------------------------------------------
# Index path resolution
# ---------------------------------------------------------------------------

class TestIndexPath:
    def test_env_override_wins(self, monkeypatch):
        target = Path("/custom/path")
        monkeypatch.setenv("PYNIGHTSKY_SQM_INDEX_PATH", str(target))
        monkeypatch.setattr(Path, "exists", lambda self: self == target)

        assert _index_path() == target

    def test_env_override_missing_returns_none(self, monkeypatch):
        target = Path("/custom/missing.npz")
        monkeypatch.setenv("PYNIGHTSKY_SQM_INDEX_PATH", str(target))
        monkeypatch.setattr(Path, "exists", lambda self: False)

        assert _index_path() is None

    def test_repo_cache_found(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYNIGHTSKY_SQM_INDEX_PATH", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        target = Path(__file__).parent.parent / "cache" / "sqm_ground.npz"
        monkeypatch.setattr(Path, "exists", lambda self: self == target)

        assert _index_path() == target

    def test_lambda_path_found(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYNIGHTSKY_SQM_INDEX_PATH", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        target = Path("/app/cache/sqm_ground.npz")
        monkeypatch.setattr(Path, "exists", lambda self: self == target)

        assert _index_path() == target

    def test_home_fallback_found(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYNIGHTSKY_SQM_INDEX_PATH", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        target = tmp_path / ".darkhours" / "sqm_ground.npz"
        monkeypatch.setattr(Path, "exists", lambda self: self == target)

        assert _index_path() == target

    def test_none_when_all_missing(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PYNIGHTSKY_SQM_INDEX_PATH", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        monkeypatch.setattr(Path, "exists", lambda self: False)

        assert _index_path() is None


# ---------------------------------------------------------------------------
# CSV parsing and filtering
# ---------------------------------------------------------------------------

class TestBuildSqmIndexCsv:
    @staticmethod
    def _freeze_time_and_mock_http(monkeypatch, html):
        import darkhours.sqm_ground as sg

        real_datetime = sg.datetime

        class FrozenDatetime(real_datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2025, 8, 2, tzinfo=timezone.utc)

        monkeypatch.setattr(sg, "datetime", FrozenDatetime)

        class Response:
            def read(self):
                return html.encode("utf-8")

        monkeypatch.setattr(
            sg._http,
            "urlopen",
            lambda url, timeout: Response(),
        )

    def test_html_pre_extraction(self, monkeypatch, tmp_path):
        csv = (
            "UT_datetime,Type,Brightness,Zenith,Conditions,Latitude,Longitude,"
            "Moon_alt,Moon_illum,ClearSkyClock,Site description,User\n"
            "2025-08-01T22:00:00Z,SQM-L,21.5,Up,clear,44.4,0.7,,,,"
            "Dausse field,alice\n"
        )
        html = "<!DOCTYPE html>\n<html><body><pre>" + csv + "</pre>"
        self._freeze_time_and_mock_http(monkeypatch, html)

        index = build_sqm_index(
            "https://example.test/unihedron.csv",
            tmp_path / "sqm.npz",
            max_age_days=365,
        )

        assert len(index) == 1

    def test_skipinitialspace_parses_zenith_and_filters_down(
        self, monkeypatch, tmp_path
    ):
        csv = (
            "UT_datetime, Type, Brightness, Zenith, Conditions, Latitude, Longitude,"
            " Moon_alt, Moon_illum, ClearSkyClock, Site description, User\n"
            "2025-08-01T22:00:00Z, SQM-L, 21.5, Up, clear, 44.4, 0.7, , , , "
            "Dausse field, alice\n"
            "2025-08-01T22:30:00Z, SQM, 19.0, Down, clear, 44.41, 0.71, , , , "
            "Dausse roof, bob\n"
        )
        html = "<!DOCTYPE html>\n<html><body><pre>" + csv + "</pre></body></html>"
        self._freeze_time_and_mock_http(monkeypatch, html)

        index = build_sqm_index(
            "https://example.test/unihedron.csv",
            tmp_path / "sqm.npz",
            max_age_days=365,
        )

        assert len(index) == 1
        reading = index.query(44.4, 0.7, max_distance_km=1.0)[0]
        assert reading.zenith == "Up"
        assert reading.sqm == pytest.approx(21.5)


# ---------------------------------------------------------------------------
# NPZ round-trip
# ---------------------------------------------------------------------------

class TestNpzRoundTrip:
    def test_encode_decode_round_trip(self):
        readings = [
            SqmReading(
                lat=44.4, lon=0.7, sqm=21.5,
                datetime_utc=datetime(2025, 8, 1, 22, 0, tzinfo=timezone.utc),
                meter_type="SQM-L", zenith="Up", conditions="clear",
                site_desc="Dausse field", user="alice",
            ),
            SqmReading(
                lat=48.85, lon=2.35, sqm=18.0,
                datetime_utc=datetime(2025, 4, 1, 2, 0, tzinfo=timezone.utc),
                meter_type="SQM", zenith="Up", conditions="hazy",
                site_desc="Paris centre", user="eve",
            ),
        ]
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
            tmp_path = tf.name

        try:
            n = _encode_npz(tmp_path, readings)
            assert n == 2

            decoded = _decode_npz(tmp_path)
            assert len(decoded) == 2
            assert decoded[0].lat == pytest.approx(44.4)
            assert decoded[0].sqm == pytest.approx(21.5)
            assert decoded[0].meter_type == "SQM-L"
            assert decoded[0].site_desc == "Dausse field"
            assert decoded[1].lat == pytest.approx(48.85)
            assert decoded[1].sqm == pytest.approx(18.0)
            assert decoded[1].site_desc == "Paris centre"
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# SqmIndex build + query
# ---------------------------------------------------------------------------

class TestSqmIndex:
    def test_build_and_query(self):
        """Build index from inline CSV, query a known point, assert nearest reading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _write_sample_csv(csv_path)

            out_path = os.path.join(tmpdir, "test.npz")
            index = build_sqm_index(csv_path, out_path, max_age_days=10 * 365)

            # Should have filtered: Zenith=Down (1), old (1 if cutoff includes 2017)
            # 8 rows total, minus 1 Down-facing, minus 0 age (10-year window) = 7
            # Dedup: row 0 and row 6 share same key (44.4, 0.7, 2025-08-01)
            # row 0 is at 22:00 (dist=2h from midnight), row 6 at 12:00 (dist=12h)
            # row 0 wins → 6 unique readings
            assert len(index) == 6

            # Query near Dausse (44.4, 0.7)
            matches = index.query(44.4, 0.7, max_distance_km=5.0)
            assert len(matches) >= 1
            # Nearest should be 44.4, 0.7
            nearest = matches[0]
            assert nearest.lat == pytest.approx(44.4, abs=0.01)
            assert nearest.lon == pytest.approx(0.7, abs=0.01)
            assert nearest.sqm == pytest.approx(21.5)  # the closer-to-midnight one

            # Reload from NPZ
            loaded = SqmIndex.load(out_path)
            matches2 = loaded.query(44.4, 0.7, max_distance_km=5.0)
            assert len(matches2) == len(matches)
            assert matches2[0].sqm == pytest.approx(21.5)

    def test_empty_radius(self):
        """Query 1000 km from any reading → returns empty list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _write_sample_csv(csv_path)
            out_path = os.path.join(tmpdir, "test.npz")
            index = build_sqm_index(csv_path, out_path, max_age_days=10 * 365)

            matches = index.query(-34.0, 151.0, max_distance_km=5.0)  # Sydney
            assert matches == []

    def test_zenith_filter(self):
        """Readings with zenith != 'Up' are excluded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _write_sample_csv(csv_path)
            out_path = os.path.join(tmpdir, "test.npz")
            index = build_sqm_index(csv_path, out_path, max_age_days=10 * 365)

            # The 'Down' reading (Dausse roof) should not be in the index
            for i in range(len(index)):
                r = index.query(44.405, 0.705, max_distance_km=0.5)
                # Should not find the roof reading at 44.405/0.705 since it was zenith=Down
                for match in r:
                    assert match.sqm != 19.0  # the roof reading's brightness

    def test_age_filter(self):
        """Old readings are excluded when max_age_days is tight."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _write_sample_csv(csv_path)
            out_path = os.path.join(tmpdir, "test.npz")
            # Only 2 years → the 2017 reading drops out
            index = build_sqm_index(csv_path, out_path, max_age_days=2 * 365)

            # The ancient reading (2017) should not be present
            for i in range(len(index)):
                r = index.query(44.4, 0.7, max_distance_km=1.0)
                for match in r:
                    assert match.sqm != 21.0 or "Ancient" not in match.site_desc


# ---------------------------------------------------------------------------
# Module-level nearest_reading convenience
# ---------------------------------------------------------------------------

class TestNearestReading:
    def test_lazy_load_and_query(self, monkeypatch):
        """nearest_reading() lazy-loads the index and returns the closest match."""
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "test.csv")
            _write_sample_csv(csv_path)
            out_path = os.path.join(tmpdir, "test.npz")
            build_sqm_index(csv_path, out_path, max_age_days=10 * 365)

            monkeypatch.setenv("PYNIGHTSKY_SQM_INDEX_PATH", out_path)

            # Force-reset the lazy cache so it picks up our test file
            import darkhours.sqm_ground as sg
            sg._index_cache = None

            result = sg.nearest_reading(44.4, 0.7, max_km=5.0)
            assert result is not None
            assert result.sqm == pytest.approx(21.5)
            assert result.meter_type == "SQM-L"

    def test_no_index_file(self, monkeypatch):
        """Returns None when the index file doesn't exist."""
        monkeypatch.setenv("PYNIGHTSKY_SQM_INDEX_PATH", "/nonexistent/path.npz")
        import darkhours.sqm_ground as sg
        sg._index_cache = None

        result = sg.nearest_reading(44.4, 0.7)
        assert result is None


# ---------------------------------------------------------------------------
# bortle_score_from_sqm
# ---------------------------------------------------------------------------

class TestBortleScoreFromSqm:
    def test_dark_site_gives_high_score(self):
        """SQM 22.0 (Bortle 1) → score near 10."""
        score = bortle_score_from_sqm(22.0)
        assert score == 10.0

    def test_suburban_gives_mid_score(self):
        """SQM 19.0 (Bortle 7 per the boundary table) → score near 2.5."""
        score = bortle_score_from_sqm(19.0)
        assert 2.0 <= score <= 4.0

    def test_urban_gives_low_score(self):
        """SQM 17.0 (Bortle 9) → score near 0."""
        score = bortle_score_from_sqm(17.0)
        assert score <= 2.0

    def test_none_returns_none(self):
        assert bortle_score_from_sqm(None) is None
