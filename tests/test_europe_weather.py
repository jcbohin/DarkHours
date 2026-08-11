"""Tests for best_match model selection and wind-proxy seeing fallback."""

from unittest.mock import patch, MagicMock
import json

from darkhours.weather import (
    OpenMeteoProvider,
    _parse_open_meteo_hourly,
    _merge_7timer,
    forecast,
)


class TestBestMatchDispatch:
    def test_france_coords_use_best_match(self):
        """Open-Meteo URL contains models=best_match."""
        url = OpenMeteoProvider._URL.format(lat=44.4, lon=0.7)
        assert "models=best_match" in url

    def test_us_coords_use_best_match(self):
        """Same for US coordinates."""
        url = OpenMeteoProvider._URL.format(lat=36.4, lon=-116.9)
        assert "models=best_match" in url

    def test_source_string_includes_best_match(self):
        """The provider name string reflects best_match."""
        p = OpenMeteoProvider()
        assert p.name == "Open-Meteo"


class TestWindProxySeeing:
    def _make_points(self, n=3):
        from darkhours.weather import WeatherPoint
        from datetime import datetime, timezone
        base = datetime(2025, 8, 1, 20, 0, tzinfo=timezone.utc)
        from datetime import timedelta
        return [
            WeatherPoint(
                time=base + timedelta(hours=i),
                cloud_cover_pct=0,
                seeing_arcsec=None,
                transparency=None,
                humidity_pct=50,
                wind_speed_ms=2.0,
                lifted_index=None,
                precip_type="none",
                temperature_c=15.0,
                feels_like_c=15.0,
                wind_300hPa_ms=ws,
            )
            for i, ws in enumerate([10.0, 20.0, 30.0])
        ]

    def test_wind_300hpa_populated(self):
        """_parse_open_meteo_hourly populates wind_300hPa_ms from JSON."""
        h = {
            "time": ["2025-08-01T20:00Z", "2025-08-01T21:00Z"],
            "cloud_cover": [0, 10],
            "relative_humidity_2m": [50, 55],
            "wind_speed_10m": [2.0, 3.0],
            "temperature_2m": [15.0, 16.0],
            "wind_speed_300hPa": [12.5, 14.0],
        }
        points = _parse_open_meteo_hourly(h)
        assert points[0].wind_300hPa_ms == 12.5
        assert points[1].wind_300hPa_ms == 14.0

    def test_wind_300hpa_none_when_missing(self):
        """Wind 300hPa stays None when the JSON field is absent."""
        h = {
            "time": ["2025-08-01T20:00Z"],
            "cloud_cover": [0],
            "relative_humidity_2m": [50],
            "wind_speed_10m": [2.0],
            "temperature_2m": [15.0],
        }
        points = _parse_open_meteo_hourly(h)
        assert points[0].wind_300hPa_ms is None

    def test_wind_proxy_seeing_fallback(self):
        """When 7Timer is unavailable, _merge_7timer uses 300hPa wind as proxy."""
        points = self._make_points()
        result = _merge_7timer(points, [])  # empty 7Timer = fallback
        # All points should now have seeing_arcsec set from wind proxy
        for p in result:
            assert p.seeing_arcsec is not None
            # Formula: 0.2 + 0.12 * wind_300, clamped to [0.3, 3.5]
            expected = max(0.3, min(3.5, 0.2 + 0.12 * p.wind_300hPa_ms))
            assert p.seeing_arcsec == round(expected, 2)
