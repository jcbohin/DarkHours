"""Tests for nearby search radius in kilometers."""

import os
import sys

# Ensure the darkhours package is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient


class TestNearbyRadiusKm:
    @staticmethod
    def _client():
        from apps.api.main import app
        return TestClient(app)

    def test_default_radius_is_100km(self):
        """GET /nearby?lat=44.4&lon=0.7 → defaults to 100 km (≈62 miles)."""
        client = self._client()
        resp = client.get("/nearby?lat=44.4&lon=0.7")
        assert resp.status_code == 202, resp.text
        data = resp.json()
        assert "radius_miles" in data
        # 100 km ≈ 62.14 miles
        assert abs(data["radius_miles"] - 62) <= 1

    def test_explicit_radius_km(self):
        """GET /nearby?lat=44.4&lon=0.7&radius_km=50 converts to miles."""
        client = self._client()
        resp = client.get("/nearby?lat=44.4&lon=0.7&radius_km=50")
        assert resp.status_code == 202, resp.text
        data = resp.json()
        # 50 km ≈ 31.07 miles
        assert abs(data["radius_miles"] - 31) <= 1

    def test_radius_below_min_rejected(self):
        """radius_km < 10 → 422."""
        client = self._client()
        resp = client.get("/nearby?lat=44.4&lon=0.7&radius_km=3")
        assert resp.status_code == 422

    def test_radius_above_max_rejected(self):
        """radius_km > 200 → 422."""
        client = self._client()
        resp = client.get("/nearby?lat=44.4&lon=0.7&radius_km=250")
        assert resp.status_code == 422
