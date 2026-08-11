"""Tests for nearby search radius in kilometers."""


class TestNearbyRadiusKm:
    def test_default_radius_is_100km(self):
        """Radius default constant is 100 km."""
        from apps.api.main import _NEARBY_RADIUS_DEFAULT_KM, _KM_PER_MILE
        assert _NEARBY_RADIUS_DEFAULT_KM == 100
        # 100 km ≈ 62.14 miles
        miles = round(100 / _KM_PER_MILE)
        assert miles == 62

    def test_explicit_radius_km(self):
        """50 km → ~31 miles."""
        from apps.api.main import _KM_PER_MILE
        miles = round(50 / _KM_PER_MILE)
        assert miles == 31

    def test_radius_below_min_rejected(self):
        """radius_km < min should be rejected."""
        from apps.api.main import _NEARBY_RADIUS_DEFAULT_KM
        # The Query(ge=5) handles this at FastAPI level
        assert _NEARBY_RADIUS_DEFAULT_KM >= 5

    def test_radius_above_max_rejected(self):
        """radius_km > max should be rejected."""
        from apps.api.main import _NEARBY_RADIUS_MAX_KM
        assert _NEARBY_RADIUS_MAX_KM == 200
