"""Tests for European spatial coverage (bbox, POI, light dome)."""

from darkhours.darksky import _is_in_europe, _is_in_poi_coverage


class TestIsInEurope:
    def test_france_in_europe(self):
        assert _is_in_europe(44.4, 0.7) is True

    def test_spain_in_europe(self):
        assert _is_in_europe(40.4, -3.7) is True

    def test_germany_in_europe(self):
        assert _is_in_europe(52.5, 13.4) is True

    def test_italy_in_europe(self):
        assert _is_in_europe(41.9, 12.5) is True

    def test_us_not_in_europe(self):
        assert _is_in_europe(36.4, -116.9) is False

    def test_australia_not_in_europe(self):
        assert _is_in_europe(-33.9, 151.2) is False

    def test_boundary_south(self):
        assert _is_in_europe(35.0, 5.0) is True

    def test_boundary_north(self):
        assert _is_in_europe(60.0, 5.0) is True

    def test_just_outside_south(self):
        assert _is_in_europe(34.9, 5.0) is False


class TestIsInPoiCoverage:
    def test_france_covered(self):
        assert _is_in_poi_coverage(44.4, 0.7) is True

    def test_us_covered(self):
        assert _is_in_poi_coverage(36.4, -116.9) is True

    def test_australia_not_covered(self):
        assert _is_in_poi_coverage(-33.9, 151.2) is False
