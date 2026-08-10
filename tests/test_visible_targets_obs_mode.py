"""Tests for visible_targets() obs_mode passthrough.

Requires the de421.bsp ephemeris file.
"""
from datetime import datetime, timezone

import pytest

from darkhours.targets import visible_targets


@pytest.mark.eph
def test_visible_targets_accepts_obs_mode():
    """visible_targets(..., obs_mode='naked_eye') returns targets without error."""
    # Sedona, AZ — night of 2025-07-01
    sunset = datetime(2025, 7, 2, 2, 47, tzinfo=timezone.utc)
    sunrise = datetime(2025, 7, 2, 12, 21, tzinfo=timezone.utc)
    results = visible_targets(
        lat=34.87, lon=-111.76,
        sunset=sunset, sunrise=sunrise,
        illumination_pct=15.0,
        obs_mode="naked_eye",
    )
    assert isinstance(results, list)


@pytest.mark.eph
def test_visible_targets_obs_mode_none_backward_compat():
    """visible_targets(..., obs_mode=None) returns same as before."""
    sunset = datetime(2025, 7, 2, 2, 47, tzinfo=timezone.utc)
    sunrise = datetime(2025, 7, 2, 12, 21, tzinfo=timezone.utc)
    results = visible_targets(
        lat=34.87, lon=-111.76,
        sunset=sunset, sunrise=sunrise,
        illumination_pct=15.0,
    )
    assert isinstance(results, list)
    # All targets should have windows with cutoffs computed (all 4 modes)
    for t in results:
        for w in t.windows:
            assert isinstance(w.cutoffs, dict), f"{t.name} window has no cutoffs dict"
