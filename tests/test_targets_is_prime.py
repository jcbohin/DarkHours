"""Tests for targets.is_prime() with obs_mode parameter.

All hermetic: no ephemeris, no network, no Skyfield calls.
"""
from datetime import datetime, timedelta, timezone

from darkhours.targets import TargetWindow, VisibleTarget, is_prime

_UTC = timezone.utc
_BASE = datetime(2025, 7, 1, 22, 0, 0, tzinfo=_UTC)


def _win(start_h=0, end_h=6, peak_h=3, peak_alt=50.0, moon_interference=False,
         cutoffs=None):
    """Build a TargetWindow with minimal fields needed by is_prime."""
    return TargetWindow(
        start=_BASE + timedelta(hours=start_h),
        end=_BASE + timedelta(hours=end_h),
        start_alt_deg=20.0,
        end_alt_deg=15.0,
        peak_time=_BASE + timedelta(hours=peak_h),
        peak_alt_deg=peak_alt,
        moon_interference=moon_interference,
        cutoffs=cutoffs or {},
    )


def _target(windows, ttype="nebula"):
    return VisibleTarget(name="M42", type=ttype, windows=windows, note=None)


# ---------------------------------------------------------------------------
# obs_mode=None or "astrophotography" → geometric window.end
# ---------------------------------------------------------------------------

def test_mode_agnostic_when_obs_mode_none():
    """2h geometric window → prime even though astrophotography cutoff is only 30min."""
    w = _win(end_h=2, cutoffs={"astrophotography": _BASE + timedelta(hours=0.5)})
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0)


def test_astrophotography_uses_geometric_window():
    """obs_mode='astrophotography' uses window.end, not cutoffs['astrophotography']."""
    w = _win(end_h=2, cutoffs={"astrophotography": _BASE + timedelta(hours=0.5)})
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    obs_mode="astrophotography")


# ---------------------------------------------------------------------------
# Mode-specific cutoffs clip effective duration
# ---------------------------------------------------------------------------

def test_telescope_cutoff_clips_duration():
    """2h geometric window, 0.75h telescope cutoff → NOT prime for telescope."""
    w = _win(end_h=2, cutoffs={"telescope": _BASE + timedelta(hours=0.75)})
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        obs_mode="telescope")


def test_telescope_ok_when_long_enough():
    """2h geometric window, 1.5h telescope cutoff → still prime for telescope."""
    w = _win(end_h=2, cutoffs={"telescope": _BASE + timedelta(hours=1.5)})
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    obs_mode="telescope")


def test_naked_eye_cutoff_clips_duration():
    """2h geometric window, 0.5h naked-eye cutoff → NOT prime for naked_eye."""
    w = _win(end_h=2, cutoffs={"naked_eye": _BASE + timedelta(hours=0.5)})
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        obs_mode="naked_eye")


def test_binocular_cutoff_clips_duration():
    """2h geometric window, 0.8h binocular cutoff → NOT prime for binoculars."""
    w = _win(end_h=2, cutoffs={"binoculars": _BASE + timedelta(hours=0.8)})
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        obs_mode="binoculars")


# ---------------------------------------------------------------------------
# Missing cutoff → fall back to geometric
# ---------------------------------------------------------------------------

def test_missing_cutoff_falls_back_to_geometric():
    """cutoffs dict lacks the requested mode → uses geometric window.end."""
    w = _win(end_h=2, cutoffs={"telescope": _BASE + timedelta(hours=0.5)})
    # Asking for naked_eye, but cutoffs only has telescope → uses w.end
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    obs_mode="naked_eye")


# ---------------------------------------------------------------------------
# Dark-interval fallback respects mode
# ---------------------------------------------------------------------------

def test_dark_interval_fallback_respects_mode():
    """When all windows have moon_interference, dark-interval overlap uses mode cutoff."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"naked_eye": _BASE + timedelta(hours=0.5)})
    di = [(_BASE - timedelta(hours=1), _BASE + timedelta(hours=3))]
    # Geometric overlap = 3h, but naked_eye effective end clips it to 0.5h → NOT prime
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        dark_intervals=di, obs_mode="naked_eye")


def test_dark_interval_fallback_ok_when_long_enough():
    """Dark-interval overlap with mode cutoff ≥ 1h → prime."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"naked_eye": _BASE + timedelta(hours=2.5)})
    di = [(_BASE - timedelta(hours=1), _BASE + timedelta(hours=3))]
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=di, obs_mode="naked_eye")


def test_dark_interval_no_cutoff_uses_geometric():
    """Dark-interval fallback with no mode cutoff → uses geometric w.end."""
    w = _win(start_h=0, end_h=4, moon_interference=True)
    di = [(_BASE - timedelta(hours=1), _BASE + timedelta(hours=5))]
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=di, obs_mode="naked_eye")


# ---------------------------------------------------------------------------
# Edge: cutoff equals start → zero effective duration
# ---------------------------------------------------------------------------

def test_cutoff_equals_start_zero_duration():
    """cutoff == start → effective duration 0 → NOT prime."""
    w = _win(start_h=0, end_h=2, cutoffs={"binoculars": _BASE + timedelta(hours=0)})
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        obs_mode="binoculars")


# ---------------------------------------------------------------------------
# Milky Way: duration-only check, respects mode
# ---------------------------------------------------------------------------

def test_milky_way_respects_mode():
    """MW skips altitude floor but still needs mode-aware duration check."""
    w = _win(end_h=2, cutoffs={"naked_eye": _BASE + timedelta(hours=0.5)})
    assert not is_prime(_target([w], ttype="milky_way"), min_peak_alt=40,
                        min_window_hours=1.0, obs_mode="naked_eye")


# ---------------------------------------------------------------------------
# Planet: lower altitude floor, respects mode
# ---------------------------------------------------------------------------

def test_planet_uses_lower_alt_floor():
    """Planet at 25° altitude → passes planet threshold (20°) but fails DSO threshold (40°)."""
    w = _win(end_h=2, peak_alt=25.0)
    assert is_prime(_target([w], ttype="planet"), min_peak_alt=40, min_window_hours=1.0)


# ---------------------------------------------------------------------------
# Δμ cutoff-based path: mode has cutoffs → skip dark-interval fallback
# ---------------------------------------------------------------------------

def test_cutoff_path_skips_dark_interval_with_empty_intervals():
    """When no dark intervals, mode with cutoffs still returns prime."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"telescope": _BASE + timedelta(hours=3)})
    # No dark intervals — old code would return False
    # New code: telescope has cutoff → uses cutoff duration = 3h ≥ 1h → prime
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=[], obs_mode="telescope")


def test_cutoff_path_rejects_short_window():
    """Mode has cutoff but duration < min_window_hours → NOT prime."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"telescope": _BASE + timedelta(hours=0.5)})
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        dark_intervals=[], obs_mode="telescope")


def test_cutoff_path_ignores_dark_intervals_when_cutoff_exists():
    """Even with dark intervals present, cutoff path takes precedence."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"telescope": _BASE + timedelta(hours=2)})
    di = [(_BASE + timedelta(hours=0.5), _BASE + timedelta(hours=0.75))]  # 0.25h overlap
    # Cutoff path uses 2h (≥ 1h) → prime, ignoring the short dark interval
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=di, obs_mode="telescope")


def test_cutoff_path_milky_way():
    """MW with cutoff ≥ 1h → prime (skips altitude floor)."""
    w = _win(start_h=0, end_h=4, peak_alt=10.0, moon_interference=True,
             cutoffs={"binoculars": _BASE + timedelta(hours=2)})
    assert is_prime(_target([w], ttype="milky_way"), min_peak_alt=40,
                    min_window_hours=1.0, dark_intervals=[],
                    obs_mode="binoculars")


def test_cutoff_path_planet_lower_alt():
    """Planet with cutoff, alt 25° → passes planet threshold (20°)."""
    w = _win(start_h=0, end_h=4, peak_alt=25.0, moon_interference=True,
             cutoffs={"binoculars": _BASE + timedelta(hours=2)})
    assert is_prime(_target([w], ttype="planet"), min_peak_alt=40,
                    min_window_hours=1.0, dark_intervals=[],
                    obs_mode="binoculars")


# ---------------------------------------------------------------------------
# Naked eye: geometric window, moon interference ignored
# ---------------------------------------------------------------------------

def test_naked_eye_no_cutoffs_no_dark_intervals():
    """Naked eye with no cutoffs and no dark intervals → uses geometric window."""
    w = _win(start_h=0, end_h=4, moon_interference=True)  # no cutoffs, mi=True
    # Old code: no cutoffs → dark-interval fallback → False (no dark intervals)
    # New code: naked_eye special case → geometric window 4h ≥ 1h → prime
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=[], obs_mode="naked_eye")


def test_naked_eye_geometric_window_too_short():
    """Naked eye geometric window < 1h → NOT prime."""
    w = _win(start_h=0, end_h=0.5, moon_interference=True)
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        dark_intervals=[], obs_mode="naked_eye")


def test_naked_eye_respects_peak_alt():
    """Naked eye geometric window with low peak alt → NOT prime."""
    w = _win(start_h=0, end_h=4, peak_alt=30.0, moon_interference=True)
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        dark_intervals=[], obs_mode="naked_eye")


def test_naked_eye_milky_way_skips_alt():
    """Naked eye MW skips altitude floor, duration-only."""
    w = _win(start_h=0, end_h=2, peak_alt=5.0, moon_interference=True)
    assert is_prime(_target([w], ttype="milky_way"), min_peak_alt=40,
                    min_window_hours=1.0, dark_intervals=[],
                    obs_mode="naked_eye")


# ---------------------------------------------------------------------------
# Astrophotography: no cutoff path → dark-interval fallback still applies
# ---------------------------------------------------------------------------

def test_astrophotography_no_cutoff_path():
    """Astrophotography never takes cutoff path — falls through to dark intervals."""
    w = _win(start_h=0, end_h=4, moon_interference=True,
             cutoffs={"astrophotography": _BASE + timedelta(hours=2)})
    # Even with cutoffs, astrophotography skips the cutoff path
    # Empty dark intervals → NOT prime
    assert not is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                        dark_intervals=[], obs_mode="astrophotography")


def test_astrophotography_dark_interval_ok():
    """Astrophotography with sufficient dark-interval overlap → prime."""
    w = _win(start_h=0, end_h=4, moon_interference=True)
    di = [(_BASE - timedelta(hours=1), _BASE + timedelta(hours=5))]
    assert is_prime(_target([w]), min_peak_alt=40, min_window_hours=1.0,
                    dark_intervals=di, obs_mode="astrophotography")
