import numpy as np
import pytest

from helpers import circle
from track import SPACING, Track, TrackBank


@pytest.fixture(scope="module")
def tracks():
    rng = np.random.default_rng(42)
    return [Track.random(rng) for _ in range(60)]


@pytest.mark.parametrize("ccw", [True, False])
def test_circle_curvature_sign_and_size(ccw):
    t = circle(60, ccw=ccw)
    np.testing.assert_allclose(t.curvature, (1 if ccw else -1) / 60, rtol=0.02)


def test_heading_points_along_the_track(tracks):
    for t in tracks:
        d = np.roll(t.points, -1, 0) - t.points
        h = np.arctan2(d[:, 1], d[:, 0])
        assert np.abs(np.angle(np.exp(1j * (h - t.heading)))).max() < 0.3  # chord vs tangent differ by ~SPACING/2/radius


def test_spacing_and_length(tracks):
    for t in tracks:
        gap = np.linalg.norm(np.roll(t.points, -1, 0) - t.points, axis=1)
        np.testing.assert_allclose(gap, SPACING, rtol=0.02)
        assert t.length == pytest.approx(gap.sum(), rel=0.01)


def test_curvature_adds_up_to_one_turn(tracks):
    for t in tracks:
        assert abs(t.curvature.sum() * SPACING) == pytest.approx(2 * np.pi, rel=0.01)


def test_random_tracks_are_drivable(tracks):
    for t in tracks:
        assert np.isfinite(t.points).all()
        assert 1 / np.abs(t.curvature).max() > t.half_width  # inside edge must not fold over
    assert 0.3 < np.mean([t.curvature.sum() > 0 for t in tracks]) < 0.7  # both directions


def test_mirrored_track_swaps_left_and_right(tracks):
    for t in tracks:
        m = t.mirrored()
        assert m.half_width == t.half_width and abs(m.n - t.n) <= 2
        assert m.curvature.sum() == pytest.approx(-t.curvature.sum(), rel=0.01)
        # mirroring smooths the corners a second time, so peaks are only roughly equal
        assert m.curvature.max() == pytest.approx(-t.curvature.min(), rel=0.1, abs=1e-3)
        assert m.curvature.min() == pytest.approx(-t.curvature.max(), rel=0.1, abs=1e-3)


def test_json_round_trip(tmp_path):
    t = Track.random(np.random.default_rng(3), "x")
    t.to_json(tmp_path / "t.json")
    u = Track.from_json(tmp_path / "t.json")
    assert u.half_width == t.half_width and u.name == "x" and abs(u.n - t.n) <= 2
    gap = np.linalg.norm(u.points[:, None] - t.points[None], axis=2).min(1)
    assert gap.max() < SPACING / 2 + 0.2


def test_bank_index_wraps_within_its_own_track():
    a, b = circle(40), circle(70)
    bank = TrackBank([a, b])
    assert bank.idx(1, 0) == a.n
    assert bank.idx(1, b.n) == a.n and bank.idx(1, -1) == a.n + b.n - 1
    assert bank.idx(0, 5 * a.n + 3) == 3 and bank.idx(0, -1) == a.n - 1
