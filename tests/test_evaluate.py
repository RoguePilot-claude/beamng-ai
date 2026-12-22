import numpy as np
import pytest

import evaluate
from helpers import circle, exact_mirror
from track import Track


class Fixed:
    """Stands in for a PPO model: always the same action."""

    def __init__(self, steer, pedal):
        self.a = [steer, pedal]

    def predict(self, obs, deterministic=True):
        return np.tile(self.a, (len(obs), 1)), None


@pytest.fixture(scope="module")
def tracks():
    rng = np.random.default_rng(8)
    return [Track.random(rng) for _ in range(12)]


@pytest.fixture(scope="module")
def baseline(tracks):
    return evaluate.run(tracks, None, False, 1.0, "steady")


def test_baseline_laps_a_circle_in_a_sensible_time():
    t = circle(60)
    lap = evaluate.run([t], None, False)[0]
    corner = np.sqrt(0.85 * 9.81 * 60)
    assert t.length / corner < lap < 1.5 * t.length / corner


def test_crash_and_stall_are_failures():
    assert np.isnan(evaluate.run([circle()], Fixed(0, 1), False)).all()
    assert np.isnan(evaluate.run([circle()], Fixed(0, 0), False)).all()


def test_result_does_not_depend_on_the_other_tracks(tracks, baseline):
    assert np.isfinite(baseline).any()
    np.testing.assert_array_equal(evaluate.run(tracks[::-1], None, False, 1.0, "steady")[::-1], baseline)


def test_mirrored_tracks_give_the_same_result(tracks, baseline):
    np.testing.assert_allclose(evaluate.run([exact_mirror(t) for t in tracks], None, False, 1.0, "steady"), baseline)


def test_strict_rule_is_never_easier(tracks, baseline):
    strict = evaluate.run(tracks, None, False, 0.0, "steady")
    ok = np.isfinite(strict)
    np.testing.assert_array_equal(strict[ok], baseline[ok])


def test_steady_baseline_finishes_nearly_everything():
    rng = np.random.default_rng(31)
    lap = evaluate.run([Track.random(rng) for _ in range(20)], None, False, baseline="steady")
    assert np.isfinite(lap).sum() >= 17


def test_randomised_run_is_repeatable(tracks):
    a, b = (evaluate.run(tracks[:4], None, True, 1.0, "steady") for _ in range(2))
    np.testing.assert_array_equal(a, b)
