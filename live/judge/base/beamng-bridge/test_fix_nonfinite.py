import csv
import io
import math

import pytest

import bridge_core
import conventions as cv
from fake_car import FakeBridge

BAD = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", BAD)
def test_clip_refuses(bad):
    with pytest.raises(ValueError):
        cv.clip(bad)


@pytest.mark.parametrize("bad", BAD)
def test_unreadable_speed_brakes(bad):
    assert bridge_core.hold_speed(10.0, bad) == -1.0


def test_recorder_brakes_and_stops_on_unreadable_state():
    sent = []

    class B:
        deterministic = True

        def read_state(self):
            return dict(x=0, y=0, z=0, psi=0, r=0, vx=float("nan"), vy=0)

        def send(self, steer, pedal):
            sent.append((steer, pedal))

        def step(self, dt):
            pass

    rec = bridge_core.Recorder(B(), csv.DictWriter(io.StringIO(), bridge_core.CSV_FIELDS))
    rec.manoeuvre, rec.z0, rec.pending = "x", None, None
    with pytest.raises(RuntimeError, match="unreadable"):
        rec.drive(lambda s, t: (0.0, 1.0), 1.0)
    assert sent == [(0.0, -1.0)]
