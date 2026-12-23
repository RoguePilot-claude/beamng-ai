"""A calibrate row says what the game got."""
import csv
import io
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
import bridge_core  # noqa: E402
from hill import Hill  # noqa: E402

CAP = 40 / 3.6


class Logged(Hill):
    def __init__(self, slope):
        self.log = []  # (throttle - brake) the physics used, per tick
        super().__init__(slope)

    def _ticks(self, n):
        for _ in range(n):
            super()._ticks(1)
            self.log.append((self.inp["throttle"] - self.inp["brake"], self.v))


def record(slope):
    """Full throttle up to and past the cap, then coast. [(row pedal, game pedals, speeds)]"""
    game, out = Logged(slope), []
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        b.max_speed = CAP
        text = io.StringIO()

        class Writer(csv.DictWriter):
            def writerow(self, row):
                out.append((row["pedal"], [p for p, _ in game.log], [v for _, v in game.log]))
                game.log.clear()

        rec = bridge_core.Recorder(b, Writer(text, bridge_core.CSV_FIELDS))
        rec.run, rec.manoeuvre, rec.pending, rec.z0 = 1, "accel", None, None
        game.log.clear()
        rec.drive(lambda s, t: (0.0, 1.0 if t < 8 else 0.0), 12)
        b.close()
        return out
    finally:
        game.close()


@pytest.mark.parametrize("slope", [0.0, 2.0])
def test_rows_match_the_game(slope):
    rows = record(slope)
    for pedal, got, _ in rows:
        assert pedal == pytest.approx(sum(got) / len(got), abs=0.02)
    early = [(p, g, v) for p, g, v in rows if p == 1.0 and max(v) <= CAP - 2 / 3.6]
    assert early and all(set(g) == {1.0} for _, g, _ in early)
    assert all(min(g) >= 0 for _, g, v in rows if max(v) < CAP - 0.05)
    assert any(p not in (0.0, 1.0) for p, _, _ in rows)  # the cap did act, and is recorded
