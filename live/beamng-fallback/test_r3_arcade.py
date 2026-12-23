"""A gearbox that stays in arcade mode: a brake held at rest is reverse throttle there."""
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


class Arcade(FakeGame):
    """Reverses under a held brake. The tick is fine enough that set-up does not trip the watchdog."""

    def __init__(self, stuck=True, reports=True, drive=True):
        self.mode, self.stuck, self.reports, self.drive, self.back = "arcade", stuck, reports, drive, 0.0
        super().__init__(tick=0.001)

    def gearbox(self, mode):
        if not self.stuck:
            self.mode = mode

    def electric(self, key):
        if key == "gearboxMode":
            return self.mode if self.reports else None
        if key == "gear" and not self.drive:
            return "N"  # Drive can never be confirmed
        return super().electric(key)

    def _ticks(self, n):
        for _ in range(n):
            self._due()
            i, dt = self.inp, self.tick
            foot, park = i["brake"], i["parkingbrake"]
            push, hold = 4 * i["throttle"] - 0.0015 * self.v * abs(self.v), 9 * max(foot, park)
            if self.mode == "arcade" and foot and self.v < 0.1:
                push, hold = push - 4 * foot, 9 * park
            v = self.v + push * dt
            self.v = max(0.0, v - hold * dt) if v > 0 else min(0.0, v + hold * dt)
            self.x += self.v * dt
            self.count += 1
            self.back = min(self.back, self.v)
            if self.hooked and self.hooks_fire:
                self.ve.globals().onPhysicsStep(dt)


@pytest.mark.parametrize("cap", [50.0, None])
@pytest.mark.parametrize("kw", [{}, {"reports": False}, {"drive": False}, {"stuck": False}],
                         ids=["stays_arcade", "mode_not_reported", "no_drive", "realistic"])
def test_never_reverses(kw, cap):
    game = Arcade(**kw)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = mcp_backend.connect(game.port, max_speed=cap)  # brake held at rest for seconds
            b.reset()  # and again, as before every calibration run
        assert game.back > -0.05
        for pedal, steps in ((1.0, 30), (-1.0, 40)):  # drives, brakes to rest and stays there
            for _ in range(steps):
                b.send(0.0, pedal)
                b.step(0.05)
            if pedal > 0:
                assert game.v > 4
        b.step(2.0)  # one long step with the brake still asked for
        assert abs(game.v) < 0.05 and game.back > -0.05
        b.send(0.0, 1.0)
        b.step(0.5)
        assert game.v > 1  # the parking brake lets go again
        b.close()
        assert game.back > -0.05
    finally:
        game.close()
