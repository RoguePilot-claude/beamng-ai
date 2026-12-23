"""Emergency stops stay stopped, the trace cannot disable the watchdog, arcade reverse."""
import signal
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from mcp_client import McpError  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

lost = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")


class Reverse(FakeGame):
    """The fake game, able to roll backwards: in arcade mode a held brake is reverse throttle."""

    def electric(self, key):
        return getattr(self, "mode", "arcade") if key == "gearboxMode" else super().electric(key)

    def _ticks(self, n):
        for _ in range(n):
            self._due()
            i, dt = self.inp, self.tick
            brake, park = i["brake"], i["parkingbrake"]
            a = 4 * i["throttle"] - 0.0015 * self.v * abs(self.v)
            hold = 9 * max(brake, park)
            if brake and not park and self.v <= 0 and getattr(self, "mode", "arcade") == "arcade":
                a, hold = a - 4 * brake, 0
            v = self.v + a * dt
            self.v = max(0.0, v - hold * dt) if v > 0 else min(0.0, v + hold * dt)
            self.x += self.v * dt
            self.count += 1
            if self.hooked and self.hooks_fire:
                self.ve.globals().onPhysicsStep(dt)


def connect(game, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mcp_backend.connect(game.port, **kw)


@pytest.fixture
def game():
    g = FakeGame()
    yield g
    g.close()


def fly(b, game):
    for _ in range(40):
        b.send(0.0, 1.0)
        b.step(0.05)
    assert game.v > 3 and game.inp["throttle"] == 1


def silence(b, frames=150):
    """Physics runs on with no command: what a hung program looks like."""
    b._ge(b._step_frames(frames))
    time.sleep(1.0)


def only_steps(b, game):
    for _ in range(60):
        b.step(0.05)
        assert game.inp["throttle"] == 0
        assert max(game.inp["brake"], game.inp["parkingbrake"]) == 1
    assert game.v < 0.5


def test_bare_step_after_a_watchdog_trip(game):
    b = connect(game)
    fly(b, game)
    silence(b)
    only_steps(b, game)
    b.send(0.0, 1.0)  # a new command drives again
    b.step(0.5)
    assert game.inp["throttle"] > 0
    b.close()


def test_bare_step_after_a_reset(game):
    b = connect(game)
    fly(b, game)
    with game.lock:
        game.x += 20.0
    silence(b, 40)
    with pytest.raises(McpError, match="reset or moved"):  # said once
        b.step(0.05)
    only_steps(b, game)
    b.close()


@lost
def test_bare_step_after_a_swallowed_ctrl_c(game):
    b = connect(game)
    fly(b, game)

    class Dying:
        def __del__(self):
            signal.raise_signal(signal.SIGINT)

    Dying()
    with pytest.raises(KeyboardInterrupt):
        b.step(0.05)
    only_steps(b, game)  # the program caught it and carries on
    b.close()


def test_a_long_step_keeps_the_pedal(game):
    b = connect(game)
    b.send(0.0, 1.0)
    b.step(3.0)
    assert game.inp["throttle"] == 1 and game.v > 8
    b.close()


def test_a_failing_trace_leaves_the_watchdog(game):
    b = connect(game)
    fly(b, game)
    b._vehicle_extra("function() aiBridgeV.traceOn(4) return 1 end")
    game.ve.execute("function obj:getDirectionVector() error('nope') end")
    silence(b)
    assert game.inp["throttle"] == 0 and max(game.inp["brake"], game.inp["parkingbrake"]) == 1
    b.close()


def test_measure_delays_reports_a_failing_trace(game):
    b = connect(game)
    game.ve.execute("function obj:getDirectionVector() error('nope') end")
    with pytest.raises(McpError, match="delay measurement failed in the car.*nope"):
        b.measure_delays(trials=1)
    b.close()


@pytest.mark.parametrize("mode, pedals", [("arcade", (0, 1)), ("realistic", (1, 0))])
@pytest.mark.parametrize("how", ["failsafe", "speed cap"])
def test_braking_while_rolling_backwards(mode, pedals, how):
    game = Reverse()
    try:
        b = connect(game)
        with game.lock:
            game.mode, game.v = mode, -4.0
        if how == "failsafe":
            b._ge(b._to_vehicle("aiBridgeV.failsafe()"))
        else:
            b.max_speed = 1.0
            b.apply(throttle=0.0, brake=0.0, parkingbrake=0.0)
            b.step(0.05)
        silence(b, 20)
        assert (game.inp["brake"] > 0, game.inp["parkingbrake"] > 0) == pedals
        silence(b, 400)
        assert abs(game.v) < 0.6
        b.close()
    finally:
        game.close()
