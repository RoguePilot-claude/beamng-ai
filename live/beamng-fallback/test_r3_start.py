"""After our own teleport the car must stand where it started, facing the same way."""
import csv
import math
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
import mcp_probe  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


class Misplaced(FakeGame):
    """safeTeleport lands `off` m to the side and `turned` degrees round."""

    def __init__(self, off=0.0, turned=0.0, **kw):
        self.off, self.turned, self.top = off, math.radians(turned), 0.0
        super().__init__(**kw)

    def teleport(self, *a):
        super().teleport(*a)
        self.y += self.off
        self.psi += self.turned
        self.top = 0.0  # speed since the teleport

    def _ticks(self, n):
        super()._ticks(n)
        self.top = max(self.top, self.v)


def ready(game, stepping=True):
    b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
    b.spawn_car()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge_core.prepare(b)
    if not stepping:
        b._ge("be:setPhysicsRunning(true)")
        b.stepping = b.deterministic = False
    return b


@pytest.mark.parametrize("stepping", [True, False], ids=["paused", "real_time"])
@pytest.mark.parametrize("off, turned, wrong", [
    (0, 0, False), (2.5, 0, False), (0, -25, False), (3.5, 0, True), (0, 180, True), (0, -35, True),
    (math.nan, 0, True)])
def test_check_after_a_teleport(off, turned, wrong, stepping):
    game = Misplaced(off, turned, fps=1000 if stepping else 200)  # 200: one 5 ms tick a frame
    try:
        b = ready(game, stepping)
        if not wrong:
            b.reset()
            for _ in range(10):
                b.send(0.0, 1.0)
                b.step(0.05)
                s = b.read_state()
            assert s["vx"] > 0.5
        else:
            with pytest.raises(mcp_backend.NotAtStart) as e:
                b.reset()
            assert "\n" not in str(e.value)
            with pytest.raises(mcp_backend.McpError, match="refusing throttle"):
                b.send(0.0, 1.0)
                b.step(0.05)
            assert game.top == 0 and game.inp["throttle"] == 0
        b.close()
        assert game.running
    finally:
        game.close()


def test_a_car_on_its_side_is_not_driven():
    game = Misplaced()
    try:
        b = ready(game)
        game.ge.execute("local v = getObjectByID(7) function v:getDirectionVectorUp() return vec3(0, 1, 0) end")
        with pytest.raises(mcp_backend.NotAtStart, match="tilted 90 degrees"):
            b.reset()
        b.close()
    finally:
        game.close()


def test_calibrate_ends_with_one_line(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda text="": "")
    game, out = Misplaced(turned=180), str(tmp_path / "cal.csv")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(SystemExit) as e:
                bridge_core.cli(["calibrate", "--port", str(game.port), "--out", out], backend=mcp_backend)
        assert "turned 180 degrees" in e.value.code and "\n" not in e.value.code
        assert game.running and game.top == 0 and list(csv.DictReader(open(out))) == []
    finally:
        game.close()


def test_the_drive_probe_says_fail(capsys):
    game = Misplaced(turned=180)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert mcp_probe.main(["--port", str(game.port), "--drive"]) == 1
    finally:
        game.close()
    assert "reset keeps the heading: FAIL, stopping: moving the car back" in capsys.readouterr().out
