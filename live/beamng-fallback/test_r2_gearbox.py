import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


class Gears(FakeGame):
    def __init__(self, reports):
        self.mode, self.reports, self.asked = "arcade", reports, []
        super().__init__()

    def gearbox(self, mode):
        self.asked.append(mode)
        self.mode = mode

    def electric(self, key):
        if key == "gearboxMode":
            return self.mode if self.reports else None
        return super().electric(key)


@pytest.mark.parametrize("reports", [True, False])
def test_close_puts_the_gearbox_mode_back(reports):
    game = Gears(reports)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = mcp_backend.connect(port=game.port)
        for _ in range(40):
            b.send(0.0, 1.0)
            b.step(0.05)
        assert game.mode == "realistic"
        b.close()
        end = time.monotonic() + 2
        while reports and game.mode != "arcade" and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.1)
        assert game.mode == ("arcade" if reports else "realistic")
        assert ("arcade" in game.asked) == reports
        assert game.v < 0.5 and game.inp["parkingbrake"] == 1 and game.inp["brake"] == 0
    finally:
        game.close()


class Shifts(Gears):
    """Choosing a gear switches an arcade car to realistic, as one source says of the game."""

    def shift(self, index):
        super().shift(index)
        self.mode = "realistic"


def wait_for(done):
    end = time.monotonic() + 2
    while not done() and time.monotonic() < end:
        time.sleep(0.02)
    return done()


@pytest.mark.parametrize("stepping", [True, False], ids=["paused", "real_time"])
def test_a_gear_command_alone_also_counts(stepping):
    game = Shifts(True)
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        assert b.start_stepping()
        if not stepping:
            b._ge("be:setPhysicsRunning(true)")
            b.stepping = False
        b.apply(gear=2, brake=1.0)
        b.step(0.1)
        assert wait_for(lambda: game.mode == "realistic") and game.asked == []
        b.sample()  # a report made after the change must not pass for the player's mode
        b.close()
        assert wait_for(lambda: game.mode == "arcade")
        assert wait_for(lambda: game.inp["parkingbrake"] == 1 and game.inp["brake"] == 0)
    finally:
        game.close()


def test_without_a_gear_command_the_gearbox_is_left_alone():
    game = Shifts(True)
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        assert b.start_stepping()
        b.apply(brake=1.0)
        b.step(0.1)
        b.close()
        time.sleep(0.2)
        assert game.asked == [] and game.mode == "arcade"
    finally:
        game.close()
