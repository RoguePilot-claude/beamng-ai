import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

REAL_SPEED = dict(tick=0.005, fps=200)


def moving(game, realtime=False):
    b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
    b.spawn_car()
    if realtime:
        b.start_stepping = lambda: (setattr(b, "hook_proven", True), False)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge_core.prepare(b)
    while b.read_state()["vx"] < 5:
        b.send(0.0, 0.8)
        b.step(0.05)
    return b


def stops(game, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end and game.v > 0:
        time.sleep(0.05)
    return game.v == 0


def test_watchdog_survives_a_missing_game_function():
    """obj:getPosition is unconfirmed in the real game: without it the car must still stop."""
    game = FakeGame()
    try:
        b = moving(game)
        with game.lock:
            game.ve.execute("obj.getPosition = nil")
            game.running = True  # the program is gone, the user unpauses
        assert stops(game)
    finally:
        game.close()


def test_reading_alone_does_not_hold_the_throttle():
    """Real time: a program that keeps asking for state but no longer commands."""
    game = FakeGame(**REAL_SPEED)
    try:
        b = moving(game, realtime=True)
        b.send(0.0, 0.8)
        end = time.monotonic() + 8
        while time.monotonic() < end and game.v > 0:
            b._sample = None
            b.sample()
            time.sleep(0.05)
        assert game.v == 0
    finally:
        game.close()
