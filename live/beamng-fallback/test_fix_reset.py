import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


def drive(b, pedal, n):
    for _ in range(n):
        b.send(0.0, pedal)
        b.step(0.05)
        b.read_state()


@pytest.mark.parametrize("back", [0.0, 2.0, 40.0], ids=["in_place", "2m", "40m"])
def test_reset_while_driving_stops(back):
    """R in the game: the car is stationary, maybe where it was. No reset callback here."""
    game = FakeGame()
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        drive(b, 0.8, 60)
        assert game.v > 5
        with game.lock:
            game.x -= back
            game.v = 0.0
        with pytest.raises(mcp_backend.McpError, match="reset or moved"):
            drive(b, 0.8, 3)
        with pytest.raises(mcp_backend.McpError, match="refusing throttle"):
            drive(b, 0.8, 1)
        drive(b, -1.0, 3)
        assert game.inp["throttle"] == 0 and game.v < 0.5
        b.close()
    finally:
        game.close()


def test_vehicle_callback_is_counted():
    game = FakeGame()
    try:
        game.ve.execute("function onVehicleReset() end")
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        drive(b, 0.0, 2)
        with game.lock:
            game.ve.execute("onVehicleReset()")
        with pytest.raises(mcp_backend.McpError, match="reset or moved"):
            drive(b, 0.0, 2)
    finally:
        game.close()


def test_own_reset_is_not_reported():
    game = FakeGame()
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        drive(b, 0.8, 60)
        b.reset()
        drive(b, 0.8, 20)
        assert not b.reset_seen
    finally:
        game.close()
