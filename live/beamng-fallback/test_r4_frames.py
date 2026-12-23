"""What the real game (0.41) did on 23 December: be:physicsStep(n) runs n rendered frames after the
call, a new call replaces them, and quatFromDir(d, up) keeps the car's direction."""

import time

import pytest

pytest.importorskip("lupa")
import mcp_backend  # first: it adds beamng-bridge to the path
import bridge_core
from fake_mcp_server import FakeGame


@pytest.fixture(params=[4, 9])  # physics ticks per frame: a fast and a slow screen
def ready(request):
    game = FakeGame(frame_ticks=request.param)
    b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
    b.spawn_car()
    bridge_core.prepare(b)
    yield game, b
    b.close()
    assert game.running and game.scale == 1  # unpaused, and out of slow motion
    game.close()


def test_a_step_is_as_long_as_asked_and_then_the_game_stands_still(ready):
    game, b = ready
    start = game.count
    b.step(1.0)
    assert abs((game.count - start) * game.tick - 1.0) < 0.05
    stopped = game.count
    time.sleep(0.1)
    assert game.count == stopped


def test_short_steps_add_up(ready):
    game, b = ready
    start = game.count
    for _ in range(40):
        b.step(0.05)
    assert abs((game.count - start) * game.tick - 2.0) < 0.05


def test_a_slow_step_is_not_cut_short(ready):
    game, b = ready
    game.frame = 0.02  # a 2 s step now takes far longer than the 0.3 s flush delay
    start = time.monotonic()
    before = game.count
    b.step(2.0)
    assert abs((game.count - before) * game.tick - 2.0) < 0.05
    assert b.flush_steps == 0 and time.monotonic() - start > 0.6


def test_the_teleport_keeps_the_direction(ready):
    game, b = ready
    b.reset()  # raises NotAtStart if the car was turned around
    assert abs(game.psi) < 0.1
