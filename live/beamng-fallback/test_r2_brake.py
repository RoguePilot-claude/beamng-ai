import time

import pytest

pytest.importorskip("lupa")

from test_mcp_backend import cleanup, drive, ready  # noqa: E402,F401


@pytest.mark.parametrize("broken", ["function() error('gone') end", "nil",
                                    "function() return 0/0, 0, 0 end"])
def test_brakes_when_the_speed_cannot_be_read(broken):
    game, b = ready()
    drive(b, 0.2, 1.0, 2.0)
    assert game.v > 3
    with game.lock:
        game.ve.execute(f"obj.getVelocityXYZ = {broken}")
        game.running = True  # the program is gone and the user unpaused
    end = time.monotonic() + 15
    while time.monotonic() < end and game.v > 0:
        time.sleep(0.05)
    assert game.v == 0
    assert game.inp["brake"] == 1 and game.inp["throttle"] == 0 and game.inp["steering"] == 0
