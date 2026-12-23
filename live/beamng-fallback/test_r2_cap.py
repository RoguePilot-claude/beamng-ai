import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
import bridge_core  # noqa: E402
from hill import Hill  # noqa: E402

CAP = 30 / 3.6


def run(slope):
    game = Hill(slope)
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        b.max_speed = CAP
        game.vmax, game.brakes = 0.0, []
        below = []  # throttle while still 0.6 m/s under the cap
        for _ in range(200):
            b.send(0.0, 1.0)
            if 1 < game.v < CAP - 0.6:
                below.append(game.inp["throttle"])
            b.step(0.05)
        top, brakes = game.vmax, list(game.brakes)
        for pedal in (0.0, 1.0):  # one long step, coasting and then at full throttle
            game.vmax = 0.0
            b.send(0.0, pedal)
            b.step(3.0)
            top = max(top, game.vmax)
        b.close()
        return top, brakes, below
    finally:
        game.close()


def test_holds_the_cap_downhill():
    top, _, _ = run(2.0)
    assert top * 3.6 <= 31.0


def test_leaves_the_flat_alone():
    top, brakes, below = run(0.0)
    assert not brakes and below and min(below) == 1.0
    assert CAP - 0.3 < top <= CAP + 0.1


def test_probe_holds_its_cap_downhill(capsys):
    import mcp_probe
    game = Hill(2.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mcp_probe.drive(game.port, max_speed=30.0)
        assert game.vmax * 3.6 <= 31.0
        assert "be:physicsStep is synchronous: False" in capsys.readouterr().out
    finally:
        game.close()
