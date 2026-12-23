"""Ctrl+C at every stage of `mcp_probe.py --drive` must brake the car and unpause."""
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
import mcp_probe  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

# (method, which call): the seven checks in order, then the extra questions
STAGES = {"open": ("spawn_car", 1), "stepping": ("start_stepping", 1),
          "drive_gear": ("select_drive", 1), "wheel": ("probe_wheels", 1),
          "cg": ("measure_cg", 1), "turns_left": ("send", 30), "tidy": ("send", 81),
          "answers": ("measure_delays", 1), "reset": ("reset", 4)}


@pytest.mark.parametrize("stage", STAGES)
def test_ctrl_c(stage, monkeypatch):
    name, nth = STAGES[stage]
    original = getattr(mcp_backend.McpBridge, name)
    calls, fired = [0], []

    def interrupting(self, *a, **kw):
        calls[0] += 1
        out = original(self, *a, **kw)
        if calls[0] == nth:
            fired.append(1)
            raise KeyboardInterrupt
        return out

    monkeypatch.setattr(mcp_backend.McpBridge, name, interrupting)
    game = FakeGame()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(KeyboardInterrupt):
                mcp_probe.drive(game.port)
        assert fired
        end = time.monotonic() + 30
        while time.monotonic() < end and game.v > 0:
            time.sleep(0.05)
        assert game.running and game.v == 0 and game.inp["throttle"] == 0
    finally:
        game.close()
