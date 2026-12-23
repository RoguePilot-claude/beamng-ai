import subprocess
import warnings
from pathlib import Path

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


def original_vehicle_code():
    """VE_INSTALL as first committed: what may still be loaded in the car."""
    root = Path(__file__).parent.parent
    first = subprocess.check_output(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=root, text=True).strip()
    text = subprocess.check_output(["git", "show", f"{first}:beamng-fallback/mcp_backend.py"], cwd=root, text=True)
    return text.split('VE_INSTALL = r"""')[1].split('"""')[0]


def test_old_vehicle_code_is_replaced():
    game = FakeGame()
    try:
        with game.lock:
            game.ve.execute(original_vehicle_code() + "\naiBridgeV.armed = true")
            game.ve.execute("OLD = aiBridgeV")
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        for _ in range(20):
            b.send(0.0, 0.8)
            b.step(0.05)
        assert game.v > 2
        assert game.ve.eval("aiBridgeV.version") == mcp_backend.VE_VERSION
        assert not game.ve.eval("OLD.armed")
        b.close()
    finally:
        game.close()
