import os
import signal
import threading
import time

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from test_mcp_backend import cleanup, drive, ready  # noqa: E402,F401

LINE = "Could not confirm the car stopped"


def test_close_returns_with_the_car_at_rest_despite_a_second_ctrl_c(capsys):
    game, b = ready()
    drive(b, 0.0, 1.0, 3.0)
    assert game.v > 8
    again = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    again.start()
    b.close()
    again.join()
    assert game.v < 0.5 and game.running
    assert LINE not in capsys.readouterr().err


def test_close_says_when_it_cannot_confirm(capsys, monkeypatch):
    game, b = ready()
    drive(b, 0.0, 1.0, 3.0)
    with game.lock:
        game.ve.execute("aiBridgeV.failsafe = function() end aiBridgeV.tick = function() end")
    monkeypatch.setattr(mcp_backend, "STOP_WAIT", 1.0)
    start = time.monotonic()
    b.close()
    assert time.monotonic() - start < 4 and game.running
    err = capsys.readouterr().err
    assert err.count(LINE) == 1 and "press J" in err and "again" in err
