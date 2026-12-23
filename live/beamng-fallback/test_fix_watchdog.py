"""Kill -9 from 50 km/h in both modes, and real-time jitter. Run with -s for the numbers."""
import math
import subprocess
import sys
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

V50 = 50 / 3.6
REAL_SPEED = dict(tick=0.005, fps=200)  # the fake's default runs about 5x faster than real


def connect(port, realtime):
    b = mcp_backend.McpBridge(*mcp_backend.find_server(port))
    b.spawn_car()
    if realtime:
        b.start_stepping = lambda: (setattr(b, "hook_proven", True), False)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bridge_core.prepare(b)


def tick(b, pedal):
    b.read_state()
    b.send(0.0, pedal)
    b.step(0.05)


def child(port, realtime):
    b = connect(port, realtime)
    while b.read_state()["vx"] < V50:
        tick(b, 0.8)
    print("READY", flush=True)
    while True:
        tick(b, 0.1)


@pytest.mark.parametrize("realtime", [False, True], ids=["stepping", "realtime"])
def test_stop_after_kill(realtime):
    game = FakeGame(**REAL_SPEED)
    p = subprocess.Popen([sys.executable, "-B", __file__, str(game.port), str(int(realtime))],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert p.stdout.readline().strip() == "READY"
        p.kill()
        p.wait()
        with game.lock:
            v, x, y, count = game.v, game.x, game.y, game.count
            game.running = True  # paused stepping: the user presses J
        end = time.monotonic() + 30
        while time.monotonic() < end and game.v > 0.3:
            time.sleep(0.01)
        seconds, metres = (game.count - count) * game.tick, math.hypot(game.x - x, game.y - y)
        print(f"\n{'realtime' if realtime else 'stepping'}: killed at {v * 3.6:.0f} km/h, "
              f"stopped after {seconds:.2f} sim s, {metres:.1f} m")
        assert game.v <= 0.3
        assert seconds < (2.45 if realtime else 1.85)  # braking alone is about 1.5 s
    finally:
        p.kill()
        game.close()


def test_late_replies_do_not_trip_the_watchdog():
    game = FakeGame(**REAL_SPEED)
    try:
        b = connect(game.port, realtime=True)
        t0, c0 = time.monotonic(), game.count
        game.reply_delay = 0.2
        before = game.ve.eval("aiBridgeV.trips or 0")
        end = time.monotonic() + 20
        while time.monotonic() < end:
            tick(b, 0.2)
            assert not game.ve.eval("aiBridgeV.braking")
        assert game.ve.eval("aiBridgeV.trips") == before
        ratio = (game.count - c0) * game.tick / (time.monotonic() - t0)
        print(f"\nsim/wall {ratio:.2f}")
        assert 0.8 < ratio < 1.2
        time.sleep(1.0)  # silence must still trip it
        assert game.ve.eval("aiBridgeV.trips") == before + 1
    finally:
        game.close()


if __name__ == "__main__":
    child(int(sys.argv[1]), sys.argv[2] == "1")
