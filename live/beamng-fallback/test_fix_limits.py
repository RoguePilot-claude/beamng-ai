import csv
import json
import math
import threading
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
import bridge_core  # noqa: E402
import mcp_probe  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


class Watch:
    """Highest speed and furthest distance the fake car reaches."""

    def __init__(self, game):
        self.game, self.v, self.d, self.stop = game, 0.0, 0.0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while not self.stop:
            self.v = max(self.v, self.game.v)
            self.d = max(self.d, math.hypot(self.game.x, self.game.y))
            time.sleep(0.001)


def test_probe_stays_under_30(capsys):
    game = FakeGame()
    watch = Watch(game)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mcp_probe.drive(game.port)
    finally:
        watch.stop = True
        game.close()
    out = capsys.readouterr().out
    print(f"probe top speed {watch.v * 3.6:.1f} km/h")
    assert watch.v * 3.6 <= 30.5 and "FAIL" not in out and "could not tell" not in out


def test_vehicle_holds_the_limits_by_itself():
    game = FakeGame()
    try:
        b = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
        b.spawn_car()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.prepare(b)
        b.max_speed, b.max_distance = 10.0, 100.0
        watch = Watch(game)
        for _ in range(400):  # full throttle, and nothing in the program limits it
            b.send(0.0, 1.0)
            b.step(0.05)
        watch.stop = True
        assert watch.v < 10.6 and watch.d < 115 and game.v < 0.5
    finally:
        game.close()


def test_calibrate_is_cut_short_and_marked(tmp_path, monkeypatch, capsys):
    game = FakeGame()
    watch = Watch(game)
    asked = []
    monkeypatch.setattr("builtins.input", lambda text="": asked.append((text, game.x)) or "")
    out = str(tmp_path / "cal.csv")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bridge_core.main(["calibrate", "--port", str(game.port), "--out", out,
                              "--max-speed", "80", "--max-distance", "150"], backend=mcp_backend)
    finally:
        watch.stop = True
        game.close()
    text, x_when_asked = asked[0]
    assert x_when_asked == 0 and "22 runs" in text and "80 km/h" in text and "m in every direction" in text
    meta = json.load(open(out + ".meta.json"))
    assert {c["reason"] for c in meta["cut_short"]} == {"distance"}  # targets adapt to the speed cap
    assert max(int(r["run"]) for r in csv.DictReader(open(out))) == 22
    print(f"calibrate top {watch.v * 3.6:.1f} km/h, furthest {watch.d:.0f} m, "
          f"cut runs {len(meta['cut_short'])}")
    assert watch.v * 3.6 <= 81 and watch.d <= 150 + 60
