import csv
import json
import math
import warnings

import bridge_core
from fake_car import FakeBridge


def record(tmp_path, max_speed=80 / 3.6, max_distance=300.0):
    out = str(tmp_path / "cal.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge_core.calibrate(bridge_core.prepare(FakeBridge()), out, max_speed, max_distance)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    with open(out + ".meta.json") as f:
        meta = json.load(f)
    runs = {}
    for r in rows:
        runs.setdefault(int(r["run"]), []).append(r)
    return runs, meta


def speed(r):
    return math.hypot(float(r["vx"]), float(r["vy"]))


def test_runs_adapt_to_the_defaults(tmp_path):
    runs, meta = record(tmp_path)
    cap = 80 / 3.6
    assert meta["limits"] == {"max_speed_ms": cap, "max_distance_m": 300.0}
    assert len(runs) == 24 and all(c["reason"] == "distance" for c in meta["cut_short"])
    assert max(speed(r) for rows in runs.values() for r in rows) <= cap
    # run 2, full throttle: ends at the cap and keeps its coast-down
    assert any(float(r["pedal"]) == 0 for r in runs[2])
    for rows in runs.values():
        if rows[0]["manoeuvre"] in ("brake", "brake_turn"):
            assert any(float(r["pedal"]) < 0 for r in rows)
    circles = [rows for rows in runs.values() if rows[0]["manoeuvre"] == "circle"][1:]
    for rows in circles:  # about 3 s at the cap, not the 80 s limit
        held = [r for r in rows if speed(r) >= cap - 1.5]
        assert not held or len(held) * 0.05 < 5


def test_steer_flicks_are_never_cut_short(tmp_path):
    runs, meta = record(tmp_path, max_speed=30 / 3.6, max_distance=100.0)
    assert not {23, 24} & {c["run"] for c in meta["cut_short"]}
    for n, first in ((23, 0.6), (24, -0.6)):
        steer = [float(r["steer"]) for r in runs[n]]
        assert steer.count(first) == steer.count(-first) == 20


def test_braking_at_the_distance_limit_is_recorded(tmp_path):
    runs, meta = record(tmp_path, max_distance=100.0)
    cut = {c["run"] for c in meta["cut_short"]}
    assert cut
    for n in cut:
        assert float(runs[n][-1]["pedal"]) == -1 and speed(runs[n][-1]) < 2


def test_command_line_defaults_and_the_bridge_s_own_cap(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(bridge_core, "calibrate", lambda b, out, *limits: seen.append(limits))
    monkeypatch.setattr("builtins.input", lambda text="": "")

    class Backend:
        add_arguments = staticmethod(lambda parser: None)
        open_bridge = staticmethod(lambda args: FakeBridge())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge_core.main(["calibrate", "--out", str(tmp_path / "c.csv")], backend=Backend)
    assert seen == [(80 / 3.6, 300.0)]


def test_calibrate_keeps_the_bridge_s_cap(tmp_path):
    out = str(tmp_path / "cal.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge = bridge_core.prepare(FakeBridge())
        bridge.max_speed = 50 / 3.6
        bridge_core.calibrate(bridge, out)
    with open(out) as f:
        top = max(speed(r) for r in csv.DictReader(f))
    with open(out + ".meta.json") as f:
        assert json.load(f)["limits"]["max_speed_ms"] == 50 / 3.6
    assert top <= 50 / 3.6 + 1.1  # this fake bridge holds nothing itself: the recorder backstop


def test_step_steers_still_steer_and_circles_end_at_the_cap(tmp_path):
    runs, meta = record(tmp_path)
    for rows in runs.values():
        if rows[0]["manoeuvre"] == "step_steer":
            assert sum(float(r["steer"]) != 0 for r in rows) == 100  # the full 5 s
    cut = {c["run"] for c in meta["cut_short"]}
    assert not cut & {n for n, rows in runs.items() if rows[0]["manoeuvre"] == "step_steer"}
    for rows in runs.values():
        if rows[0]["manoeuvre"] == "circle":
            assert len(rows) * 0.05 < 60
