"""Conformance tests every backend must pass against its own fake.

    class TestMine(BridgeContract):
        def make_bridge(self):
            return MyBridge(my_fake_game)   # connected, nothing spawned

The fake must drive: accelerate, brake to a stop, turn, and report wheels and
time. Passing says the backend fits the interface, NOT that the real game does
what the fake does.
"""

import csv
import json
import math

import pytest

import bridge_core

STATE_KEYS = {"x", "y", "z", "psi", "vx", "vy", "r", "delta", "time", "ax", "ay"}


class BridgeContract:
    def make_bridge(self):
        raise NotImplementedError

    def ready(self):
        bridge = self.make_bridge()
        status, detail = bridge.spawn_car()
        assert status in ("PASS", "UNKNOWN") and isinstance(detail, str)
        bridge_core.prepare(bridge)
        bridge.read_state()
        return bridge

    def drive(self, bridge, steer, pedal, seconds):
        state = bridge.read_state()
        for _ in range(round(seconds / 0.05)):
            bridge.send(steer, pedal)
            bridge.step(0.05)
            state = bridge.read_state()
        return state

    def test_is_a_bridge(self):
        assert isinstance(self.make_bridge(), bridge_core.BaseBridge)

    def test_state_keys_and_step_size(self):
        b = self.ready()
        first = b.read_state()
        assert STATE_KEYS <= set(first)
        assert all(math.isfinite(first[k]) for k in STATE_KEYS)
        b.step(0.05)
        assert b.read_state()["time"] - first["time"] == pytest.approx(0.05, abs=0.01)

    @pytest.mark.parametrize("sign", [1, -1])
    def test_positive_steer_is_left(self, sign):
        b = self.ready()
        start = b.read_state()
        s = self.drive(b, 0.3 * sign, 0.4, 2.0)
        assert s["vx"] > 1
        assert s["r"] * sign > 0 and s["delta"] * sign > 0
        dx, dy = s["x"] - start["x"], s["y"] - start["y"]
        left_of_start = dy * math.cos(start["psi"]) - dx * math.sin(start["psi"])
        assert left_of_start * sign > 0

    def test_brake_stops_without_reversing(self):
        b = self.ready()
        self.drive(b, 0.0, 1.0, 3.0)
        s = self.drive(b, 0.0, -1.0, 8.0)
        assert -0.2 < s["vx"] < 0.5

    def test_reading_twice_without_advancing_changes_nothing(self):
        b = self.ready()
        first = self.drive(b, 0.2, 0.8, 1.0)
        again = b.read_state()
        assert again == first and again["ax"] != 0
        b.send(0.2, 0.8)
        b.step(0.05)
        after = b.read_state()
        assert after["ax"] != 0 and after["r"] != 0

    def test_park_holds_and_send_releases(self):
        b = self.ready()
        self.drive(b, 0.0, 1.0, 1.0)
        self.drive(b, 0.0, -1.0, 6.0)
        b.park()
        still = self.drive_parked(b, 1.0)
        assert abs(still["vx"]) < 0.5
        assert self.drive(b, 0.0, 1.0, 1.0)["vx"] > 1

    def drive_parked(self, bridge, seconds):
        for _ in range(round(seconds / 0.05)):
            bridge.step(0.05)
        return bridge.read_state()

    def test_commands_are_clipped(self):
        b = self.ready()
        b.send(5, -5)
        assert (b.steer, b.pedal) == (1.0, -1.0)

    def test_reset_is_stationary(self):
        b = self.ready()
        self.drive(b, 0.2, 1.0, 2.0)
        b.reset()
        s = b.read_state()
        assert abs(s["vx"]) < 0.5 and s["r"] == 0 and (s["ax"], s["ay"]) == (0, 0)

    def test_road_network_shape(self):
        net = self.ready().road_network()
        for road in net.values():
            for edge in road["edges"]:
                assert all(len(edge[k]) >= 2 for k in ("left", "middle", "right"))

    def test_metadata_is_json(self):
        meta = self.ready().metadata()
        json.dumps(meta, default=str)
        assert set(meta["assists"]) == {"abs", "esc", "tcs"}
        assert meta["delta_source"] in ("measured", "estimated")

    def test_probe_runs_every_check(self):
        results = bridge_core.probe(self.make_bridge)
        assert {n: r[0] for n, r in results.items() if r[0] == "FAIL"} == {}

    def test_calibrate_writes_agreed_columns(self, tmp_path):
        out = str(tmp_path / "cal.csv")
        bridge_core.calibrate(self.ready(), out)
        with open(out) as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == bridge_core.CSV_FIELDS
        assert int(rows[-1]["run"]) == bridge_core.CALIBRATE_RUNS == 24
