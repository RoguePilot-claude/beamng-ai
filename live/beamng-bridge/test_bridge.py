"""Core tests. Run: python -m pytest -q   (numpy and pytest; no BeamNG, no beamngpy)."""

import csv
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import bridge_core as bc
import conventions as cv
from bridge_contract import BridgeContract
from fake_car import UP, FakeBridge, FakeCar

def test_left_is_anticlockwise_of_forward():
    f, left = cv.body_axes((1, 0, 0), UP)
    assert np.allclose(left, (0, 1, 0))
    assert np.allclose(cv.body_axes((0, 1, 0), UP)[1], (-1, 0, 0))


def test_heading_and_wrapped_yaw_rate():
    assert cv.heading((0, 1, 0)) == pytest.approx(math.pi / 2)
    assert cv.yaw_rate(-math.pi + 0.05, 1.1, math.pi - 0.05, 1.0) == pytest.approx(1.0)
    assert cv.yaw_rate(1.0, 1.0, 0.5, 1.0, prev_r=0.3) == 0.3


def test_state_at_cg():
    # facing +y, moving +y and drifting toward -x, which is the car's left
    s = cv.state_at_cg((0, 0, 0), (-2, 10, 0), (0, 1, 0), UP, 0.5, (1.0, 0.0, 0.0))
    assert (s["x"], s["y"]) == pytest.approx((0, 1))
    assert s["vx"] == pytest.approx(10)
    assert s["vy"] == pytest.approx(2 + 0.5 * 1.0)


def test_world_body_round_trip():
    wv = cv.world_velocity(0.7, 12, -1.5)
    d = (math.cos(0.7), math.sin(0.7), 0)
    f, left = cv.body_axes(d, UP)
    assert (np.dot(wv, f), np.dot(wv, left)) == pytest.approx((12, -1.5))


@pytest.mark.parametrize("delta", [0.0, 0.4, -0.4])
@pytest.mark.parametrize("flip", [1, -1])
def test_wheel_angle(delta, flip):
    psi = 2.0
    d = (math.cos(psi), math.sin(psi), 0)
    axle = flip * np.array((-math.sin(psi + delta), math.cos(psi + delta), 0))
    assert cv.wheel_angle(axle, d, UP) == pytest.approx(delta)


def test_steer_and_pedal():
    assert cv.steer_to_beamng(1, -1) == -1  # full left -> BeamNG full negative
    assert cv.steer_to_beamng(5, -1) == -1
    assert cv.pedal_to_inputs(0.5, 0) == {"throttle": 0.5, "brake": 0, "parkingbrake": 0}
    assert cv.pedal_to_inputs(-1, 0)["brake"] == 1
    guarded = cv.pedal_to_inputs(-1, 0, guard_reverse=True)
    assert guarded["brake"] == 0 and guarded["parkingbrake"] == 1
    assert cv.pedal_to_inputs(-1, 10, guard_reverse=True)["brake"] == 1


def test_chain_flips_segments_and_closes():
    a = [(10, 0), (0, 0)]  # backwards
    b = [(10, 0), (10, 10)]
    c = [(0, 0), (0, 10), (10, 10)]  # backwards
    pts, gaps = cv.chain_roads([a, b, c])
    assert gaps == [0, 0]
    assert pts.tolist() == [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    loop, gap, closed = cv.close_loop(pts, 4)
    assert closed and gap == 0 and len(loop) == 4
    assert not cv.close_loop([(0, 0), (10, 0), (20, 0), (100, 0)], 4)[2]


def test_find_rwd_config():
    reply = {"etk800": {"configurations": {
        "a_awd": {"Drivetrain": "AWD", "Transmission": "Automatic"},
        "b_rwd_m": {"Drivetrain": "RWD", "Transmission": "Manual"},
        "c_rwd_a": {"Drivetrain": "RWD", "Transmission": "Automatic"},
        "d_mod": {"Drivetrain": "RWD", "Transmission": "Automatic", "Source": "Mod"},
    }}, "other": {"configurations": {"z": {"Drivetrain": "RWD"}}}}
    assert bc.find_rwd_config(reply, "etk800") == "c_rwd_a"
    assert bc.find_rwd_config(reply, "nope") is None


def ready_bridge():
    b = FakeBridge()
    b.deterministic = True
    b.select_drive()
    b.probe_wheels()
    b.measure_cg()
    return b


def test_bridge_left_steer_gives_positive_r_and_delta():
    b = ready_bridge()
    assert b.steer_sign == -1 and b.delta_source == "measured"
    assert b.max_wheel_angle == pytest.approx(0.6)
    b.car.brake = 0
    b.read_state()
    for _ in range(40):
        b.send(0.5, 0.5)
        b.step()
        s = b.read_state()
    assert s["r"] > 0 and s["delta"] == pytest.approx(0.3) and s["vx"] > 0 and s["y"] > 0
    assert s["vy"] == pytest.approx(s["r"] * 0.2)  # CG is 0.2 m ahead of the ref node


def test_bridge_falls_back_to_estimate():
    b = FakeBridge()
    b.car.queue_lua_command = lambda *a, **k: None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b.probe_wheels()
    assert w and b.delta_source == "estimated"
    b.send(1, 0)
    assert b.read_state()["delta"] == pytest.approx(bc.DEFAULT_MAX_WHEEL_ANGLE)


def test_calibrate_end_to_end(tmp_path):
    out = str(tmp_path / "cal.csv")
    bc.calibrate(ready_bridge(), out)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == bc.CSV_FIELDS
    assert {r["manoeuvre"] for r in rows} == {"accel", "brake", "circle", "step_steer", "brake_turn", "power_turn",
                                           "steer_flick"}
    runs = [int(r["run"]) for r in rows]
    assert runs == sorted(runs) and runs[-1] == 24
    meta = json.load(open(out + ".meta.json"))
    assert meta["wheelbase"] == pytest.approx(2.8) and meta["lf"] == pytest.approx(1.2)


def test_export_track(tmp_path):
    b = FakeBridge()
    path = str(tmp_path / "t.json")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = b.export_track("ring", path)
    assert t["half_width"] == pytest.approx(4) and len(t["points"]) == 100
    assert json.load(open(path)) == t
    with pytest.warns(UserWarning, match="do not meet"):
        bc.export_track(b, ["half"], path)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("cal") / "cal.csv")
    bc.calibrate(ready_bridge(), out)
    runs = {}
    with open(out) as f:
        for row in csv.DictReader(f):
            runs.setdefault(int(row["run"]), []).append(row)
    return runs


def col(rows, name):
    return [float(r[name]) for r in rows]


def test_brake_turn_settles_before_braking(recorded):
    runs = recorded
    expected = {16: (24, 0.08, -0.25), 17: (22, -0.12, -0.50), 18: (18, 0.15, -0.35)}
    for n, (v0, steer, pedal) in expected.items():
        rows = runs[n]
        assert {r["manoeuvre"] for r in rows} == {"brake_turn"}
        cmds = list(zip(col(rows, "steer"), col(rows, "pedal")))
        turn = cmds.index((steer, 0.1))
        brake = cmds.index((steer, pedal))
        assert brake - turn == 20  # 1.0 s turning before the brakes
        assert cmds[turn - 10:turn] == [(0.0, 0.1)] * 10  # 0.5 s settle
        assert set(cmds[brake:]) == {(steer, pedal)}  # steer held, to the end
        assert col(rows, "vx")[turn - 10] == pytest.approx(v0, abs=0.3)
        assert col(rows, "vx")[-1] < 1.5  # ran to standstill


def test_power_turns_and_repeats(recorded):
    runs = recorded
    for n, steer, pedal in ((19, 0.12, 0.8), (20, -0.12, 0.5)):
        cmds = list(zip(col(runs[n], "steer"), col(runs[n], "pedal")))
        assert cmds.count((steer, 0.1)) == 20 and cmds.count((steer, pedal)) == 60
    assert runs[21][0]["manoeuvre"] == "accel" and set(col(runs[21], "pedal")) == {1.0}
    assert runs[22][0]["manoeuvre"] == "brake" and max(col(runs[22], "vx")) < 21


def test_steer_flicks_swing_the_wheel_inside_the_run(recorded):
    for n, first in ((23, 0.6), (24, -0.6)):
        rows = recorded[n]
        assert {r["manoeuvre"] for r in rows} == {"steer_flick"}
        steer, pedal = col(rows, "steer"), col(rows, "pedal")
        changes = [i for i in range(1, len(steer)) if steer[i] != steer[i - 1]]
        assert [steer[i] for i in changes] == [first, -first, 0.0] and steer[0] == 0.0
        assert changes[1] - changes[0] == changes[2] - changes[1] == 20  # 1.0 s each way
        assert col(rows, "vx")[changes[0] - 20] == pytest.approx(20 / 3.6, abs=0.3)  # 1 s straight
        assert max(col(rows, "vx")) < 6.5
        assert set(steer[changes[2]:]) == {0.0} and pedal[-1] == -1.0 and col(rows, "vx")[-1] < 1.5


def test_no_repeated_samples_at_phase_changes(recorded):
    for rows in recorded.values():
        times = col(rows, "time")
        assert all(b - a == pytest.approx(0.05) for a, b in zip(times, times[1:]))


def test_spin_ends_run_after_one_second():
    policy = bc.until_stop_or_spin((0.1, -0.5))
    assert policy({"vx": 15, "vy": 1}, 0.0) == (0.1, -0.5)
    assert policy({"vx": 5, "vy": 8}, 1.0) == (0.1, -0.5)  # spin starts
    assert policy({"vx": -6, "vy": 2}, 1.9) == (0.1, -0.5)
    assert policy({"vx": -6, "vy": 2}, 2.0) is None


class TestFakeContract(BridgeContract):
    def make_bridge(self):
        return FakeBridge()


def run_probe(car, open_error=None):
    def opener():
        if open_error:
            raise open_error
        return FakeBridge(car)

    return {n: r[0] for n, r in bc.probe(opener).items()}


def test_probe_all_pass(capsys):
    assert run_probe(FakeCar()) == {n: "PASS" for n in bc.CHECKS}
    assert capsys.readouterr().out.count("PASS  ") >= 7


def test_probe_reports_failures():
    car = FakeCar()
    car.queue_lua_command = lambda *a, **k: None  # no wheel angle
    original = car.advance
    car.advance = lambda dt: original(dt * 2)  # stepping runs at the wrong rate
    got = run_probe(car)
    assert got[3] == "FAIL" and got[2] == "FAIL" and got[1] == "PASS"


def test_probe_detects_wrong_turn_direction():
    car = FakeCar()
    real_advance = car.advance

    def mirrored(dt):
        car.steering = -car.steering
        real_advance(dt)
        car.steering = -car.steering

    car.advance = mirrored
    assert run_probe(car)[4] == "FAIL"


def test_probe_no_connection():
    got = run_probe(FakeCar(), OSError("refused"))
    assert got[1] == "FAIL" and set(got[n] for n in range(2, 8)) == {"UNKNOWN"}


def test_core_imports_without_beamngpy():
    code = "import sys; sys.modules['beamngpy'] = None; import bridge_core, fake_car"
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=Path(__file__).parent)


def test_cli_loads_a_backend(monkeypatch, tmp_path):
    import types

    module = types.ModuleType("fake_backend")
    module.add_arguments = lambda ap: ap.add_argument("--home")
    module.open_bridge = lambda args: FakeBridge()
    monkeypatch.setitem(sys.modules, "fake_backend", module)
    out = tmp_path / "t.json"
    bc.main(["--backend", "fake_backend", "export", "--roads", "ring", "--out", str(out)])
    assert json.loads(out.read_text())["name"] == "ring"


def test_probe_exit_code():
    ok = {n: ("PASS", "") for n in bc.CHECKS}
    assert bc.probe_exit_code(ok) == 0
    assert bc.probe_exit_code({**ok, 6: ("UNKNOWN", "")}) == 0
    assert bc.probe_exit_code({**ok, 4: ("UNKNOWN", "")}) == 1
    assert bc.probe_exit_code({**ok, 6: ("FAIL", "")}) == 1
