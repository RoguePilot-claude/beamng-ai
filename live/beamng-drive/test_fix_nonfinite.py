import pytest

import drive


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, 5.0])
def test_train_steer_max_flag_refused(bad):
    with pytest.raises(SystemExit):
        drive.trained_steer_max(None, bad)


@pytest.mark.parametrize("bad", [float("nan"), 0.01, 3.0])
def test_bad_steering_scale_refused(bad):
    class B:
        delta_source, max_wheel_angle = "measured", 0.55

    with pytest.raises(SystemExit):
        drive.steering_scale(B(), bad)


def test_bad_command_stops_the_car(tmp_path, monkeypatch):
    bridge = drive.FakeBridge(vx=10.0)
    drive.bridge_core.prepare(bridge)
    bridge.car.vx[0] = 10.0
    track = drive.Track.random(drive.np.random.default_rng(1))
    bridge.car.x[0], bridge.car.y[0] = track.points[0]
    bridge.car.psi[0] = track.heading[0]
    monkeypatch.setattr(drive, "cap_pedal", lambda *a: float("nan"))
    out = drive.drive(bridge, drive.ObsBuilder(track), lambda o: [0.0, 1.0], tmp_path / "l.csv")
    assert out["reason"].startswith("error") and out["stopped"]
