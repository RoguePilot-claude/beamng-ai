import pytest

import bridge_core
import drive


def test_live_run_needs_a_steering_limit(tmp_path):
    with pytest.raises(SystemExit, match="Not starting"):
        drive.trained_steer_max(str(tmp_path / "final.zip"), None, live=True)
    assert drive.trained_steer_max(None, 0.55, live=True) == 0.55


def test_not_stopped_says_what_to_do(capsys):
    drive.print_summary(dict(lap_times_s=[], reason="x", distance_m=0, steps=0, max_offset_m=0,
                             max_speed_kmh=0, overruns=0, stopped=False), "l")
    assert "press J" in capsys.readouterr().out


def test_ctrl_c_is_one_line(monkeypatch):
    def interrupt(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(bridge_core, "main", interrupt)
    with pytest.raises(SystemExit, match="Stopped by you"):
        bridge_core.cli([])
