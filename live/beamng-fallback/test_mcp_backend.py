import math
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402  (puts ../beamng-bridge on the path)
from bridge_contract import BridgeContract  # noqa: E402
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

games = []


@pytest.fixture(autouse=True)
def cleanup():
    yield
    while games:
        games.pop().close()


def make(**kw):
    game = FakeGame(**kw)
    games.append(game)
    return game, mcp_backend.McpBridge(*mcp_backend.find_server(game.port))


class TestContract(BridgeContract):
    def make_bridge(self):
        return make()[1]


def ready(**kw):
    game, b = make(**kw)
    b.spawn_car()
    bridge_core.prepare(b)
    return game, b


def drive(b, steer, pedal, seconds):
    for _ in range(round(seconds / 0.05)):
        b.send(steer, pedal)
        b.step(0.05)
    return b.read_state()


@pytest.mark.parametrize("queue_when_paused", [True, False])
@pytest.mark.parametrize("sync_step", [True, False])
@pytest.mark.parametrize("gfx_when_paused", [True, False])
def test_every_unknown_combination_drives(queue_when_paused, sync_step, gfx_when_paused):
    game, b = ready(queue_when_paused=queue_when_paused, sync_step=sync_step,
                    gfx_when_paused=gfx_when_paused)
    t = b.read_state()["time"]
    s = drive(b, 0.2, 0.5, 1.0)
    assert b.deterministic and b.delta_source == "measured"
    assert s["vx"] > 0.5 and s["r"] > 0.02
    # flush steps (only when paused queues do not run) add one tick each
    assert 0.99 < s["time"] - t < (1.01 if queue_when_paused else 1.25)


@pytest.mark.parametrize("gfx_when_paused", [True, False])
def test_inputs_act_during_their_own_step(gfx_when_paused):
    game, b = ready(gfx_when_paused=gfx_when_paused)
    assert b.gfx_when_paused is gfx_when_paused
    b.send(0.0, 1.0)
    before = game.v
    b.step(0.05)
    assert game.v - before == pytest.approx(0.2, abs=0.01)  # 4 m/s^2 for the whole step
    assert b.input_delay_ticks == 0


def test_second_client_on_the_same_car():
    game, first = ready()
    drive(first, 0.0, 1.0, 1.0)
    first.close()
    second = mcp_backend.McpBridge(*mcp_backend.find_server(game.port))
    second.spawn_car()
    bridge_core.prepare(second)
    assert second.deterministic
    before = game.v
    drive(second, 0.0, 1.0, 1.0)
    assert game.v > before + 3


def test_no_hook_means_no_driving():
    game, b = make(hooks_fire=False)
    b.mcp.timeout = 1.0
    b.spawn_car()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(mcp_backend.McpError, match="watchdog"):
            bridge_core.prepare(b)
    with pytest.raises(mcp_backend.McpError, match="refusing throttle"):
        b.send(0.0, 1.0)
        b.step(0.05)
    time.sleep(0.1)
    assert game.v == 0 and game.inp["throttle"] == 0


def test_vehicle_reload_is_reported_once():
    game, b = ready()
    drive(b, 0.0, 1.0, 1.0)
    with game.lock:
        game.ve.execute("aiBridgeV = nil")
    with pytest.raises(mcp_backend.McpError, match="reloaded"):
        drive(b, 0.0, 1.0, 0.2)
    t = b.read_state()["time"]
    assert drive(b, 0.0, -1.0, 0.2)["time"] > t  # reported once; braking still works
    with pytest.raises(mcp_backend.McpError, match="refusing throttle"):
        drive(b, 0.0, 1.0, 0.2)


@pytest.mark.parametrize("lag", [0, 20])
def test_delay_measurement_finds_a_known_lag(lag):
    game, b = ready(input_lag=lag)
    out = b.measure_delays(trials=4)
    for kind in ("steer", "brake", "throttle", "steering_input"):
        assert out[kind]["n"] == 4, (kind, out)
        assert out[kind]["median"] == pytest.approx(lag * game.tick, abs=0.025), (kind, out)
    meta = b.metadata()
    assert meta["input_delay_method"] == "wheel_response" and "steer" in meta["input_delay_s"]


def test_paused_between_steps():
    game, b = ready()
    b.send(0.0, 1.0)
    b.step(0.5)
    t, x = b.read_state()["time"], game.x
    time.sleep(0.2)
    assert game.x == x and b.read_state()["time"] == t


def test_dead_client_car_brakes_and_releases_when_unpaused():
    game, b = ready()
    drive(b, 0.2, 1.0, 2.0)
    assert game.v > 3
    with game.lock:
        game.running = True  # client vanishes; the user unpauses
    end = time.monotonic() + 15
    while time.monotonic() < end and not (game.v == 0 and game.inp["parkingbrake"] == 1):
        time.sleep(0.1)
    assert game.v == 0
    assert game.inp == dict(steering=0, throttle=0, brake=0, parkingbrake=1)


def test_close_brakes_and_unpauses():
    game, b = ready()
    drive(b, 0.0, 1.0, 2.0)
    b.close()
    end = time.monotonic() + 15
    while time.monotonic() < end and game.v > 0:
        time.sleep(0.1)
    assert game.running and game.v == 0


def test_close_unpauses_even_if_the_car_is_gone():
    game, b = ready()
    drive(b, 0.0, 0.5, 0.5)
    game.gone = True
    with pytest.raises(mcp_backend.McpError, match="gone"):
        b.step(0.05)
    assert not game.running
    with pytest.warns(UserWarning, match="tell the car to stop"):
        b.close()
    assert game.running


def test_server_without_keep_alive():
    game, b = ready(keep_alive=False)
    assert b.mcp.kept_alive is False
    assert drive(b, 0.0, 1.0, 0.5)["vx"] > 0.5


def test_centre_of_gravity_away_from_the_origin_too():
    game, b = ready()
    assert b.offset == pytest.approx((0.2, 0.0, 0.3), abs=1e-6)
    game.x, game.y = 300.0, -200.0
    b._sample = b._sample_before = None  # moved on purpose
    b.measure_cg()
    assert b.offset == pytest.approx((0.2, 0.0, 0.3), abs=1e-6)


def test_reset_returns_to_start_heading():
    game, b = ready()
    start = b.read_state()
    drive(b, 0.5, 0.6, 2.0)
    b.reset()
    s = b.read_state()
    assert math.dist((s["x"], s["y"]), (start["x"], start["y"])) < 0.5
    assert s["psi"] == pytest.approx(start["psi"], abs=1e-3)


def test_export_and_lua_errors(tmp_path):
    game, b = ready()
    t = b.export_track("ring", str(tmp_path / "t.json"))
    assert t["half_width"] == pytest.approx(4.0)
    with pytest.raises(mcp_backend.McpError, match="error"):
        b.mcp.run_lua("error('boom')")
    with pytest.raises(ValueError):
        b.apply(steering=float("nan"))
        b.step(0.05)


def test_probe_script(capsys):
    import mcp_probe
    game, b = make()
    games.pop()
    try:
        assert mcp_probe.main(["--port", str(game.port)]) == 0
        read_only = (game.x, game.v, game.running, game.veh_queue)
        assert read_only == (0.0, 0.0, True, [])
        mcp_probe.main(["--port", str(game.port), "--drive"])
    finally:
        game.close()
    out = capsys.readouterr().out
    assert "FAIL" not in out and "ANSWERS" in out
