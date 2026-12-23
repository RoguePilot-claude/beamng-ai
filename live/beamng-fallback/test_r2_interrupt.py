"""A Ctrl+C that lands in a finalizer, where Python throws exceptions away, must still stop."""
import http.client
import signal
import threading
import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
import mcp_client  # noqa: E402
import mcp_probe  # noqa: E402
import bridge_core  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

lost = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")


def in_finalizer(sig=signal.SIGINT):
    class Dying:
        def __del__(self):
            signal.raise_signal(sig)

    Dying()


def handlers():
    return [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]


@pytest.fixture
def game():
    g = FakeGame()
    yield g
    g.close()


def quiet_connect(game, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mcp_backend.connect(game.port, **kw)


def test_responses_are_closed(game, monkeypatch):
    seen, get = [], http.client.HTTPConnection.getresponse
    monkeypatch.setattr(http.client.HTTPConnection, "getresponse",
                        lambda self: seen.append(get(self)) or seen[-1])
    client = mcp_client.McpClient(game.port)
    client.initialize()
    client.run_lua("return 1")
    assert len(seen) == 2 and all(r.closed for r in seen) and client.kept_alive
    client.close()


@lost
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_own_client_stops(game, name):
    before = handlers()
    b = quiet_connect(game)
    for _ in range(20):
        b.send(0.0, 1.0)
        b.step(0.05)
    assert game.v > 2
    in_finalizer(getattr(signal, name))
    with pytest.raises(KeyboardInterrupt):
        b.send(0.0, 1.0)
    assert not b._pending
    b.close()
    assert game.v < 0.5 and game.inp["throttle"] == 0
    assert handlers() == before


@lost
def test_step_checks_too_and_a_second_press_raises_at_once(game):
    b = quiet_connect(game)
    in_finalizer()
    with pytest.raises(KeyboardInterrupt):
        b.step(0.05)
    with pytest.raises(KeyboardInterrupt):  # second press: at once, from the handler
        signal.raise_signal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):  # and still pending, had that one been lost
        b.step(0.05)
    b.close()


@lost
def test_signal_while_a_real_time_step_waits(game, monkeypatch):
    b = quiet_connect(game)
    b.stepping = False
    b._ge("be:setPhysicsRunning(true)\n")
    sleep = time.sleep

    def interrupted_sleep(s):
        if threading.current_thread() is threading.main_thread():  # not the fake game's frames
            monkeypatch.setattr(mcp_backend.time, "sleep", sleep)
            in_finalizer()
        sleep(s)

    monkeypatch.setattr(mcp_backend.time, "sleep", interrupted_sleep)
    with pytest.raises(KeyboardInterrupt):
        b.step(0.05)
    b.close()


@lost
def test_unanswered_signal_is_raised_by_close(game):
    b = quiet_connect(game)
    in_finalizer()
    with pytest.raises(KeyboardInterrupt):
        b.close()
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_leaves_other_handlers_alone(game):
    mine = lambda *a: None
    old = signal.signal(signal.SIGINT, mine)
    try:
        b = quiet_connect(game)
        assert signal.getsignal(signal.SIGINT) is mine
        b.close()
        assert signal.getsignal(signal.SIGINT) is mine
    finally:
        signal.signal(signal.SIGINT, old)


def test_not_installed_off_the_main_thread_or_for_drive_py(game):
    before = handlers()
    made = []
    thread = threading.Thread(target=lambda: made.append(quiet_connect(game)))
    thread.start()
    thread.join()
    assert handlers() == before
    made[0].close()

    class Args:
        port, speed_cap = game.port, 50.0

    b = mcp_backend.open_bridge(Args)
    b.spawn_car()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bridge_core.prepare(b)
    assert handlers() == before
    b.close()


def interrupt_once_driving(monkeypatch):
    real, hit = mcp_backend.McpBridge._advance, []

    def advance(self, dt):
        if not hit and self._pending.get("throttle", 0) > 0:
            hit.append(True)
            in_finalizer()
        real(self, dt)

    monkeypatch.setattr(mcp_backend.McpBridge, "_advance", advance)
    return hit


@lost
def test_calibrate_stops(game, monkeypatch, tmp_path):
    hit = interrupt_once_driving(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    with warnings.catch_warnings(), pytest.raises(SystemExit, match="Stopped by you"):
        warnings.simplefilter("ignore")
        bridge_core.cli(["calibrate", "--port", str(game.port), "--out", str(tmp_path / "a.csv")],
                        mcp_backend)
    assert hit and game.v < 0.5 and game.inp["throttle"] == 0


@lost
def test_probe_drive_stops(game, monkeypatch, capsys):
    hit = interrupt_once_driving(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert mcp_probe.main(["--port", str(game.port), "--drive"]) == 130
    assert hit and "Stopped by you" in capsys.readouterr().out
    assert game.v < 0.5 and game.inp["throttle"] == 0


def fail_during_prepare(monkeypatch, how):
    """Make select_drive (in prepare, after the game is paused) fail or take a Ctrl+C."""
    real = mcp_backend.McpBridge.select_drive

    def select_drive(self):
        if how == "error":
            raise RuntimeError("boom")
        in_finalizer()
        real(self)

    monkeypatch.setattr(mcp_backend.McpBridge, "select_drive", select_drive)


def assert_left_safe(game, before):
    assert game.running and game.inp["throttle"] == 0 and game.v < 0.5
    assert max(game.inp["brake"], game.inp["parkingbrake"]) == 1
    assert handlers() == before


@lost
@pytest.mark.parametrize("how, error", [("error", RuntimeError), ("ctrl+c", KeyboardInterrupt)])
def test_connect_closes_after_a_failed_setup(game, monkeypatch, how, error):
    before = handlers()
    fail_during_prepare(monkeypatch, how)
    with pytest.raises(error):
        quiet_connect(game)
    time.sleep(0.1)  # a graphics frame reads the brake
    assert_left_safe(game, before)


@lost
@pytest.mark.parametrize("how, error", [("error", RuntimeError), ("ctrl+c", SystemExit)])
def test_calibrate_closes_after_a_failed_setup(game, monkeypatch, tmp_path, how, error):
    before = handlers()
    fail_during_prepare(monkeypatch, how)
    monkeypatch.setattr("builtins.input", lambda *a: "")
    with warnings.catch_warnings(), pytest.raises(error):
        warnings.simplefilter("ignore")
        bridge_core.cli(["calibrate", "--port", str(game.port), "--out", str(tmp_path / "a.csv")],
                        mcp_backend)
    time.sleep(0.1)
    assert_left_safe(game, before)


@lost
@pytest.mark.parametrize("how", ["error", "ctrl+c"])
def test_probe_drive_closes_after_a_failure(game, monkeypatch, how):
    before = handlers()
    fail_during_prepare(monkeypatch, how)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mcp_probe.main(["--port", str(game.port), "--drive"])
    time.sleep(0.1)
    assert game.running and game.inp["throttle"] == 0 and game.v < 0.5
    assert handlers() == before
