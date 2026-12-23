import pytest

pytest.importorskip("lupa")

from test_mcp_backend import cleanup, ready  # noqa: E402,F401

NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("name, value", [
    ("steering", 1.5), ("steering", -2), ("steering", NAN), ("throttle", -0.1), ("throttle", 2),
    ("throttle", INF), ("brake", -1), ("brake", NAN), ("parkingbrake", 1.01), ("parkingbrake", -INF)])
def test_apply_refuses_before_anything_is_sent(name, value):
    game, b = ready()
    calls, pending = b.mcp.calls, dict(b._pending)
    with pytest.raises(ValueError):
        b.apply(**{"brake": 0.5, name: value})
    assert b.mcp.calls == calls and b._pending == pending


def test_apply_takes_the_ends_of_the_ranges():
    game, b = ready()
    b.apply(steering=-1, throttle=0, brake=1, parkingbrake=1)
    b.apply(steering=1)
