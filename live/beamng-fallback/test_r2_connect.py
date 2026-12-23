import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


@pytest.mark.parametrize("kw, cap", [({}, 50 / 3.6), ({"max_speed": 80}, 80 / 3.6),
                                     ({"max_speed": None}, None)])
def test_connect_default_cap(kw, cap):
    game = FakeGame()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = mcp_backend.connect(port=game.port, **kw)
        assert b.max_speed == (cap and pytest.approx(cap))
        b.close()
    finally:
        game.close()


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_connect_refuses_a_bad_cap(bad):
    with pytest.raises(ValueError):
        mcp_backend.connect(port=1, max_speed=bad)
