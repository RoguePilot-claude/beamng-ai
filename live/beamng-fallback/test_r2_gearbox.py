import time
import warnings

import pytest

pytest.importorskip("lupa")

import mcp_backend  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402


class Gears(FakeGame):
    def __init__(self, reports):
        self.mode, self.reports, self.asked = "arcade", reports, []
        super().__init__()

    def gearbox(self, mode):
        self.asked.append(mode)
        self.mode = mode

    def electric(self, key):
        if key == "gearboxMode":
            return self.mode if self.reports else None
        return super().electric(key)


@pytest.mark.parametrize("reports", [True, False])
def test_close_puts_the_gearbox_mode_back(reports):
    game = Gears(reports)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = mcp_backend.connect(port=game.port)
        for _ in range(40):
            b.send(0.0, 1.0)
            b.step(0.05)
        assert game.mode == "realistic"
        b.close()
        end = time.monotonic() + 2
        while reports and game.mode != "arcade" and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.1)
        assert game.mode == ("arcade" if reports else "realistic")
        assert ("arcade" in game.asked) == reports
        assert game.v < 0.5 and game.inp["parkingbrake"] == 1 and game.inp["brake"] == 0
    finally:
        game.close()
