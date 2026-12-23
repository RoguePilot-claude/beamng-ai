"""The fake game on a slope, with the highest speed and brake it saw. For tests."""
from fake_mcp_server import FakeGame


class Hill(FakeGame):
    def __init__(self, slope=2.0, **kw):
        self.slope, self.vmax, self.brakes = slope, 0.0, []
        super().__init__(**kw)

    def _ticks(self, n):
        for _ in range(n):
            super()._ticks(1)
            self.v += self.slope * self.tick  # downhill, m/s^2
            self.vmax = max(self.vmax, self.v)
            if self.inp["brake"] > 0 and self.v > 1:
                self.brakes.append((self.v, self.inp["brake"]))
