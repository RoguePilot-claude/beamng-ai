"""mcp_probe.py without --drive: what it reports, and that it only reads."""
import re

import pytest

pytest.importorskip("lupa")

import mcp_probe  # noqa: E402
from fake_mcp_server import FakeGame  # noqa: E402

NAMES = r"""
local names, seen = {}, {}
local function walk(t, path, depth)
  if seen[t] or depth > 3 then return end
  seen[t] = true
  for k, v in pairs(t) do
    local name = path .. "." .. tostring(k)
    names[#names + 1] = name .. "=" .. (type(v) == "string" and #v or tostring(v))
    if type(v) == "table" then walk(v, name, depth + 1) end
  end
end
walk(_G, "", 0)
table.sort(names)
return table.concat(names, "\n")
"""


class Watched(FakeGame):
    """Notes every call that would change something, and has the values the real game may have."""

    VALUES = {"gearboxMode": "arcade", "gearIndex": 0, "esc": 0, "tcs": 0, "hasABS": True}

    def __init__(self, **kw):
        self.changes = []
        super().__init__(**kw)
        self.ve.execute("function onVehicleReset() end")

    def electric(self, key):
        return self.VALUES.get(key, super().electric(key))

    def noted(name):
        def method(self, *a):
            self.changes.append(name)
            return getattr(FakeGame, name)(self, *a)
        return method

    input, gearbox, shift, enable_hook = map(noted, ("input", "gearbox", "shift", "enable_hook"))
    set_running, step, teleport = map(noted, ("set_running", "step", "teleport"))


def run(game):
    return mcp_probe.main(["--port", str(game.port)])


@pytest.fixture
def game():
    g = Watched()
    g.psi = 1.0
    yield g
    g.close()


def names(game):
    with game.lock:
        return game.ge.execute(NAMES), game.ve.execute(NAMES)


def test_it_finds_everything_and_changes_nothing(game, capsys):
    before = names(game), (game.x, game.y, game.psi, game.v, game.running, game.gear, dict(game.inp))
    assert run(game) == 0
    out = capsys.readouterr().out
    assert names(game) == before[0]  # no new or changed global, function or library entry
    assert (game.x, game.y, game.psi, game.v, game.running, game.gear, dict(game.inp)) == before[1]
    assert game.changes == [] and game.staged == {} and not game.hooked
    tail = out[out.index("What the bridge needs"):]
    assert "FOUND: 27 of 27\n  MISSING: none\n  DIFFERENT: none\n" in tail
    assert tail.rstrip().endswith("DIFFERENT: none")
    assert "obj:getPhysicsDt() = 0.005, veh:getJBeamFilename() = fake" in tail
    assert "gearboxMode=arcade, gear=N, gearIndex=0, abs=1, esc=0, tcs=0, hasABS=true" in tail
    # whichever way the car faces, the parts are the car's own
    assert re.search(r"wheel FL: node1 11, node2 12, node2 - node1 = forward [+-]0.000, left \+0.200, up", tail)
    assert out.count("\n") <= 40 and max(map(len, out.splitlines())) < 320


def test_every_name_asked_for_is_looked_up():
    asked = ("obj.getPhysicsDt obj.getVelocityXYZ obj.getPosition enablePhysicsStepHook onVehicleReset onPhysicsStep "
             "onGraphicsStep input.updateGFX controller.mainController.setGearboxMode "
             "controller.mainController.shiftToGearIndex be.physicsStep be.setPhysicsRunning").split()
    assert set(asked) == set(f"{mcp_probe.CAR_FUNCTIONS} {mcp_probe.GAME_FUNCTIONS}".split())
    code = mcp_probe.GAME_LOOK + mcp_probe.CAR_LOOK
    code = re.sub(r'types\(".*?"\)', "", code, flags=re.S)  # names looked up, not called
    for forbidden in ("rawset", "input.", "enablePhysicsStepHook", "setPhysicsRunning", "physicsStep", "setGearboxMode",
                      "shiftToGearIndex", "safeTeleport", "queueLuaCommand", "_G.", "_G["):
        assert forbidden not in code.replace("local v = _G", ""), forbidden


def test_missing_and_different_are_named(game, capsys):
    game.ve.execute("""
        function onGraphicsStep() end -- the stub's own calls the next one
        onVehicleReset, input.updateGFX = nil, nil
        obj.getPosition = nil
        controller.mainController = nil
        obj.getPhysicsDt = function() return 0.5 end
        wheels.wheels[2].name = "FR2"
        wheels.wheels[3].node2 = nil
        local node = obj.getNodePosition
        obj.getNodePosition = function(o, i) return i == 42 and node(o, 41) + obj:getDirectionVector() or node(o, i) end
    """)
    assert run(game) == 0
    out = capsys.readouterr().out
    missing = next(x for x in out.splitlines() if x.startswith("  MISSING"))
    different = next(x for x in out.splitlines() if x.startswith("  DIFFERENT"))
    for name in ("onVehicleReset", "input.updateGFX", "obj.getPosition", "controller.mainController.setGearboxMode",
                 "controller.mainController.shiftToGearIndex", "wheel RL (its axle could not be read)", "wheel FR"):
        assert name in missing
    assert "obj:getPhysicsDt() (number 0.5)" in different
    assert "wheel RR (its axle does not point sideways)" in different


def test_mirrored_wheels_are_different(game, capsys):
    game.ve.execute("wheels.wheels[1].name, wheels.wheels[2].name = 'FR', 'FL'")
    run(game)
    assert "wheel FL at the front left (left / right" in capsys.readouterr().out


def test_a_paused_car_that_does_not_answer(capsys, monkeypatch):
    game = Watched(queue_when_paused=False)
    game.running = False
    look = mcp_probe.look_up
    monkeypatch.setattr(mcp_probe, "look_up", lambda mcp: look(mcp, wait=0.5))
    try:
        assert run(game) == 0
        out = capsys.readouterr().out
        assert "SUMMARY: NOT CHECKED, the car did not answer" in out and "press J" in out
        assert not game.running and game.changes == []  # it is not unpaused for them
        game.running = True  # the late answer to the first run must not pass for a new one
        assert run(game) == 0
        assert "FOUND: 27 of 27" in capsys.readouterr().out
    finally:
        game.close()


def test_without_a_car(game, capsys):
    game.gone = True
    assert run(game) == 0
    out = capsys.readouterr().out
    assert "be.physicsStep function, be.setPhysicsRunning function" in out
    assert "SUMMARY: NOT CHECKED, no car" in out
