"""Backend for Steam BeamNG.drive 0.41 through the game's own MCP server.

NEVER RUN AGAINST THE GAME. Tested only against fake_mcp_server.py. Needs
../beamng-bridge (bridge_core.py, conventions.py) and numpy; HTTP is standard library.

    python mcp_backend.py probe|calibrate|roads|export ...
    b = mcp_backend.connect()      # map loaded and car spawned by you
    s = b.read_state(); b.send(steer, pedal); b.step(0.05)

Only the MCP tool `run_lua` is used. No file tools, loopback only. Everything the
Lua below creates lives in memory and is gone when the game or vehicle reloads.
Lua tags: [src] confirmed by Win Primary in the 0.41 source; [BeamMP] used by the
published BeamMP mod; [UNCONFIRMED] checked only by running the game.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import secrets
import signal
import sys
import threading
import time
import warnings
import weakref

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "beamng-bridge"))

import bridge_core  # noqa: E402
import conventions as cv  # noqa: E402
from mcp_client import HOST, PORT, McpClient, McpError, find_server  # noqa: E402,F401

# Simulated s beyond the expected gap before the car brakes itself.
STEP_MARGIN = 0.1  # paused stepping: sim time is predictable, so very little is needed
# Longest paused step of a moving car under a speed cap: inputs only change between steps.
SLICE = 0.05
# Paused stepping moves whole rendered frames. If they are longer than this many s (less than
# about 110 fps), slow motion makes each one a smaller step.
LONG_FRAME, SLOW = 0.009, 0.5
STOP_WAIT = 10.0  # s close() waits to see the car at rest
# After our own teleport the car must be this close to its start, and point the same way.
START_DISTANCE, START_ANGLE = 3.0, 30.0  # m, degrees
NOT_CONFIRMED = ("Could not confirm the car stopped: press J in the game, and press J again "
                 "if it is still paused.")
WATCHDOG = 0.5  # real time, default of --watchdog

# ---- vehicle VM --------------------------------------------------------------
# Prefixed to every vehicle command, so it survives a vehicle reload. Idempotent.
VE_INSTALL = r"""
local A = rawget(_G, "aiBridgeV")
if A and A.version ~= VERSION then -- older code still loaded: disarm it, then replace it
  A.armed = false -- its hooks stay chained underneath, doing nothing
  A = nil
end
if not A then
  A = {version = VERSION, t = 0, n = 0, dt = 0, seq = 0, gseq = 0, effective = 0, quiet = 0, hold = 1,
    since = 0, armed = false, braking = false, trips = 0, resets = 0, session = 0, trace = nil}
  local function input_(name, v) input.event(name, v, 2) end -- [src] filter 2 = direct
  -- In arcade mode a brake held at rest, or rolling backwards, is reverse throttle.
  local function reverses()
    local ok, yes = pcall(function()
      if electrics.values.gearboxMode == "realistic" then return false end
      local x, y, z = obj:getVelocityXYZ()
      local d = obj:getDirectionVector()
      return x * x + y * y + z * z < 0.25 or x * d.x + y * d.y + z * d.z < -0.5
    end)
    return ok and yes
  end
  -- The only way to the brakes: there the parking brake takes the foot brake's place. The tick
  -- looks again while the foot brake is held, since the car may come to rest under it.
  local function brakes(brake, park)
    A.foot, A.park = brake, park
    A.pb = brake > 0 and reverses()
    if A.pb then brake, park = 0, 1 end
    input_("brake", brake) input_("parkingbrake", park)
  end
  function A.guard()
    if (A.foot or 0) > 0 and not A.pb and reverses() then brakes(A.foot, A.park) end
  end
  -- After an emergency nothing asked for earlier may come back: only a new command drives.
  local function forget(brake, park)
    A.want = {steering = 0, throttle = 0, brake = brake, parkingbrake = park}
    A.set_t, A.set_b = 0, brake
  end
  local function brakeStep()
    local ok, still = pcall(function()
      local x, y, z = obj:getVelocityXYZ() -- [BeamMP]
      return x * x + y * y + z * z <= 0.25 -- false for NaN
    end)
    local brake, park = 1, 0 -- moving, or unreadable: the brake never depends on a reading
    if ok and still then -- parking brake, not brake: a held brake selects reverse in arcade mode
      brake, park = 0, 1
      A.armed, A.braking = false, false
    end
    input_("steering", 0) input_("throttle", 0) brakes(brake, park)
    forget(brake, park)
  end
  function A.reset() -- the car was reset or moved: stop
    A.resets = A.resets + 1
    forget(1, 0)
    if A.armed then A.braking = true end
  end
  -- Needs no callback: nothing drives 0.25 m beyond its speed, or changes it by 5 m/s, in one tick.
  function A.jumped() -- [UNCONFIRMED] obj:getPosition, and what the game's reset does to it
    local p = obj:getPosition()
    local x, y, z = obj:getVelocityXYZ()
    local l = A.last
    A.last = {px = p.x, py = p.y, pz = p.z, x = x, y = y, z = z}
    if not l then return false end
    local moved = math.sqrt((p.x - l.px)^2 + (p.y - l.py)^2 + (p.z - l.pz)^2)
    local speed = math.sqrt(l.x^2 + l.y^2 + l.z^2)
    local dv = math.sqrt((x - l.x)^2 + (y - l.y)^2 + (z - l.z)^2)
    return moved > speed * obj:getPhysicsDt() + 0.25 or dv > 5
  end
  -- Speed cap and distance limit, enforced here so they hold however late the program is.
  -- What the limiter has set, and whether that differs from what the program asked for.
  function A.set(throttle, brake)
    A.set_t, A.set_b = throttle, brake
    if throttle ~= (A.want.throttle or 0) or brake ~= (A.want.brake or 0) then A.cut = true end
  end
  function A.limit()
    if not A.armed or A.braking then return end
    if A.range and A.range > 0 and A.origin then
      local d = obj:getPosition() - A.origin
      if d.x * d.x + d.y * d.y >= A.range * A.range then A.far = true end -- until a teleport
    end
    if A.far then brakeStep() A.armed, A.cut = true, true return end
    if not A.cap or A.cap <= 0 then return end
    local ok, v = pcall(function()
      local x, y, z = obj:getVelocityXYZ()
      return math.sqrt(x * x + y * y + z * z)
    end)
    if not ok or v ~= v then brakeStep() A.cut = true return end
    local over = v - A.cap
    local dt = math.min(0.05, math.max(0, A.t - (A.limited or A.t)))
    A.limited = A.t
    -- Proportional above the cap, plus a slowly built part that carries a downhill.
    if over < -0.3 then A.i = 0 else A.i = math.min(1, math.max(0, (A.i or 0) + (over - 0.08) * dt)) end
    local hold = over > 0 and math.min(1, 1.5 * math.max(0, over - 0.08) + A.i) or 0 -- never below the cap
    -- full power until 0.5 m/s under the cap
    local power = hold > 0 and 0 or math.max(0, 2 * -over)
    local throttle, brake = math.min(A.want.throttle or 0, power), math.max(A.want.brake or 0, hold)
    input_("throttle", throttle)
    brakes(brake, A.want.parkingbrake or 0)
    A.set(throttle, brake)
  end
  function A.tick(dt)
    A.t, A.n, A.dt = A.t + dt, A.n + 1, obj:getPhysicsDt() -- [src]
    if A.armed then -- the watchdog comes first: nothing below may be able to disable it
      A.quiet, A.since = A.quiet + dt, A.since + dt
      if A.quiet > A.hold and not A.braking then A.braking, A.trips = true, A.trips + 1 forget(1, 0) end
      if A.braking and A.n % 20 == 0 then brakeStep() end
    end
    local ok, jumped = pcall(A.jumped) -- uses game functions not yet confirmed
    if ok and jumped then A.reset() end
    if A.n % 4 == 0 then pcall(A.limit) pcall(A.guard) end
    if A.trace and A.n % A.every == 0 and #A.trace < 2000 then A.sample() end
    if A.live then A.sum, A.ticks = (A.sum or 0) + A.live, (A.ticks or 0) + 1 end
  end
  -- input.event is consumed on the graphics step [src, inferred], so note the first one after a command
  function A.graphics()
    if A.set_t then A.live = A.set_t - A.set_b end -- the pedal the car reads from now on
    if A.gseq < A.seq then A.gseq, A.effective = A.seq, A.n end
  end
  function A.look() -- one delay-measurement sample
    local s = {n = A.n, steering_input = electrics.values.steering_input}
    local d, u = obj:getDirectionVector(), obj:getDirectionVectorUp() -- [BeamMP]
    local x, y, z = obj:getVelocityXYZ()
    s.dir, s.up, s.speed = {d.x, d.y, d.z}, {u.x, u.y, u.z}, x * d.x + y * d.y + z * d.z
    for _, w in pairs(wheels.wheels) do
      if w.name == "FL" or w.name == "FR" then
        local a = obj:getNodePosition(w.node2) - obj:getNodePosition(w.node1)
        s[w.name] = {a.x, a.y, a.z}
      end
    end
    return s
  end
  function A.sample()
    local ok, s = pcall(A.look)
    if ok then A.trace[#A.trace + 1] = s else A.trace, A.trace_error = nil, tostring(s) end
  end
  function A.traceOn(every)
    A.every, A.trace, A.trace_error = every, {}, nil
    A.sample()
  end
  function A.cmd(session, seq, hold, inputs, gear, mode, force, moved, cap, range_)
    local fresh = session ~= A.session -- a new client
    if fresh then A.session, A.seq, A.gseq, A.last = session, 0, 0, nil end
    if seq <= A.seq then return end -- a resent request must not apply twice
    A.seq, A.quiet, A.hold, A.since = seq, 0, hold, 0
    if moved then A.last = nil end -- this program teleported the car: not a reset
    if moved or fresh or not A.origin then A.origin, A.far, A.i = obj:getPosition(), false, 0 end
    A.cap, A.range = cap, range_
    A.want = A.want or {}
    if fresh then A.want = {} end
    for name, v in pairs(inputs) do A.want[name] = v end
    A.armed = true
    if next(inputs) then A.braking = false end -- only a new explicit command drives again
    if next(inputs) then A.cut, A.sum, A.ticks = false, 0, 0 end -- a new command
    A.set_t, A.set_b = A.want.throttle or 0, A.want.brake or 0
    local c = controller.mainController -- [BeamMP]
    if mode and c and c.setGearboxMode then c.setGearboxMode(mode) end -- [BeamMP]
    for name, v in pairs(inputs) do
      if name == "steering" or name == "throttle" then input_(name, v) end
    end
    if inputs.brake or inputs.parkingbrake then brakes(A.want.brake or 0, A.want.parkingbrake or 0) end
    A.limit()
    if gear and c and c.shiftToGearIndex then c.shiftToGearIndex(gear) end -- [UNCONFIRMED]
    if force then -- no graphics steps while paused: consume the inputs now
      input.updateGFX(obj:getPhysicsDt()) -- [UNCONFIRMED] that calling this by hand works
      A.graphics()
    end
  end
  function A.failsafe()
    if A.armed then A.braking = true brakeStep() end
  end
  function A.send(id, extra, beat)
    -- Only shortly after a command, and once braking only a command ends it.
    if beat == A.session and not A.braking and A.since < 1.0 then A.quiet = 0 end
    local e = electrics.values
    local r = {session = A.session, t = A.t, n = A.n, dt = obj:getPhysicsDt(), seq = A.seq, gseq = A.gseq,
      effective = A.effective, resets = A.resets, mode = e.gearboxMode, -- [BeamMP] "arcade" or "realistic"
      gear = e.gear, steering_input = e.steering_input, -- gear [BeamMP]
      abs = e.abs, esc = e.esc, tcs = e.tcs} -- [UNCONFIRMED]
    local p = obj:getPosition()
    r.p, r.v = {p.x, p.y, p.z}, {obj:getVelocityXYZ()} -- same instant as t, unlike the GE pose
    if A.cut and (A.ticks or 0) > 0 then r.got = A.sum / A.ticks end
    if extra then r.extra = extra() end
    obj:queueGameEngineLua(string.format( -- [src]
      "local G = rawget(_G, 'aiBridgeG') if G then G.put(%d, %q) end", id, jsonEncode(r)))
  end
  rawset(_G, "aiBridgeV", A)
end
-- [UNCONFIRMED] that the vehicle VM has this global and that R calls it; wrapped only if present.
-- A.jumped() does not depend on it.
local onReset = rawget(_G, "onVehicleReset")
if type(onReset) == "function" and onReset ~= A.rhook then
  A.rhook = function(...)
    onReset(...)
    A.reset()
  end
  rawset(_G, "onVehicleReset", A.rhook)
end
enablePhysicsStepHook() -- [src] each time: init and reset may switch the step off again
if rawget(_G, "onGraphicsStep") ~= A.ghook then
  local original = rawget(_G, "onGraphicsStep") -- [src] global
  A.ghook = function(dt, ...)
    if original then original(dt, ...) end
    A.graphics()
  end
  rawset(_G, "onGraphicsStep", A.ghook)
end
if rawget(_G, "onPhysicsStep") ~= A.hook then -- [UNCONFIRMED] that rebinding this works
  local original = rawget(_G, "onPhysicsStep")
  A.hook = function(dt, ...)
    if original then original(dt, ...) end
    A.tick(dt)
  end
  rawset(_G, "onPhysicsStep", A.hook)
end
"""

VE_VERSION = hashlib.sha1(VE_INSTALL.encode()).hexdigest()[:12]  # changes with the code

VE_WHEELS = r"""function()
  local out = {}
  local function v(a) return {a.x, a.y, a.z} end
  for _, w in pairs(wheels.wheels) do -- [BeamMP]; node1, node2, name [UNCONFIRMED]
    local a, b = obj:getNodePosition(w.node1), obj:getNodePosition(w.node2) -- [BeamMP]
    out[w.name] = {axle = v(b - a), mid = v((a + b) * 0.5)}
  end
  return out
end"""

VE_MASS = r"""function()
  local m, x, y, z = 0, 0, 0, 0
  for _, n in pairs(v.data.nodes) do -- [BeamMP] the whole calculation is theirs
    local k, p = obj:getNodeMass(n.cid), obj:getNodePosition(n.cid)
    m, x, y, z = m + k, x + k * p.x, y + k * p.y, z + k * p.z
  end
  return {cg_rel = {x / m, y / m, z / m}, mass = m} -- relative to the vehicle, world axes
end"""

# ---- game-engine VM ------------------------------------------------------------
GE_INSTALL = r"""
local G = rawget(_G, "aiBridgeG")
if not G then
  G = {box = {}}
  function G.put(id, s) G.box[id] = s end
  rawset(_G, "aiBridgeG", G)
end
G.box, G.stepped = {}, 0 -- sequence numbers restart with each client
"""


def lua_num(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite number for the game")
    return repr(x)


def response(ticks, signal, least):
    """(tick where a step response starts, tick where it is 90 % done).

    signal[0] must be from before the step. The start is a line through the 20-60 %
    part, extended back to the starting level. None if the signal hardly changed."""
    if len(signal) < 5:
        return None
    start, end = signal[0], sum(signal[-5:]) / 5
    if abs(end - start) < least:
        return None
    frac = [(v - start) / (end - start) for v in signal]
    done = next((ticks[i] for i, f in enumerate(frac) if f >= 0.9), None)
    top = next((i for i, f in enumerate(frac) if f >= 0.6), None)
    if done is None or top is None:
        return None
    band = [i for i in range(top + 1) if 0.2 <= frac[i] <= 0.6]
    if len(band) >= 2 and frac[band[-1]] > frac[band[0]]:
        a, b = band[0], band[-1]
        return ticks[a] - frac[a] * (ticks[b] - ticks[a]) / (frac[b] - frac[a]), done
    first = next(i for i, f in enumerate(frac) if f >= 0.2)
    return ticks[max(first - 1, 0)], done  # a jump between two samples


def summary(values):
    if not values:
        return {"median": None, "min": None, "max": None, "n": 0}
    v = sorted(values)
    return {"median": round(v[len(v) // 2], 4), "min": round(v[0], 4),
            "max": round(v[-1], 4), "n": len(v)}


SIGNALS = [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, n)]


class Interrupts:
    """Ctrl+C as a flag. Python runs a signal handler between any two bytecodes, also inside a
    finalizer, where its KeyboardInterrupt is printed and thrown away: the car would drive on.
    So the first signal only sets a flag, which the bridge checks in normal code. A second one
    raises at once, for when something is stuck, and leaves the flag set in case it is lost too.
    """

    def __init__(self):
        self.owners = weakref.WeakSet()  # bridges that may be driving
        self.saved = {}  # signal -> the default handler we replaced
        self.pending, self.presses = False, 0

    def handle(self, signum, frame):
        self.pending, self.presses = True, self.presses + 1
        if self.presses > 1:
            raise KeyboardInterrupt
        os.write(2, b"\nstopping at the next command; press Ctrl+C again to stop at once\n")

    def install(self, owner):
        """Only in the main thread, and only over Python's defaults: a program with its own
        handler (drive.py), or one that ignores the signal, keeps that."""
        if threading.current_thread() is not threading.main_thread():
            return
        if not self.owners:
            self.pending, self.presses = False, 0
        self.owners.add(owner)
        for sig in SIGNALS:
            old = signal.getsignal(sig)
            if old == (signal.default_int_handler if sig == signal.SIGINT else signal.SIG_DFL):
                self.saved[sig] = old
                signal.signal(sig, self.handle)

    def check(self):
        if self.pending:
            self.pending = False
            raise KeyboardInterrupt

    def release(self, owner):
        """Put the handlers back after the last bridge. True: a signal is still unanswered."""
        if owner not in self.owners:
            return False
        self.owners.discard(owner)
        if self.owners or threading.current_thread() is not threading.main_thread():
            return False
        for sig, old in self.saved.items():
            if signal.getsignal(sig) == self.handle:
                signal.signal(sig, old)
        self.saved.clear()
        unanswered, self.pending = self.pending, False
        return unanswered


interrupts = Interrupts()


class NotAtStart(McpError, bridge_core.PlainError):
    """Our own teleport did not put the car back where it started."""


def angle_between(a, b):
    """Degrees between two vectors; NaN if either is unusable."""
    size = math.hypot(*a) * math.hypot(*b)
    if not 0 < size < math.inf:
        return math.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / size))))


class McpBridge(bridge_core.BaseBridge):
    catch_signals = True  # False: the program handles Ctrl+C itself

    def __init__(self, client, info=None, watchdog=WATCHDOG):
        super().__init__()
        if not 0.1 <= watchdog <= 2.0:  # also rejects NaN
            raise ValueError(f"watchdog {watchdog} s: use 0.1 to 2.0")
        self.watchdog = watchdog
        self.mcp, self.info = client, info or {}
        self.vid = None
        self.start = None
        self.stepping = False
        self.tick = None  # s per physics tick, measured
        self.gfx_when_paused = None  # measured by start_stepping
        self.input_delay_ticks = None  # measured: 0 means consumed before the step
        self.session = secrets.randbelow(2**30) + 1
        self.hook_proven = False  # has the watchdog's clock been seen to advance?
        self.delays = None  # measure_delays() result
        self.delays_in_metadata = False
        self._expect_reload = False
        self.flush_steps = 0  # 1-frame steps needed to make paused vehicle Lua run
        self._per_frame = None  # physics ticks per stepped frame, measured
        self._speed = SLOW  # time scale while stepping
        self._together = True  # may a command and its step share a request? Until one comes late
        self._unread = []  # reports asked for but not needed any more
        self._menu = self._told = False  # did the player pause the game during the last request?
        self._owed = 0.0  # ticks the last step fell short (+) or ran over (-)
        self._seq = self._rid = 0
        self._pending = {}
        self._gear = self._mode = None
        self._mode_before, self._mode_changed = None, False  # the player's gearbox mode
        self._throttle = 0.0  # newest throttle asked for
        self._report = None  # newest vehicle report
        self._sample = None
        self._t_offset = self._t_last = 0.0
        self._sample_before = None  # (time, position, speed)
        self.reset_seen = False  # latched: no more throttle from this bridge
        self._resets = None  # the vehicle's reset count

    def describe(self):
        v = self.info.get("serverInfo", {})
        return f"{v.get('name')} {v.get('version')} on port {self.mcp.port}"

    # ---- plumbing --------------------------------------------------------------
    def _ge(self, body):
        if self.vid is None:
            raise McpError("call spawn_car() first")
        return self.mcp.run_lua(
            f"local veh = getObjectByID({int(self.vid)})\n"  # [src]
            "if not veh then error('the car is gone') end\n" + body)

    def _to_vehicle(self, call):
        return (f'veh:queueLuaCommand([==[local VERSION = "{VE_VERSION}"\n'
                f"{VE_INSTALL}\n{call}]==])\n")  # [src]

    def _check_interrupt(self):
        try:
            interrupts.check()
        except KeyboardInterrupt:
            self._pending, self._throttle = {}, 0.0  # nothing queued may still go out
            try:  # nor may the car keep the pedal it has, if the program catches this and goes on
                self._ge(self._to_vehicle("aiBridgeV.failsafe()"))
            except (McpError, OSError, ValueError, http.client.HTTPException) as e:
                warnings.warn(f"could not tell the car to stop: {e!r}")
            raise

    def _command(self, expected_gap, moved=False):
        """Lua queuing the pending inputs; every command also feeds the watchdog."""
        if self.catch_signals:
            interrupts.install(self)
        self._check_interrupt()
        if self._pending.get("throttle", 0) > 0 and not self.hook_proven:
            self._pending = {}
            raise McpError("refusing throttle: the watchdog is not proven to run "
                           "(call bridge_core.prepare first)")
        if self._pending.get("throttle", 0) > 0 and self.reset_seen:
            self._pending = {}
            raise McpError("refusing throttle: the car was reset. Start again.")
        self._seq += 1
        self._throttle = self._pending.get("throttle", self._throttle)
        inputs = ",".join(f"{k}={lua_num(v)}" for k, v in self._pending.items())
        gear = "nil" if self._gear is None else str(int(self._gear))
        mode = "nil" if self._mode is None else f'"{self._mode}"'
        self._pending, self._gear, self._mode = {}, None, None
        return self._to_vehicle(
            f"aiBridgeV.cmd({self.session},{self._seq},{lua_num(expected_gap + (STEP_MARGIN if self.stepping else self.watchdog))},{{{inputs}}},{gear},{mode},"
            f"{'true' if self.stepping and self.gfx_when_paused is False else 'false'},"
            f"{'true' if moved else 'false'},{lua_num(self.max_speed or 0)},"
            f"{lua_num(self.max_distance or 0)})")

    def _step_frames(self, n):
        """[seen in 0.41] be:physicsStep(n) returns at once; the game then runs n rendered FRAMES,
        each as long as that frame took. A new call replaces the frames still to come."""
        self._seq += 1
        return (f"if aiBridgeG.stepped < {self._seq} then aiBridgeG.stepped = {self._seq}\n"
                # a menu that was open leaves full speed behind; never undo one that still is
                f"  if be:getEnabled() then be:setSimulationTimeScale({self._speed}) end\n"
                f"  be:setPhysicsRunning(false) be:physicsStep({int(n)}) end\n")  # [src]

    def _report_request(self, extra="nil"):
        self._rid += 1
        # In real time a report request also shows the program is alive (slow replies must not
        # trip the watchdog). Not while stepping: there it would lengthen the stop.
        beat = "nil" if self.stepping else self.session
        return self._to_vehicle(f"aiBridgeV.send({self._rid}, {extra}, {beat})")

    def _collect(self, prefix="", extra="nil", until=None):
        """Run `prefix`, then fetch a vehicle report plus the pose read in one GE call.

        `until(report)` lets the caller insist on a finished step.
        """
        old = "".join(f"aiBridgeG.box[{i}] = nil " for i in self._unread)
        self._ge(old + prefix + self._report_request(extra))
        self._unread = waiting = [self._rid]
        asked = time.monotonic()
        end, newest = asked + self.mcp.timeout, None
        self._menu = False
        while True:
            more = ""
            if until is not None and len(waiting) < 3:  # one answer per frame, not per round trip
                more = self._report_request(extra)
                waiting.append(self._rid)
            rid = waiting[0]
            got = json.loads(self._ge(
                more + f"local s = aiBridgeG.box[{rid}] aiBridgeG.box[{rid}] = nil\n"
                "local function v(a) return {a.x, a.y, a.z} end\n"
                "return jsonEncode({r = s, on = be:getEnabled(), pos = v(veh:getPosition()), "  # [src] all getters
                "vel = v(veh:getVelocity()), dir = v(veh:getDirectionVector()), "
                "up = v(veh:getDirectionVectorUp())})"))
            if self.stepping and got.get("on") is False:
                # [seen in 0.41] a menu or J: steps do nothing until the player goes on
                if not self._told:
                    print("  paused in the game: waiting until you close the menu or press J", flush=True)
                self._menu = self._told = True
                asked = time.monotonic()
                end = asked + self.mcp.timeout
                self._check_interrupt()
            elif self._told:
                self._told = False
            if got.get("r"):
                waiting.pop(0)
                report = json.loads(got["r"])
                if report.get("session") not in (0, self.session):
                    raise McpError("another client is driving this car")
                if not self._mode_changed and report.get("mode") in ("arcade", "realistic"):
                    self._mode_before = report["mode"]
                resumed = self._menu and got.get("on")  # what was left of the step is lost
                if until is None or until(report) or resumed:
                    got["r"] = report
                    return got
                asked = time.monotonic()  # it answers: a flush now would cut the step short
                if report["n"] != newest:
                    newest, end = report["n"], asked + self.mcp.timeout
            elif self.stepping and time.monotonic() - asked > 0.3:
                # vehicle Lua apparently only runs while physics advances
                self.flush_steps += 1
                self._ge(self._step_frames(1))
                asked = time.monotonic()
            if time.monotonic() > end:
                raise McpError("no answer from the vehicle (is onPhysicsStep hooked, "
                               "is the game in a level and not in a menu?)")

    def _store(self, got):
        r = got["r"]
        reloaded = r["t"] + self._t_offset < self._t_last - 1e-9
        if reloaded:
            self._t_offset = self._t_last
        self._t_last = r["t"] + self._t_offset
        previous = self._sample_before
        self._sample_before = (self._t_last, tuple(r["p"]), math.hypot(*r["v"]))
        jumped = False
        if previous:
            dt = max(0.0, self._t_last - previous[0])
            v0, v1 = previous[2], self._sample_before[2]
            jumped = (math.dist(previous[1], r["p"]) > max(v0, v1) * dt + 0.5
                      or abs(v1 - v0) > 30 * dt + 3)
        count = r.get("resets", 0)
        jumped = jumped or (self._resets is not None and count != self._resets)
        self._resets = count
        self._report = r
        self._sample = {
            "time": self._t_last, "pos": tuple(got["pos"]), "vel": tuple(got["vel"]),
            "dir": tuple(got["dir"]), "up": tuple(got["up"]),
            "gear": str(r.get("gear") or ""), "steering_input": r.get("steering_input"),
            "assists": {k: r.get(k) for k in ("abs", "esc", "tcs")}}
        expected, self._expect_reload = self._expect_reload, False
        if (reloaded or jumped) and not expected:
            self._prev = self.last = None
            self.reset_seen = True
            raise McpError(f"the vehicle was {'reloaded' if reloaded else 'reset or moved'} "
                           "outside this program; stopping")
        return self._sample

    # ---- primitives ------------------------------------------------------------
    def spawn_car(self):
        """Adopts the car you already have; it does not load a map or spawn."""
        got = json.loads(self.mcp.run_lua(
            GE_INSTALL +
            "local veh = getObjectByID(be:getPlayerVehicleID(0))\n"  # [src]
            "if not veh then error('no player vehicle') end\n"
            "local function v(a) return {a.x, a.y, a.z} end\n"
            "local ok, model = pcall(function() return veh:getJBeamFilename() end)\n"  # [UNCONFIRMED]
            "return jsonEncode({vid = veh:getID(), model = ok and model or nil, "
            "config = tostring(veh.partConfig), pos = v(veh:getPosition()), "
            "dir = v(veh:getDirectionVector()), up = v(veh:getDirectionVectorUp())})"))
        self.vid, self.start = got["vid"], got
        self.model, self.config = got.get("model"), got.get("config")
        return "UNKNOWN", (f"using your car {self.model} ({self.config}); drivetrain not checked, "
                           "load a flat map and an RWD car yourself")

    def _ticking(self):
        """Does the vehicle's tick counter advance while physics runs?"""
        first = self._collect()["r"]["n"]
        time.sleep(0.3)
        return self._collect()["r"]["n"] > first

    def start_stepping(self):
        """True: paused stepping. False: real time, with a proven watchdog. Raises if
        the watchdog's clock never ticks: then nothing here may drive the car."""
        self._ge(f"be:setPhysicsRunning(false) be:setSimulationTimeScale({SLOW})\n")  # [src]
        self.stepping, self.gfx_when_paused, self.hook_proven = True, None, False
        self.flush_steps, self._owed = 0, 0.0
        self._speed, self._per_frame, self._together = SLOW, None, True
        try:
            first = self._collect(self._command(0.0))["r"]
            # do graphics steps (which consume inputs) happen while physics is paused?
            end = time.monotonic() + 0.5
            seen = first
            while seen["gseq"] < self._seq and time.monotonic() < end:
                seen = self._collect()["r"]
            self.gfx_when_paused = seen["gseq"] >= self._seq and self.flush_steps == 0
            got = self._run_frames(4, seen["n"])
        except McpError as e:
            warnings.warn(str(e))
            self.stepping = False
            self._ge("be:setPhysicsRunning(true) be:setSimulationTimeScale(1)\n")
            if not self._ticking():
                raise McpError("the physics-step hook never ticks, so there is no watchdog and "
                               "no sim time; not driving") from e
            self.hook_proven = True
            return False
        self.hook_proven = True
        self.tick = got["r"]["dt"]
        self._store(got)
        return True

    def _run_frames(self, frames, start, prefix=""):
        """Step whole frames and wait for the last: the count is about right and stands still."""
        last, flushed = [start, time.monotonic()], self.flush_steps
        # not measured yet: only standing still for a while counts
        enough = start + (frames - 0.5) * self._per_frame if self._per_frame else math.inf

        def stopped(r):
            if self.flush_steps > flushed + 1 and r["n"] > start:
                return True  # every answer needs a flush step, so the count never stands still
            if r["n"] != last[0]:
                last[:] = r["n"], time.monotonic()
                return r["n"] < start
            return r["n"] > start and (r["n"] >= enough or time.monotonic() - last[1] > 0.15)

        got = self._collect(prefix + self._step_frames(frames), until=stopped)
        if got["r"]["n"] > start and not self._menu:
            full = (got["r"]["n"] - start) / frames / self._speed  # ticks per frame at full speed
            self._speed = 1.0 if full * got["r"]["dt"] <= LONG_FRAME else SLOW
            self._per_frame = max(1.0, full * self._speed)
        return got

    def advance(self, dt):
        self._check_interrupt()
        moving = self._report is not None and math.hypot(*self._report["v"]) > 0.3
        if self.stepping and self.max_speed and dt > SLICE and (moving or self._throttle > 0):
            left, most = max(1, round(dt / self.tick)), max(1, round(SLICE / self.tick))
            while left > 0:
                self._advance(min(left, most) * self.tick)
                left -= most
        else:
            self._advance(dt)
        self._check_interrupt()  # one that arrived while waiting

    def _advance(self, dt):
        if not self.stepping:
            self._ge(self._command(dt))
            self._sample = None
            time.sleep(dt)
            return
        ticks = max(1, round(dt / self.tick))
        command = self._command(dt)
        seq = self._seq
        together = self._together and self.gfx_when_paused is False  # as in the real game
        if not self.flush_steps and not together:
            # Queued vehicle Lua runs on a later frame, after a synchronous physicsStep.
            # So deliver the inputs (and let a graphics step read them) before stepping.
            key = "gseq" if self.gfx_when_paused else "seq"
            before = self._collect(command, until=lambda r: r[key] >= seq)["r"]["n"]
            command = ""
        else:
            before = self._report["n"]
        goal, n, got = before + ticks + self._owed, before, None
        while got is None or (n >= before and goal - n > self._per_frame / 2):
            got = self._run_frames(max(1, round((goal - n) / self._per_frame)), n, command)
            n, command = got["r"]["n"], ""
        # the next step makes up the difference, so the average is right
        self._owed = max(-ticks / 2, min(ticks / 2, goal - n)) if n >= before else 0.0
        r = got["r"]
        self.tick = r["dt"] or self.tick
        if r["gseq"] >= seq and r["n"] >= before:
            self.input_delay_ticks = max(0, r["effective"] - before)
            if self.input_delay_ticks:
                self._together = False
                warnings.warn(f"inputs took effect {self.input_delay_ticks} ticks into the step")
        self._store(got)

    def applied(self):
        """The mean pedal the car got since the last command, if the cap or the distance
        limit changed it; None if it got what was sent."""
        if not self.stepping:
            self._store(self._collect())
        return self._report.get("got") if self._report else None

    def sample(self):
        if not self.stepping or self._sample is None:
            self._store(self._collect())
        return dict(self._sample)

    def apply(self, gear=None, **inputs):
        self._check_interrupt()
        unknown = set(inputs) - {"steering", "throttle", "brake", "parkingbrake"}
        if unknown:
            raise ValueError(f"unknown inputs: {unknown}")
        for name, value in inputs.items():
            low = -1 if name == "steering" else 0
            if not low <= value <= 1:  # also rejects NaN
                raise ValueError(f"{name} {value}: use {low} to 1")
        self._pending.update(inputs)
        if gear is not None:
            self._gear = gear
            self._mode_changed = True  # shiftToGearIndex may switch arcade to realistic [UNCONFIRMED]
        if not self.stepping:  # real time: act now
            self._ge(self._command(0.0))

    def set_shift_mode(self, mode):
        self._mode = {"realistic_automatic": "realistic", "arcade": "arcade"}[mode]
        self._mode_changed = True
        if not self.stepping:
            self._ge(self._command(0.0))

    def _vehicle_extra(self, lua):
        got = self._collect(extra=lua)
        self._store(got)
        return got

    def wheel_data(self):
        wheels = self._vehicle_extra(VE_WHEELS)["r"].get("extra") or {}
        if not {"FL", "FR", "RL", "RR"} <= set(wheels):
            raise McpError(f"wheel names not as expected: {sorted(wheels)}")
        return wheels

    def _mass(self):
        got = self._vehicle_extra(VE_MASS)
        return got["r"]["extra"], got["pos"]

    def cg_world(self):
        extra, pos = self._mass()
        return tuple(c + p for c, p in zip(extra["cg_rel"], pos))

    def mass_properties(self):
        return {"total_mass": self._mass()[0]["mass"]}

    # ---- input delay -------------------------------------------------------------
    def metadata(self):
        meta = super().metadata()
        if self.delays_in_metadata and self.delays is None:
            try:
                self.measure_delays()
            except (McpError, ValueError, KeyError) as e:
                meta["input_delay_error"] = repr(e)
        found = {k: v for k, v in (self.delays or {}).items() if v.get("median") is not None}
        if found:
            meta["input_delay_s"] = {k: v["median"] for k, v in found.items()}
            meta["input_delay_range_s"] = {k: [v["min"], v["max"]] for k, v in found.items()}
            meta["input_delay_method"] = "wheel_response"
        return meta

    def measure_delays(self, trials=10, dt=0.05, every=4):
        """Step an input and time the car's response, per physics tick. Drives the car.

        Times are simulation s from the moment of send() (the row time). steer, brake,
        throttle: until the response starts (front wheel angle, parked; forward
        acceleration). *_90: until 90 % done. steering_input: until the car's electrics
        show the command, i.e. what this backend and the input route add.
        """
        if not self.stepping:
            raise McpError("delay measurement needs paused stepping")
        names = ("steer", "brake", "throttle")
        found = {k: [] for n in names for k in (n, n + "_90")}
        found["steering_input"] = []
        for kind in names:
            self.reset()
            on_value = {"steer": (0.5, 0.0), "brake": (0.0, -0.5), "throttle": (0.0, 0.5)}[kind]
            for i in range(trials):
                if kind == "steer":
                    command = (0.5 if i % 2 == 0 else -0.5, 0.0)
                else:
                    self._reach(10.0 if kind == "brake" else 5.0, dt)
                    command = on_value
                self._vehicle_extra(f"function() aiBridgeV.traceOn({int(every)}) return 1 end")
                self.step(dt)  # baseline from before the step
                start = self._report["n"]
                self.send(*command)
                for _ in range(10):
                    self.step(dt)
                trace = self._vehicle_extra(
                    "function() local t = aiBridgeV.trace aiBridgeV.trace = nil "
                    "return t or aiBridgeV.trace_error end")["r"]["extra"]
                if not isinstance(trace, list):
                    raise McpError(f"delay measurement failed in the car: {trace}")
                ticks = [s["n"] for s in trace]
                if kind == "steer":
                    signal = [(cv.wheel_angle(s["FL"], s["dir"], s["up"]) +
                               cv.wheel_angle(s["FR"], s["dir"], s["up"])) / 2 for s in trace]
                    raw = [s.get("steering_input") for s in trace]
                    moved = next((j for j, v in enumerate(raw) if v != raw[0]), None)
                    if moved:  # it changed somewhere after the previous sample
                        found["steering_input"].append(max(0, ticks[moved - 1] - start) * self.tick)
                else:  # acceleration over each sample interval, dated at its end
                    signal = [(b["speed"] - a["speed"]) / ((b["n"] - a["n"]) * self.tick)
                              for a, b in zip(trace, trace[1:])]
                    ticks = ticks[1:]
                got = response(ticks, signal, 0.01 if kind == "steer" else 0.3)
                if got is not None:
                    found[kind].append((got[0] - start) * self.tick)
                    found[kind + "_90"].append((got[1] - start) * self.tick)
        self.delays = {k: summary(v) for k, v in found.items()}
        self.send(0.0, -1.0)
        self.step(dt)
        return self.delays

    def _reach(self, speed, dt):
        """Get to about `speed` m/s straight ahead, then coast briefly."""
        if self.max_speed:
            speed = min(speed, 0.8 * self.max_speed)
        for _ in range(400):
            if self.read_state()["vx"] >= speed:
                break
            self.send(0.0, 1.0)
            self.step(dt * 4)
        self.send(0.0, 0.0)
        self.step(0.5)

    def teleport_to_start(self):
        s = self.start
        vec = lambda a: f"vec3({','.join(map(lua_num, a))})"
        self._ge(f"local d, u = {vec(s['dir'])}, {vec(s['up'])}\n"
                 # [seen in 0.41] d keeps the direction; -d turned the car around
                 f"spawn.safeTeleport(veh, {vec(s['pos'])}, quatFromDir(d, u), nil, nil, nil, nil, true)\n")
        self._pending = {"steering": 0.0, "throttle": 0.0, "brake": 1.0, "parkingbrake": 0.0}
        self._ge(self._command(2.0, moved=True))
        self._resets = self._sample_before = None
        self._sample = None
        self._expect_reload = True
        if self.stepping:
            self._store(self._run_frames(1, self._report["n"]))

    def check_start(self):
        """Raise unless the car is where it started, facing the same way and upright as then.
        After that no throttle is accepted: every run would head somewhere nobody cleared."""
        s = self.sample()
        off = math.dist(s["pos"], self.start["pos"])
        turned = angle_between(s["dir"], self.start["dir"])
        tilted = angle_between(s["up"], self.start["up"])
        if off <= START_DISTANCE and turned <= START_ANGLE and tilted <= START_ANGLE:
            return  # NaN gets past none of these
        self.reset_seen = True
        raise NotAtStart(f"stopping: moving the car back to its start put it {off:.1f} m away, turned "
                         f"{turned:.0f} degrees and tilted {tilted:.0f} degrees from how it stood")

    def road_network(self):
        return json.loads(self.mcp.run_lua(r"""
local out = {}
local function v(a) return {a.x, a.y, a.z} end
for _, name in ipairs(scenetree.findClassObjects("DecalRoad")) do -- [UNCONFIRMED]
  local road = scenetree.findObject(name)
  if road then
    local edges = {}
    for i = 0, road:getEdgeCount() - 1 do -- [UNCONFIRMED] all four calls
      edges[#edges + 1] = {left = v(road:getLeftEdgePosition(i)),
        middle = v(road:getMiddleEdgePosition(i)), right = v(road:getRightEdgePosition(i))}
    end
    if #edges > 1 then out[tostring(name)] = {edges = edges} end
  end
end
return jsonEncode(out)""") or "{}")

    def _restore_gearbox(self):
        """Only on a car seen at rest, on the parking brake: arcade reads a held brake as reverse."""
        try:
            self._ge(self._to_vehicle(
                'input.event("brake", 0, 2) input.event("parkingbrake", 1, 2)\n'
                f'controller.mainController.setGearboxMode("{self._mode_before}")'))  # [BeamMP]
        except (McpError, OSError, ValueError, http.client.HTTPException) as e:
            warnings.warn(f"could not put the gearbox back in {self._mode_before} mode: {e!r}")

    def _confirm_stop(self):
        """Is the car seen at rest, and still so a moment later, within STOP_WAIT?"""
        end, since = time.monotonic() + STOP_WAIT, None
        while time.monotonic() < end:
            try:
                speed = float(self._ge("local v = veh:getVelocity() "  # [src]
                                       "return tostring(math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z))"))
                now = time.monotonic()
                since = (since or now) if speed < 0.5 else None  # NaN is not at rest
                if since and now - since >= 0.3:
                    return True
            except McpError:  # the server answered: the car is gone, say
                return False
            except (OSError, ValueError, http.client.HTTPException):
                since = None
            time.sleep(0.1)
        return False

    def close(self):
        """Brake the car, unpause and see that it stopped. Leaves the game running.

        The two are separate requests: a car that is gone (level reloaded, exit to
        menu) must not leave the game frozen.
        """
        previous = {}  # a second Ctrl+C must not cut the stop short
        if threading.current_thread() is threading.main_thread():
            previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in SIGNALS}
        try:
            if self.vid is None:
                return
            self.mcp.close()  # a fresh connection, and no long waits from here
            self.mcp.timeout = min(self.mcp.timeout, 3.0)
            # not the pending inputs: brake, and let the watchdog finish the job
            for what, send in (
                    ("tell the car to stop", lambda: self._ge(
                        self._to_vehicle("aiBridgeV.failsafe()"))),
                    ("unpause the game (press J)", lambda: self.mcp.run_lua(
                        "be:setPhysicsRunning(true) be:setSimulationTimeScale(1)"))):  # [src]
                try:
                    send()
                except (McpError, OSError, ValueError, http.client.HTTPException) as e:
                    warnings.warn(f"could not {what}: {e!r}")
            if self._seq and not self._confirm_stop():
                print(NOT_CONFIRMED, file=sys.stderr, flush=True)
            elif self._mode_changed and self._mode_before:
                self._restore_gearbox()
        finally:
            self.mcp.close()
            for sig, old in previous.items():
                if old is not None:  # None: not set from Python, cannot be put back
                    signal.signal(sig, old)
            unanswered = interrupts.release(self)
        if unanswered:  # pressed, but no command came after it: still answer
            raise KeyboardInterrupt


# ---- module contract -------------------------------------------------------------
def add_arguments(parser):
    parser.add_argument("--port", type=int, default=PORT, help="base MCP port")
    def seconds(text):
        value = float(text)
        if not 0.1 <= value <= 2.0:  # also rejects NaN
            raise argparse.ArgumentTypeError(f"{text}: use 0.1 to 2.0 seconds")
        return value

    parser.add_argument("--watchdog", type=seconds, default=WATCHDOG,
                        help="real time only: sim s without a message before the car brakes")


def open_bridge(args):
    watchdog = getattr(args, "watchdog", WATCHDOG)
    bridge = McpBridge(*find_server(getattr(args, "port", PORT)), watchdog=watchdog)
    cap_kmh = getattr(args, "speed_cap", None)  # drive.py: a second line behind its own cap
    if cap_kmh is not None:
        bridge.catch_signals = False  # drive.py has its own handler
        bridge.max_speed = cap_kmh / 3.6 + 1.0 if cap_kmh > 0 else None
    elif getattr(args, "max_speed", None):
        bridge.max_speed = args.max_speed / 3.6
    bridge.delays_in_metadata = getattr(args, "mode", None) == "calibrate"
    return bridge


def connect(port=PORT, max_speed=50.0):
    """Open, adopt the player's car and set up: the equivalent of Bridge's connect().

    max_speed: km/h, held by the vehicle itself. None removes the cap.
    """
    if max_speed is not None and not (0 < max_speed < math.inf):  # also rejects NaN
        raise ValueError(f"max_speed {max_speed}: km/h above 0, or None for no cap")
    bridge = McpBridge(*find_server(port))
    bridge.max_speed = None if max_speed is None else max_speed / 3.6
    try:
        bridge.spawn_car()
        return bridge_core.prepare(bridge)
    except BaseException:  # the caller never gets the bridge, so stop the car here
        bridge.close()
        raise


if __name__ == "__main__":
    bridge_core.cli(backend=sys.modules[__name__])
