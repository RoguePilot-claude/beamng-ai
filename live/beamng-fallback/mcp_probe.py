"""Run this first. Without --drive it only reads; with --drive the car moves.

    python mcp_probe.py              connect, list tools, versions, latency, and look up what
                                     the bridge needs in your car
    python mcp_probe.py --drive      plus the seven bridge checks and the unknowns

Setup: MCP server enabled in the game, flat open map (Grid, small), one RWD car.
Prints an ANSWERS block: send that whole output back.
"""

import argparse
import math
import sys
import time
import warnings

import mcp_client  # standard library only; --drive also needs numpy and ../beamng-bridge

mcp_backend = bridge_core = None


def timed(fn, n=30):
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return f"median {times[n // 2]:.1f} ms, max {times[-1]:.1f} ms"


def ask(label, fn):
    try:
        print(f"  {label}: {fn()}", flush=True)
    except Exception as e:  # one unanswered question must not hide the rest
        print(f"  {label}: could not tell ({e!r})", flush=True)


# ---- what the bridge needs from the game, looked up without touching anything ------------
# Both chunks only read: no input, hook, gearbox, pause, step or new global. Every lookup has its
# own pcall. They answer in plain text: name~type~value^name~type~value...
LOOK = r"""
local out = {}
local function note(name, look)
  local ok, v = pcall(look)
  local text = tostring(v):gsub("[%c~^]", " ")
  out[#out + 1] = name .. "~" .. (ok and type(v) or "error") .. "~" .. text
end
local function at(path)
  local v = _G
  for key in path:gmatch("[^.]+") do
    if v == nil then return nil end
    v = v[key]
  end
  return v
end
local function types(list)
  for path in list:gmatch("%S+") do note(path, function() return at(path) end) end
end
"""
GAME_FUNCTIONS = "be.physicsStep be.setPhysicsRunning"
CAR_FUNCTIONS = ("obj.getPhysicsDt obj.getVelocityXYZ obj.getPosition enablePhysicsStepHook onVehicleReset "
                 "onPhysicsStep onGraphicsStep input.updateGFX controller.mainController.setGearboxMode "
                 "controller.mainController.shiftToGearIndex")
ELECTRICS = "gearboxMode gear gearIndex abs esc tcs hasABS steering_input"
GAME_LOOK = LOOK + f"""
types("{GAME_FUNCTIONS}")
local veh = getObjectByID(be:getPlayerVehicleID(0))
if veh then note("veh:getJBeamFilename()", function() return veh:getJBeamFilename() end) end
return table.concat(out, "^")
"""
CAR_LOOK = LOOK + f"""
types("{CAR_FUNCTIONS}")
note("obj:getPhysicsDt()", function() return obj:getPhysicsDt() end)
for name in ("{ELECTRICS}"):gmatch("%S+") do
  note("electrics." .. name, function() return electrics.values[name] end)
end
""" + r"""
local function xyz(p) return string.format("%.5f %.5f %.5f", p.x, p.y, p.z) end
note("dir", function() return xyz(obj:getDirectionVector()) end)
note("up", function() return xyz(obj:getDirectionVectorUp()) end)
note("wheels", function()
  local n = 0
  for _, w in pairs(wheels.wheels) do
    n = n + 1
    local k = "wheel " .. n .. " "
    note(k .. "name", function() return w.name end)
    note(k .. "node1", function() return w.node1 end)
    note(k .. "node2", function() return w.node2 end)
    note(k .. "end1", function() return xyz(obj:getNodePosition(w.node1)) end)
    note(k .. "end2", function() return xyz(obj:getNodePosition(w.node2)) end)
  end
  return n
end)
"""
# The car can only answer later, so its text waits here for our next request, which removes it.
SLOT = "local slot = type(package) == 'table' and package.loaded or math\n"


def look_up(mcp, wait=5.0):
    """{name: (Lua type, text)} from the game, plus the car's own if there is a car that answers.
    Second value: why the car's part is missing, or None."""
    def parse(text):
        return {n: (t, v) for n, t, v in (item.split("~") for item in text.split("^") if item)}

    found = parse(mcp.run_lua(GAME_LOOK))
    if "veh:getJBeamFilename()" not in found:
        return found, "no car: spawn one and run this again"
    mine = str(time.time_ns())  # an answer to an earlier run does not count
    reply = (f"obj:queueGameEngineLua(string.format({SLOT!r} .. 'slot.aiBridgeProbe = %q', "
             f"'{mine}^' .. table.concat(out, '^')))")
    mcp.run_lua("local veh = getObjectByID(be:getPlayerVehicleID(0))\n"
                f"veh:queueLuaCommand([==[{CAR_LOOK}\n{reply}]==])")
    end = time.monotonic() + wait
    while time.monotonic() < end:
        text = mcp.run_lua(SLOT + "local s = slot.aiBridgeProbe slot.aiBridgeProbe = nil return s or ''")
        stamp, _, rest = text.partition("^")
        if stamp == mine:
            found.update(parse(rest))
            return found, None
        time.sleep(0.1)
    return found, f"the car did not answer in {wait:g} s. If the game is paused, press J and run this again"


def parts(vector, forward, up):
    """A world vector as (forward, left, up) of the car. Same sides as conventions.body_axes."""
    left = (up[1] * forward[2] - up[2] * forward[1], up[2] * forward[0] - up[0] * forward[2],
            up[0] * forward[1] - up[1] * forward[0])
    return tuple(sum(a * b for a, b in zip(vector, axis)) for axis in (forward, left, up))


def judge_look(found):
    """[(name, "found" / "missing" / "different", detail)], and the wheel lines to print."""
    out, lines = [], []

    def check(name, right, label=None):
        kind, text = found.get(name, ("nil", "nil"))
        if kind == "nil":
            out.append((label or name, "missing", ""))
        elif kind == "error":
            out.append((label or name, "missing", text[:60]))
        else:
            out.append((label or name, "found" if right(kind, text) else "different", f"{kind} {text}"[:60]))

    def number(low=-math.inf, high=math.inf):
        return lambda kind, text: kind == "number" and low <= float(text) <= high

    for name in f"{CAR_FUNCTIONS} {GAME_FUNCTIONS}".split():
        check(name, lambda kind, text: kind == "function")
    check("obj:getPhysicsDt()", number(1e-4, 1e-2))
    check("veh:getJBeamFilename()", lambda kind, text: kind == "string" and text != "")
    rules = {"gearboxMode": lambda kind, text: text in ("arcade", "realistic"),
             "gearIndex": number(), "steering_input": number(-1.01, 1.01)}
    for name in ELECTRICS.split():
        check("electrics." + name, rules.get(name, lambda kind, text: True))

    def vector(name):
        kind, text = found.get(name, ("nil", ""))
        if kind != "string":
            raise ValueError(name)
        return tuple(map(float, text.split()))

    middle, seen = {}, set()
    kind, count = found.get("wheels", ("nil", "0"))
    for i in range(1, int(float(count)) + 1 if kind == "number" else 1):
        k = f"wheel {i} "
        name, one, two = (found.get(k + f, ("nil", "nil"))[1] for f in ("name", "node1", "node2"))
        seen.add(name)
        try:
            forward, up = vector("dir"), vector("up")
            a, b = vector(k + "end1"), vector(k + "end2")
            axle = parts([q - p for p, q in zip(a, b)], forward, up)
            middle[name] = parts([(p + q) / 2 for p, q in zip(a, b)], forward, up)
        except ValueError:
            out.append((f"wheel {name}", "missing", "its axle could not be read"))
            lines.append(f"wheel {name}: node1 {one}, node2 {two}, axle could not be read")
            continue
        sideways = abs(axle[1]) > 0.8 * math.hypot(*axle)  # the steering angle is read from this
        out.append((f"wheel {name}", "found" if sideways else "different",
                    "" if sideways else "its axle does not point sideways"))
        lines.append(f"wheel {name}: node1 {one}, node2 {two}, node2 - node1 = forward {axle[0]:+.3f}, "
                     f"left {axle[1]:+.3f}, up {axle[2]:+.3f} m")
    out += [(f"wheel {n}", "missing", "") for n in ("FL", "FR", "RL", "RR") if n not in seen]
    if {"FL", "FR", "RL"} <= set(middle):
        right = middle["FL"][1] > middle["FR"][1] and middle["FL"][0] > middle["RL"][0]
        out.append(("wheel FL at the front left", "found" if right else "different",
                    "" if right else "left / right or front / back is not what we assume"))
    return out, lines


def car_section(mcp):
    print("\nWhat the bridge needs from the game (looked up only, nothing is changed)")
    try:
        found, problem = look_up(mcp)
    except Exception as e:  # the rest of the output is still worth sending
        print(f"  SUMMARY: could not look ({e!r})"[:300])
        return
    if problem:
        kinds = ", ".join(f"{n} {found.get(n, ('nil',))[0]}" for n in GAME_FUNCTIONS.split())
        print(f"  game functions: {kinds}\n  SUMMARY: NOT CHECKED, {problem}")
        return
    results, wheels = judge_look(found)
    kinds = {}
    for name in f"{CAR_FUNCTIONS} {GAME_FUNCTIONS}".split():
        kinds.setdefault(found.get(name, ("nil",))[0], []).append(name)
    for kind, names in kinds.items():
        print(f"  type {kind}: {', '.join(names)}")
    value = lambda n: found.get(n, ("nil", "nil"))[1][:40]
    print(f"  obj:getPhysicsDt() = {value('obj:getPhysicsDt()')}, "
          f"veh:getJBeamFilename() = {value('veh:getJBeamFilename()')}")
    print("  electrics.values: " + ", ".join(f"{n}={value('electrics.' + n)}" for n in ELECTRICS.split()))
    for line in wheels[:8]:
        print("  " + line)
    print("\nSUMMARY")
    print(f"  FOUND: {sum(r[1] == 'found' for r in results)} of {len(results)}")
    for state in ("missing", "different"):
        names = [n + (f" ({d})" if d else "") for n, s, d in results if s == state]
        print(f"  {state.upper()}: {', '.join(names) or 'none'}")


def read_only(port):
    mcp, info = mcp_client.find_server(port)
    print("connected (read-only section)")
    ask("server", lambda: f"{info.get('serverInfo')} protocol {info.get('protocolVersion')} port {mcp.port}")
    ask("tools", lambda: ", ".join(t["name"] for t in mcp.rpc("tools/list")["tools"]))
    def short(value):  # one screen in all, so that it can be pasted
        return " ".join(str(value).split())[:240]

    def tool(name):
        r = mcp.rpc("tools/call", {"name": name, "arguments": {}})
        return short("".join(c.get("text", "") for c in r.get("content", [])))

    ask("run_lua schema", lambda: short(next(t.get("inputSchema") for t in mcp.rpc("tools/list")["tools"]
                                             if t["name"] == "run_lua")))
    ask("get_status", lambda: tool("get_status"))
    ask("get_simulation_state", lambda: tool("get_simulation_state"))
    ask("game version", lambda: mcp.run_lua("return tostring(beamng_versionb or beamng_version)"))
    ask("simulation state", lambda: mcp.run_lua(
        "return 'physicsRunning=' .. tostring(be.getPhysicsRunning and be:getPhysicsRunning()) .. "
        "' timeScale=' .. tostring(be.getSimulationTimeScale and be:getSimulationTimeScale()) .. "
        "' deterministic=' .. tostring(be.getPhysicsDeterministic and be:getPhysicsDeterministic())"))
    ask("player vehicle id", lambda: mcp.run_lua("return tostring(be:getPlayerVehicleID(0))"))
    ask("ping round trip", lambda: timed(lambda: mcp.rpc("ping")))
    ask("run_lua round trip", lambda: timed(lambda: mcp.run_lua("return 1")))
    ask("connection kept alive", lambda: mcp.kept_alive)
    ask("batch requests", lambda: len(mcp.post(
        [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in (1, 2)])) == 2)

    def origin():
        try:
            mcp.post({"jsonrpc": "2.0", "id": 1, "method": "ping"},
                     {"Origin": "http://example.invalid"})
        except mcp_client.McpError as e:
            return f"rejected ({e})"
        return "ACCEPTED: a web page in your browser may be able to reach it. Switch it off after use"

    ask("foreign Origin header", origin)
    print("  needs --drive: vehicle Lua while paused, input delay, whether physicsStep is synchronous, "
          "per-step latency, mass/CG")
    car_section(mcp)
    mcp.close()


def drive(port, max_speed=30.0):
    global mcp_backend, bridge_core
    import mcp_backend
    import bridge_core
    made = []

    class Args:
        pass

    Args.port = port
    Args.max_speed = max_speed  # km/h, held by the vehicle itself

    def open_bridge():
        b = mcp_backend.open_bridge(Args)
        made.append(b)
        b.close_later, b.close = b.close, lambda: None  # keep it for the extra questions
        return b

    try:  # covers the seven checks too: Ctrl+C anywhere must reach close_later()
        results = bridge_core.probe(open_bridge)
        if not made or made[0].vid is None:
            return results
        b = made[0]
        print("\nANSWERS")
        ask("physics tick", lambda: f"{b.tick} s")
        ask("vehicle Lua needed flush steps while paused", lambda: b.flush_steps)
        ask("input delay in ticks (0 = same step)", lambda: b.input_delay_ticks)
        ask("graphics steps run while paused (else input.updateGFX is called by hand)",
            lambda: b.gfx_when_paused)

        def takes_effect():
            b.send(0.0, 0.0)
            b.step(0.5)
            b.send(0.0, 1.0)
            b.step(b.tick)  # one tick: has the input reached the car's electrics?
            got = b._collect(extra="function() return electrics.values.throttle_input end")
            return f"throttle_input after one tick = {got['r'].get('extra')} (1 = in time)"

        ask("input reaches the car within the same step", takes_effect)

        def synchronous():
            b.send(0.0, 0.6)
            b.step(1.0)
            b.send(0.0, 0.0)  # nothing can change a pedal inside the raw call below, so let go first
            b.step(b.tick)
            moved = float(b._ge(
                "be:setPhysicsRunning(false) local a = veh:getPosition() local x, y = a.x, a.y\n"
                f"be:physicsStep({max(1, round(0.05 / b.tick))}) local c = veh:getPosition()\n"
                "return tostring(math.sqrt((c.x - x)^2 + (c.y - y)^2))"))
            b._store(b._collect())  # we stepped behind the bridge's back: resync its tick count
            return f"{moved > 0.01} (car moved {moved:.3f} m inside the call)"

        ask("be:physicsStep is synchronous", synchronous)

        def step_latency():
            b._sample = None
            return timed(lambda: (b.send(0.0, 0.0), b.step(0.05), b.read_state()))

        ask("one control step (send, step 0.05, read)", step_latency)
        ask("mass and CG offset", lambda: f"{b.mass_properties()['total_mass']:.0f} kg, {b.offset}")
        ask("electrics", lambda: {k: b.sample().get(k) for k in ("gear", "steering_input", "assists")})

        def delays():
            out = b.measure_delays()
            lines = [f"\n      {k}: median {v['median']} min {v['min']} max {v['max']} s "
                     f"({v['n']} steps)" + (" VARIABLE" if v["n"] and v["max"] - v["min"] > 0.01 else "")
                     for k, v in out.items()]
            added = out["steering_input"]["max"]
            start, most = out["steer"]["median"], out["steer_90"]["median"]
            if added is None or start is None:
                lines.append("\n      TOTAL: could not be measured. Do NOT assume it is small.")
            else:
                lines.append(f"\n      backend and input route add up to {added:.3f} s; "
                             + ("MORE THAN ONE 50 ms STEP: tell Lin before anyone drives"
                                if added > 0.05 else "within one 50 ms step"))
                lines.append(f"\n      TOTAL steering: wheels start {start:.3f} s after the command, "
                             f"90 % there at {most:.3f} s (car's own steering travel: {most - start:.3f} s)")
            return "".join(lines)

        ask("input delay measured from the car's response", delays)

        def heading():
            before = bridge_core.cv.heading(b.start["dir"])
            try:
                b.reset()
            except mcp_backend.NotAtStart as e:
                results["start"] = ("FAIL", str(e))  # for the exit code
                return f"FAIL, {e}"
            return f"start {before:.2f} rad, after reset {b.read_state()['psi']:.2f} rad"

        ask("reset keeps the heading", heading)
    finally:
        for bridge in made:
            bridge.close_later()
    return results


def main(argv=None):
    try:
        return run(argv)
    except (KeyboardInterrupt, EOFError):
        print("Stopped by you.")
        return 130


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=mcp_client.PORT)
    ap.add_argument("--drive", action="store_true", help="the car WILL move")
    ap.add_argument("--max-speed", type=float, default=30.0, help="--drive: km/h (default 30)")
    a = ap.parse_args(argv)
    if not (math.isfinite(a.max_speed) and a.max_speed > 0):
        ap.error("--max-speed must be a positive number")
    warnings.simplefilter("default")
    try:
        read_only(a.port)
    except mcp_client.McpError as e:
        print(f"FAIL  {e}")
        return 1
    if not a.drive:
        return 0
    results = drive(a.port, a.max_speed)
    return 0 if all(r[0] != "FAIL" for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
