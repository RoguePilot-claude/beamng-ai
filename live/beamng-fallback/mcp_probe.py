"""Run this first. Without --drive it only reads; with --drive the car moves.

    python mcp_probe.py              connect, list tools, versions, latency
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


def read_only(port):
    mcp, info = mcp_client.find_server(port)
    print("connected (read-only section)")
    ask("server", lambda: f"{info.get('serverInfo')} protocol {info.get('protocolVersion')} port {mcp.port}")
    ask("tools", lambda: ", ".join(t["name"] for t in mcp.rpc("tools/list")["tools"]))
    def tool(name):
        r = mcp.rpc("tools/call", {"name": name, "arguments": {}})
        return "".join(c.get("text", "") for c in r.get("content", []))[:600]

    ask("run_lua schema", lambda: next(t.get("inputSchema") for t in mcp.rpc("tools/list")["tools"]
                                       if t["name"] == "run_lua"))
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
    mcp.close()
    print("\nNOT answered here (needs a car and --drive): vehicle Lua while paused, input delay, "
          "whether physicsStep is synchronous, physics tick, per-step latency, mass/CG, electrics.")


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
