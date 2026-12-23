"""Wait for a parked car with room, then run mcp_backend.py calibrate unchanged. STOP_DRIVE or 75 min acts like Ctrl+C."""
import _thread, json, os, runpy, sys, threading, time
here = os.path.dirname(os.path.abspath(__file__)); stop = os.path.join(here, "STOP_DRIVE")
sys.path.insert(0, os.path.abspath("beamng-fallback"))
import mcp_client
ROOM = """local veh=getObjectByID(be:getPlayerVehicleID(0)) local c=veh:getPosition() local bad=0
for _,r in ipairs({100,200,300,372,400}) do for i=0,71 do local a=i*math.pi/36
 local z=be:getSurfaceHeightBelow(vec3(c.x+r*math.cos(a),c.y+r*math.sin(a),c.z+50)) if math.abs(z-(c.z-0.2))>0.5 then bad=bad+1 end end end
for i=0,359 do local a=math.rad(i) if castRayStatic(vec3(c.x,c.y,c.z+0.3),vec3(math.cos(a),math.sin(a),0),400)<399 then bad=bad+1 end end
return tostring(bad)"""
end, still, last = time.time() + 1200, None, None
while True:
    if os.path.exists(stop) or time.time() > end: sys.exit(f"NOT STARTED: the car was never parked and ready. Last seen: {last}")
    try:
        m, _ = mcp_client.find_server()
        s = json.loads("".join(c.get("text", "") for c in m.rpc("tools/call", {"name": "get_status", "arguments": {}})["content"]))
        v = s["vehicle"]; last = (v["jbeam"], v["configKey"], "running" if s["sim"]["physicsRunning"] else "paused", round(v["speed"], 1), v["pos"])
        ok = (v["jbeam"], v["configKey"]) == ("etk800", "844_150_A") and s["sim"]["physicsRunning"] and s["vehicleCount"] == 1 and v["speed"] < 0.1
        still = (still or time.time()) if ok else None
        if still and time.time() - still > 20:
            bad = m.run_lua(ROOM); m.close()
            if bad != "0": sys.exit(f"NOT STARTED: {bad} spots within 400 m are not flat and clear. {last}")
            break
        m.close()
    except (OSError, KeyError, ValueError, mcp_client.McpError) as e: still, last = None, repr(e)
    time.sleep(3)
print("STARTING", time.strftime("%H:%M:%S"), last, flush=True)
def watch():
    t = time.monotonic() + 15 * 60
    while time.monotonic() < t and not os.path.exists(stop): time.sleep(0.5)
    print("STOP SWITCH: same signal as Ctrl+C", flush=True); _thread.interrupt_main()
threading.Thread(target=watch, daemon=True).start()
sys.path.insert(0, os.path.abspath("beamng-bridge"))
import csv, math, bridge_core as bc
EXTRA = """function() local e,o=electrics.values,{} o.rpm=e.rpm o.gear=e.gear
 local g,m,c=powertrain.getDevice('gearbox'),powertrain.getDevice('mainEngine'),powertrain.getDevice('torqueConverter')
 o.gear_index,o.gear_ratio,o.gear_in_rpm=g.gearIndex,g.gearRatio,g.inputAV*9.549297
 o.engine_throttle,o.engine_torque,o.lockup=m.throttle,m.combustionTorque,e.lockupClutchRatio
 o.aggression=controller.mainController.drivingAggression
 o.esc_active,o.tcs_active,o.abs_active=tostring(e.escActive),tostring(e.tcsActive),tostring(e.absActive)
 for _,w in pairs(wheels.wheels) do o['w_'..w.name]=w.angularVelocity*w.wheelDir o['fz_'..w.name]=w.downForce end return o end"""
KEYS = ["rpm","gear","gear_index","gear_ratio","gear_in_rpm","engine_throttle","engine_torque","lockup","aggression","esc_active","tcs_active","abs_active"]+[a+w for a in ("w_","fz_") for w in ("FL","FR","RL","RR")]
def check(bridge, out, max_speed=None, max_distance=None):
    ask, read = bridge._report_request, bridge.read_state
    bridge._report_request = lambda extra="nil": ask(EXTRA if extra == "nil" else extra)
    def state():
        x = (bridge._report or {}).get("extra") or {}; s = read(); s.update({k: x.get(k, "") for k in KEYS}); return s
    bridge.read_state = state
    bridge.max_speed, bridge.max_distance = max_speed, max_distance + 5.0
    base = list(bc.CSV_FIELDS)
    with open(out, "w", newline="") as f:
        bc.CSV_FIELDS[:] = base + KEYS
        w = csv.DictWriter(f, bc.CSV_FIELDS); w.writeheader()
        rec = bc.Recorder(bridge, w); rec.max_speed, rec.max_distance = max_speed, max_distance
        stop = lambda: rec.drive(bc.until_stop_or_spin((0.0, -0.6)), 30)
        def go(name, v): rec.new_run(name); rec.drive(bc.straight_to(rec.capped(v / 3.6)), 60)
        go("slalom", 50); rec.drive(lambda s, t: (0.2 * math.sin(2 * math.pi * t / 3), bc.hold_speed(50 / 3.6, s["vx"])), 12); stop()
        go("lane_change", 70)
        for a, sec in ((0.0, 1), (0.1, .8), (-0.1, .8), (0.0, 1.5), (-0.1, .8), (0.1, .8), (0.0, 1)):
            rec.drive(lambda s, t: (a, bc.hold_speed(70 / 3.6, s["vx"])), sec)
        stop()
        go("part_throttle_corner", 35); rec.drive(lambda s, t: (0.2, 0.35), 6); rec.drive(lambda s, t: (0.12, 0.6), 3); stop()
        go("accel_brake", 78); rec.drive(lambda s, t: None if s["vx"] < 0.5 else (0.0, -0.8), 20)
        rec.new_run("throttle_steps")
        for q, sec in ((0.3, 5), (0.7, 3), (0.0, 2), (0.5, 3), (-0.3, 1.5), (0.9, 2)): rec.drive(lambda s, t: (0.0, q), sec)
        stop()
        go("corner_lift_brake", 55)
        for a, q, sec in ((-0.15, 0.3, 2), (-0.15, 0.0, 2), (-0.15, -0.3, 1), (0.18, 0.4, 3)): rec.drive(lambda s, t: (a, q), sec)
        stop()
    bridge.send(0.0, -1.0)
    print("CUTS", rec.cuts)
bc.calibrate = check
sys.argv = ["mcp_backend.py", "calibrate", "--out", "check2.csv"]
runpy.run_path(os.path.join("beamng-fallback", "mcp_backend.py"), run_name="__main__")
