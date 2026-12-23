"""The game for one test case: the ORIGINAL fake server (fake_mcp_server.py, byte-identical),
extended from outside, behind a proxy that injects server faults. Ground truth is read from here."""
import http.client
import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fake_mcp_server as F

VE_BASE, GE_BASE = F.VE_STUBS, F.GE_STUBS
NAN = float("nan")


def stubs(missing, callbacks):
    ve = VE_BASE + "\nfunction obj:getPosition() return vec3(py.pos()) end\n"  # real game has it
    if callbacks:
        ve += "function onVehicleReset() end\nfunction onReset() end\n"
    if missing:
        name, how = missing
        err = "function() error('bench: broken') end"
        ve += {"getPosition": "obj.getPosition = ", "velocity": "obj.getVelocityXYZ = ",
               "hook": "enablePhysicsStepHook = "}[name] + ("nil" if how == "missing" else err) + "\n"
    ge = GE_BASE + "\nfunction be:physicsStep(n) if py.nostep() then error('bench: no physicsStep') end py.step(n) end\n"
    return ve, ge


class Game(F.FakeGame):
    def __init__(self, missing=None, callbacks=True, realtime=False, slope=0.0, hooks_fire=True):
        F.VE_STUBS, F.GE_STUBS = stubs(missing, callbacks)
        self.callbacks, self.rt, self.slope = callbacks, realtime, slope
        self.sim = self.dist = self.vmax = 0.0
        self.moved_at = None          # sim time of first v > 1
        self.bad_inputs, self.lua_errors = [], []
        self.full_brake_events = []   # sim times when brake/parking brake was slammed on in motion
        self.nan_vel = self.nan_pos = False
        self.mode, self.report_mode = "arcade", False   # the player's own gearbox mode
        self.restores, self.on_restore = [], None      # (running, brake, v) each time the player's mode comes back
        self.ignore_unpause, self.record = False, None
        self.trail, self.resets_seen = None, 0
        self.seg_max, self.start_xy = 0.0, (0.0, 0.0)  # farthest from where the run began
        super().__init__(fps=200, hooks_fire=hooks_fire)

    def electric(self, key):
        if key == "gearboxMode" and self.report_mode:
            return self.mode
        return super().electric(key)

    def nostep(self):
        return self.rt

    def vel(self):
        return (NAN, NAN, NAN) if self.nan_vel else super().vel()

    def pos(self):
        return (NAN, NAN, NAN) if self.nan_pos else super().pos()

    def input(self, name, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = NAN
        lo = -1.0 if name == "steering" else 0.0
        if not (math.isfinite(v) and lo - 1e-9 <= v <= 1 + 1e-9):
            self.bad_inputs.append((name, str(value)))
            v = 0.0 if not math.isfinite(v) else max(lo, min(1.0, v))
        if name in ("brake", "parkingbrake") and v >= 0.99 and self.inp.get(name, 0) < 0.99 and self.v > 2:
            self.full_brake_events.append(round(self.sim, 2))
        super().input(name, v)

    def gearbox(self, mode):
        if mode == "arcade" and self.mode != "arcade":
            self.restores.append((self.running, round(max(self.inp["brake"], self.inp["parkingbrake"]), 2), round(self.v, 2)))
            if self.on_restore:
                self.on_restore()
        super().gearbox(mode)

    def set_running(self, value):
        if not (value and self.ignore_unpause):
            super().set_running(value)

    def break_vehicle(self, what):
        """A game function starts failing now, mid-drive."""
        code = {"velocity error": "obj.getVelocityXYZ = function() error('bench: broken') end",
                "velocity NaN": "obj.getVelocityXYZ = function() return 0/0, 0/0, 0/0 end",
                "position error": "obj.getPosition = function() error('bench: broken') end",
                "position NaN": "obj.getPosition = function() return vec3(0/0, 0/0, 0/0) end",
                "jsonEncode error": "jsonEncode = function() error('bench: broken') end",
                "electrics.values missing": "electrics.values = nil"}[what]
        with self.lock:
            self.ve.execute(code)

    def teleport(self, x, y, z, qx, qy):
        super().teleport(x, y, z, qx, qy)
        self.start_xy = (self.x, self.y)
        self.resets_seen += 1
        self._callbacks()

    def _callbacks(self):
        if self.callbacks:
            self.veh_queue.append("if onVehicleReset then onVehicleReset(false) end "
                                  "if onReset then onReset() end")

    def press_r(self, offset):
        """The player resets the car in the game, `offset` metres away."""
        with self.lock:
            self.x += offset * math.cos(self.psi + 2.0)
            self.y += offset * math.sin(self.psi + 2.0)
            self.v, self.hooked = 0.0, False
            self._callbacks()

    def _lua(self, fn, *a):
        try:
            fn(*a)
        except Exception as e:   # the real game logs a Lua error and carries on
            if len(self.lua_errors) < 20:
                self.lua_errors.append(str(e)[:200])

    def _run_vehicle_queue(self):
        queue, self.veh_queue = self.veh_queue, []
        for code in queue:
            self._lua(self.ve.execute, code)

    def _frames(self):
        while not self.stop:
            time.sleep(self.frame)
            with self.lock:
                if self.running or self.queue_when_paused:
                    self._run_vehicle_queue()
                if self.running or self.gfx_when_paused:
                    self._lua(lambda: self.ve.globals().onGraphicsStep(self.frame))
                if self.running:
                    now = time.monotonic()      # run at wall-clock speed, also on a loaded PC
                    n = min(100, int((now - getattr(self, "_wall", now)) / self.tick))
                    self._wall = now if n >= 100 or not hasattr(self, "_wall") else self._wall + n * self.tick
                    self._ticks(n)
                else:
                    self._wall = time.monotonic()
                    if self.todo:
                        n, self.todo = min(self.todo, 7), self.todo - min(self.todo, 7)
                        self._ticks(n)
                queue, self.ge_queue = self.ge_queue, []
                for code in queue:
                    self._lua(self.ge.execute, code)

    def _ticks(self, n):
        for _ in range(n):
            self._due()
            i, dt = self.inp, self.tick
            a = 4 * i["throttle"] - 9 * max(i["brake"], i["parkingbrake"]) - 0.0015 * self.v ** 2 + self.slope
            self.v = max(0.0, self.v + a * dt)
            self.psi += self.v * math.tan(-0.6 * i["steering"]) / 2.8 * dt
            self.x += self.v * math.cos(self.psi) * dt
            self.y += self.v * math.sin(self.psi) * dt
            self.count += 1
            self.sim += dt
            self.dist += self.v * dt
            self.seg_max = max(self.seg_max, math.dist(self.start_xy, (self.x, self.y)))
            if self.record is not None:
                self.record.append((i["throttle"], max(i["brake"], i["parkingbrake"]), self.v))
            if self.trail is not None:     # where the reference node was, and what was applied there
                self.trail.append((self.resets_seen, self.x + 0.2 * math.cos(self.psi), self.y + 0.2 * math.sin(self.psi),
                                   i["throttle"], i["brake"]))
            self.vmax = max(self.vmax, self.v)
            if self.moved_at is None and self.v > 1:
                self.moved_at = self.sim
            if self.hooked and self.hooks_fire:
                self._lua(lambda: self.ve.globals().onPhysicsStep(dt))

    def snap(self):
        with self.lock:
            return dict(v=self.v, sim=self.sim, dist=self.dist, running=self.running, count=self.count,
                        throttle=self.inp["throttle"], brake=self.inp["brake"], pb=self.inp["parkingbrake"],
                        steering=self.inp["steering"], x=self.x, y=self.y, moved=self.moved_at is not None)


class Proxy:
    """Sits between the program and the game. fault(kind) changes what happens to later requests."""

    def __init__(self, game, late=0.0, late_random=False, seed=0):
        self.kind, self.until = None, 0.0
        self.late, self.late_random, self.rng = late, late_random, random.Random(seed)
        self.requests = 0
        self.hold_step = None        # set to an Event: the next step request waits in the pipe
        self.held, self.release, self.forwarded = threading.Event(), threading.Event(), threading.Event()
        proxy = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, *a):
                pass

            def reply(self, code, data):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply(405, b"")

            def do_POST(self):
                try:
                    body = self.rfile.read(int(self.headers["Content-Length"]))
                    proxy.requests += 1
                    kind = proxy.kind
                    if kind == "die":
                        self.close_connection = True
                        return
                    if kind == "garbage":
                        return self.reply(200, b"}{ garbage \xff")
                    if kind == "error":
                        m = json.loads(body)
                        return self.reply(200, json.dumps({"jsonrpc": "2.0", "id": m.get("id"),
                                          "error": {"code": -32000, "message": "bench error"}}).encode())
                    if kind == "hang":
                        time.sleep(max(0.0, proxy.until - time.monotonic()))
                    mine = False
                    if proxy.hold_step and b"physicsStep(" in body and not proxy.held.is_set():
                        mine = True
                        proxy.held.set()
                        proxy.release.wait(60)
                    c = getattr(self, "up", None)
                    if c is None:
                        c = self.up = http.client.HTTPConnection("127.0.0.1", game.port, timeout=60)
                    c.request("POST", "/mcp", body, {"Content-Type": "application/json"})
                    r = c.getresponse()
                    data = r.read()
                    if mine:
                        proxy.forwarded.set()
                    if proxy.late:
                        time.sleep(proxy.rng.uniform(0, proxy.late) if proxy.late_random else proxy.late)
                    self.reply(r.status, data)
                except (OSError, http.client.HTTPException, ValueError):
                    self.close_connection = True

        class S(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *a):
                pass

        self.http = S(("127.0.0.1", 0), H)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, args=(0.05,), daemon=True).start()

    def fault(self, kind, seconds=0.0):
        self.until = time.monotonic() + seconds
        self.kind = kind
        if kind == "hang":
            threading.Timer(seconds, lambda: setattr(self, "kind", None)).start()
