"""Fake BeamNG MCP server: runs the backend's REAL Lua (via lupa) in two stub VMs.

Copies the asynchronous behaviour: vehicle commands and vehicle-to-GE replies are
queued and run on a later "frame", never inside the call that made them. The
options reproduce the behaviours nobody knows yet. Not a model of the game.
"""

import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import lupa

PRELUDE = r"""
local V = {}
V.__index = V
function vec3(x, y, z) return setmetatable({x = x, y = y, z = z}, V) end
V.__add = function(a, b) return vec3(a.x + b.x, a.y + b.y, a.z + b.z) end
V.__sub = function(a, b) return vec3(a.x - b.x, a.y - b.y, a.z - b.z) end
V.__mul = function(a, k) return vec3(a.x * k, a.y * k, a.z * k) end
V.__unm = function(a) return vec3(-a.x, -a.y, -a.z) end
"""

GE_STUBS = r"""
local py = ...
local veh = {partConfig = "vehicles/fake/rwd.pc"}
function veh:getID() return 7 end
function veh:getJBeamFilename() return "fake" end
function veh:getPosition() return vec3(py.pos()) end
function veh:getVelocity() return vec3(py.vel()) end
function veh:getDirectionVector() return vec3(py.dir()) end
function veh:getDirectionVectorUp() return vec3(0, 0, 1) end
function veh:queueLuaCommand(code) py.to_vehicle(code) end
function getObjectByID(id) if id == 7 and not py.gone then return veh end end
be = {}
function be:getPlayerVehicleID() return 7 end
function be:setPhysicsRunning(v) py.set_running(v) end
function be:physicsStep(n) py.step(n) end
function be:setSimulationTimeScale(s) py.set_scale(s) end
function be:getEnabled() return py.enabled end
spawn = {safeTeleport = function(_, p, q) py.teleport(p.x, p.y, p.z, q.x, q.y) end}
function quatFromDir(d) return {x = d.x, y = d.y} end
local function road()
  local r = {}
  local function at(radius, i) local a = 2 * math.pi * i / 72 return vec3(radius * math.cos(a), radius * math.sin(a), 0) end
  function r:getEdgeCount() return 73 end
  function r:getLeftEdgePosition(i) return at(46, i) end
  function r:getMiddleEdgePosition(i) return at(50, i) end
  function r:getRightEdgePosition(i) return at(54, i) end
  return r
end
scenetree = {findClassObjects = function() return {"ring"} end, findObject = road}
"""

VE_STUBS = r"""
local py = ...
obj = {}
function obj:getVelocityXYZ() return py.vel() end
function obj:getPosition() return vec3(py.pos()) end
function obj:queueGameEngineLua(code) py.to_ge(code) end
function obj:getNodePosition(i) return vec3(py.node(i)) end
function obj:getNodeMass() return 750 end
function obj:getPhysicsDt() return py.tick end
function obj:getDirectionVector() return vec3(py.dir()) end
function obj:getDirectionVectorUp() return vec3(0, 0, 1) end
function enablePhysicsStepHook() py.enable_hook() end
v = {data = {nodes = {{cid = 1}, {cid = 2}}}}
input = {event = function(name, value, filter) py.input(name, value) end,
  updateGFX = function() py.consume() end}
electrics = {values = setmetatable({}, {__index = function(_, k) return py.electric(k) end})}
controller = {mainController = {
  setGearboxMode = function(m) py.gearbox(m) end,
  shiftToGearIndex = function(i) py.shift(i) end}}
wheels = {wheels = {
  {name = "FL", node1 = 11, node2 = 12}, {name = "FR", node1 = 21, node2 = 22},
  {name = "RL", node1 = 31, node2 = 32}, {name = "RR", node1 = 41, node2 = 42}}}
function onPhysicsStep(dt) end
function onGraphicsStep(dt) input.updateGFX(dt) end
"""

WHEELS = {1: (1.4, 0.8), 2: (1.4, -0.8), 3: (-1.4, 0.8), 4: (-1.4, -0.8)}


class FakeGame:
    def __init__(self, tick=0.005, fps=1000, queue_when_paused=True, sync_step=None,
                 gfx_when_paused=True, keep_alive=True, input_lag=0, hooks_fire=True,
                 reply_delay=0.0, frame_ticks=4):
        # sync_step None: like the real game (0.41), physicsStep(n) runs n FRAMES later on, and a
        # new call replaces them. True / False: n ticks, inside the call / later.
        self.frame_ticks, self.scale = frame_ticks, 1.0  # ticks per stepped frame at full speed
        self.enabled = True  # False while a menu is open
        self.tick, self.frame = tick, 1.0 / fps
        self.queue_when_paused, self.sync_step = queue_when_paused, sync_step
        self.gfx_when_paused = gfx_when_paused
        self.input_lag, self.hooks_fire = input_lag, hooks_fire
        self.delayed, self.count = [], 0
        self.reply_delay = reply_delay  # each reply is up to this many s late
        self.staged = {}  # input.event values waiting for a graphics step
        self.hooked = False  # physics-step callback enabled?
        self.x = self.y = self.psi = self.v = 0.0
        self.inp = dict(steering=0.0, throttle=0.0, brake=0.0, parkingbrake=0.0)
        self.gear = 1
        self.running = True
        self.gone = False  # level reloaded or back in the menu
        self.todo = 0  # physics ticks still owed
        self.veh_queue, self.ge_queue = [], []
        self.lock = threading.RLock()
        self.stop = False
        self.ge, self.ve = self._vm(GE_STUBS), self._vm(VE_STUBS)

        game = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1" if keep_alive else "HTTP/1.0"
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                time.sleep(game.frame / 20)
                with game.lock:
                    batch = isinstance(body, list)
                    out = [game.rpc(m) for m in (body if batch else [body]) if "id" in m]
                data = json.dumps(out if batch else out[0]).encode() if out else b""
                time.sleep(random.uniform(0, game.reply_delay))
                self.send_response(200 if out else 202)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send_response(405)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, args=(0.05,), daemon=True).start()
        threading.Thread(target=self._frames, daemon=True).start()

    def close(self):
        self.stop = True
        self.http.shutdown()
        self.http.server_close()

    # ---- Lua ---------------------------------------------------------------
    def _vm(self, stubs):
        lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        lua.execute(PRELUDE)
        g = lua.globals()

        def plain(o):
            if lupa.lua_type(o) != "table":
                return o
            d = {k: plain(v) for k, v in o.items()}
            if d and all(isinstance(k, int) for k in d):
                return [d[k] for k in sorted(d)]
            return d

        g.jsonEncode = lambda o: json.dumps(plain(o))
        lua.execute(stubs, self)
        return lua

    def rpc(self, m):
        reply = {"jsonrpc": "2.0", "id": m["id"]}
        method = m["method"]
        if method == "initialize":
            reply["result"] = {"protocolVersion": m["params"]["protocolVersion"],
                               "serverInfo": {"name": "beamng-game", "version": "1.0.0"}}
        elif method == "ping":
            reply["result"] = {}
        elif method == "tools/list":
            reply["result"] = {"tools": [{"name": "run_lua"}, {"name": "get_status"}]}
        elif method == "tools/call" and m["params"]["name"] == "run_lua":
            try:
                out = self.ge.execute(m["params"]["arguments"]["code"])
                reply["result"] = {"content": [{"type": "text", "text": "nil" if out is None else str(out)}]}
            except lupa.LuaError as e:
                reply["result"] = {"isError": True, "content": [{"type": "text", "text": f"error: {e}"}]}
        else:
            reply["error"] = {"code": -32602, "message": "unknown tool"}
        return reply

    def _run_vehicle_queue(self):
        queue, self.veh_queue = self.veh_queue, []
        for code in queue:
            self.ve.execute(code)

    def _frames(self):
        while not self.stop:
            time.sleep(self.frame)
            with self.lock:
                if self.running or self.queue_when_paused:
                    self._run_vehicle_queue()
                if self.running or self.gfx_when_paused:
                    self.ve.globals().onGraphicsStep(self.frame)
                if self.running:
                    self._ticks(max(1, round(self.frame / self.tick)))
                elif self.todo and self.sync_step is None:
                    self.todo -= 1
                    if self.enabled:
                        self._ticks(max(1, round(self.frame_ticks * self.scale)))
                elif self.todo:
                    n, self.todo = min(self.todo, 7), self.todo - min(self.todo, 7)
                    self._ticks(n)
                queue, self.ge_queue = self.ge_queue, []
                for code in queue:
                    self.ge.execute(code)

    def _ticks(self, n):
        hook = self.ve.globals().onPhysicsStep
        for _ in range(n):
            self._due()
            i, dt = self.inp, self.tick
            a = 4 * i["throttle"] - 9 * max(i["brake"], i["parkingbrake"]) - 0.0015 * self.v ** 2
            self.v = max(0.0, self.v + a * dt)
            self.psi += self.v * math.tan(-0.6 * i["steering"]) / 2.8 * dt
            self.x += self.v * math.cos(self.psi) * dt
            self.y += self.v * math.sin(self.psi) * dt
            self.count += 1
            if self.hooked and self.hooks_fire:
                hook(dt)

    # ---- called from the stubs ---------------------------------------------
    def to_vehicle(self, code):
        self.veh_queue.append(code)

    def to_ge(self, code):
        self.ge_queue.append(code)

    def set_running(self, value):
        self.running = bool(value)

    def menu(self, is_open):
        """Like the real pause menu: steps give nothing, and closing it sets full speed."""
        with self.lock:
            self.enabled, self.scale = not is_open, 0.0 if is_open else 1.0

    def set_scale(self, value):
        self.scale = value

    def step(self, n):
        # with queue_when_paused False, queued vehicle Lua runs as a step begins
        if not self.queue_when_paused:
            self._run_vehicle_queue()
        if self.sync_step is None:
            self.todo = int(n)
        elif self.sync_step:
            self._ticks(int(n))
        else:
            self.todo += int(n)

    def pos(self):
        return self.x, self.y, 0.2

    def dir(self):
        return math.cos(self.psi), math.sin(self.psi), 0.0

    def vel(self):
        return self.v * math.cos(self.psi), self.v * math.sin(self.psi), 0.0

    def teleport(self, x, y, z, qx, qy):
        self.x, self.y, self.v = x, y, 0.0
        self.hooked = False  # a reset switches the physics callback off again
        self.psi = math.atan2(qy, qx)

    def input(self, name, value):
        self.staged[name] = value

    def consume(self):
        if self.staged:  # input_lag: physics ticks before the car sees them
            self.delayed.append((self.count + self.input_lag, self.staged))
            self.staged = {}
        self._due()

    def _due(self):
        while self.delayed and self.delayed[0][0] <= self.count:
            self.inp.update(self.delayed.pop(0)[1])

    def enable_hook(self):
        self.hooked = True

    def shift(self, index):
        self.gear = index

    def gearbox(self, mode):
        self.mode = mode

    def electric(self, key):
        return {"gear": "D" if self.gear == 2 else "N",
                "steering_input": self.inp["steering"], "throttle_input": self.inp["throttle"],
                "abs": 1}.get(key)

    def node(self, i):
        if i < 10:  # the two mass nodes: their mean is the CG, relative to the car
            return 0.2 * math.cos(self.psi), 0.2 * math.sin(self.psi), 0.3
        wheel, end = divmod(i, 10)
        forward, left = WHEELS[wheel]
        heading = self.psi - (0.6 * self.inp["steering"] if wheel <= 2 else 0.0)
        c, s = math.cos(self.psi), math.sin(self.psi)
        half = -0.1 if end == 1 else 0.1
        return (forward * c - left * s - half * math.sin(heading),
                forward * s + left * c + half * math.cos(heading), 0.0)
