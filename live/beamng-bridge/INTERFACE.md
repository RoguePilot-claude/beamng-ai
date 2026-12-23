# Bridge interface

`bridge_core.py` (numpy only) holds all the logic. A backend subclasses `bridge_core.BaseBridge`
and implements primitives. Consumers (drive.py, calibration, export) use only the public side.

## Conventions

World: metres, Z up, right-handed. `psi` anticlockwise from +x. **Left is positive** for vy, steer,
delta and r (anticlockwise). Times are simulation seconds. The only place the game's own steering sign
appears is the primitives (`apply(steering=)`, `steering_input`); the core measures and converts it.

## Public side (inherited, do not override)

| Call | Meaning |
|---|---|
| `read_state()` | dict: x, y (m, at CG), z, psi (rad), vx, vy (m/s), r (rad/s), delta (rad), time (s), ax, ay (m/s^2). Repeated calls without advancing return the same sample. |
| `send(steer, pedal)` | both clipped to [-1, 1]; steer +1 full left; pedal >0 throttle, <0 brake. Takes effect on the next advance. |
| `step(dt=0.05)` | advance dt seconds |
| `reset()` | car stationary at the start, in Drive, zero command, history cleared |
| `park()` | at standstill only: parking brake on, pedals zero, advances one step; the next `send` releases it |
| `export_track(ids, path, name=None, reverse=False)` | track JSON |
| `metadata()` | dict written to `<csv>.meta.json` |
| `close()` | disconnect; the game keeps running |

Attributes to read: `steer`, `pedal`, `last`, `deterministic`, `delta_source` ("measured"/"estimated"),
`arcade`, `model`, `config`.

`bridge_core.prepare(bridge)` readies a bridge whose car is spawned (stepping, Drive, steering sign, CG).

## Primitives (a backend implements these)

| Method | Returns / does |
|---|---|
| `spawn_car()` | flat map + one stock RWD car. `("PASS" or "UNKNOWN", text)`; sets `model`, `config`. Raise on failure. |
| `start_stepping()` | True if paused and `advance` steps physics; False = real time, left running |
| `advance(dt)` | block for dt s of sim time (sleep if real time) |
| `sample()` | `{"time", "pos", "dir" (forward unit), "up" (unit), "vel" (world m/s), "gear" ("D", "N", ...; "" unknown), "steering_input" (game sign, or None), "assists" {"abs","esc","tcs"}}` |
| `apply(**inputs)` | any of `steering` [-1,1] game sign, `throttle`, `brake`, `parkingbrake` [0,1], `gear` int; omitted = unchanged |
| `set_shift_mode(mode)` | `"realistic_automatic"` or `"arcade"` |
| `wheel_data()` | `{"FL","FR","RL","RR": {"axle": world vector between axle ends, "mid": hub relative to vehicle origin, world axes}}` |
| `cg_world()` | CG (x, y, z) in world coordinates |
| `mass_properties()` | optional; dict with `total_mass` or `mass` |
| `teleport_to_start()` | car stationary and undamaged at the start pose |
| `check_start()` | optional; `reset()` calls it 2 s after the teleport. Raise if the car is not at its start pose |
| `road_network()` | `{id: {"edges": [{"left", "middle", "right": (x, y, z)}]}}` |
| `describe()` | optional one-line text for probe check 1 |
| `close()` | disconnect |

**Call order.** The core does `apply`, then `advance`, then `sample`. A backend may hold inputs until
`advance` sends them. `sample` may be called with no `advance` between, and may return the same time.

**Errors.** Raise; never return made-up or stale-by-more-than-one-step data. Every blocking call must
time out and raise rather than hang. The core tolerates failures only from `wheel_data` (delta becomes
an estimate), `cg_world` (reference node is used) and `mass_properties`, each with a warning or a note in
the metadata. A failed `start_stepping` should return False.

## Backend module

    add_arguments(argparse_parser)     # its own CLI options
    open_bridge(args) -> BaseBridge    # connected, nothing spawned

    python bridge_core.py --backend MODULE probe|calibrate|roads|export

## Conformance

    from bridge_contract import BridgeContract
    class TestMine(BridgeContract):
        def make_bridge(self):
            return MyBridge(my_fake_game)

`fake_car.FakeBridge` is the reference. Passing shows the backend fits this interface, not that the
real game behaves like its fake.
