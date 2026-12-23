# beamng-fallback: Steam BeamNG.drive through its built-in MCP server

**SWITCH THE MCP SERVER OFF AFTER USE:** Options > Advanced > General > "Enable MCP server"
(hidden in the simplified options menu). While it is on, any program on the PC can run Lua and
write files through it, and the game's Lua checks no Origin or token, so a web page in your
browser may be able to as well (the read-only probe reports whether it is accepted).

**Run once against the game: `mcp_probe.py --drive` at 30 km/h (0.41, 23 December).** Otherwise tested only against `fake_mcp_server.py`,
which runs the same Lua in two stub VMs. It is not a model of the game.

## 1. Switch the server on
Off by default. Use the menu above, or add `-enablemcp` to the Steam launch options.
**The flag writes the setting, so it stays on** until you untick it. Never use `-mcpremote`.

## 2. Read-only probe (nothing to install, nothing moves)
    python mcp_probe.py
Needs only `mcp_probe.py` and `mcp_client.py`. It uses the `run_lua` tool, but only to read: no input, hook,
gearbox change, pause, step or new global. Spawn the car first and leave the game running, not paused: the
last part looks up in the car every function and value the bridge needs (functions, physics tick, model,
`electrics.values`, wheel nodes and axle directions) and ends in FOUND / MISSING / DIFFERENT. The car's answer
waits for a moment as a text in the game's memory (`package.loaded.aiBridgeProbe`) and is removed when read.
MISSING is not always a problem: `onVehicleReset` and `esc`, for example, may be absent. Send back the whole output.

## 3. Drive probe (second run; the car moves)
Load Grid (small), spawn one RWD car (ETK 800) yourself, then, with `beamng-bridge` next to
this folder and numpy installed:

    python mcp_probe.py --drive

It pauses and steps physics, steers, accelerates, brakes and resets the car. It answers:
whether vehicle Lua runs while paused, input delay in ticks, whether `physicsStep` is
synchronous, tick length, per-step latency, mass/CG, electrics, heading after reset, plus
bridge_core's seven checks (check 6, RWD, is always UNKNOWN: the car is not inspected).

It also steps steer, brake and throttle ten times each and times the car's response from the
simulation time of `send()`: what the backend and input route add (`steering_input`), when the
wheels start to move, and when they are 90 % there. **If the added part exceeds one 50 ms step,
do not drive with it; tell Lin.** Allow several minutes.

## Use
    import mcp_backend
    b = mcp_backend.connect()      # map loaded and car spawned by you; capped at 50 km/h
    # connect(max_speed=80) for another cap, connect(max_speed=None) for none
    s = b.read_state(); b.send(steer, pedal); b.step(0.05)
    b.close()
    python mcp_backend.py calibrate --out cal.csv

Physics stays paused between steps. `be:physicsStep(n)` runs n rendered frames, not ticks, so the backend
steps whole frames, waits until they are done and carries the rest into the next step. Below about 110 fps it runs
the game at half speed, so that each frame is a smaller step. A command goes out together with its step. A menu or J
in the game makes the program wait until you go on; to end it, press Ctrl+C. If your program dies the game stays paused with the car
frozen; when you unpause (J), the car brakes within about 0.15 s of simulation, then sets the parking
brake and releases the controls. From 50 km/h the fake car needs 1.6 s and 12.5 m.
In real time the car brakes after `--watchdog` seconds without a message (default 0.5, about 23 m in all).
Ctrl+C (and SIGTERM, SIGBREAK) does not interrupt wherever it happens to land: Python can throw that
exception away. The first one sets a flag, and the next `send()`, `step()` or `apply()` raises
`KeyboardInterrupt` before anything more goes to the car. A second one raises at once. So a script that
waits somewhere else (`input()`, a long sleep) needs it pressed twice. This is set up at the first car
command, only in the main thread and only if you have no handler of your own, and undone by `close()`.

`close()` brakes, unpauses, then watches up to 10 s for the car to be at rest. If it cannot confirm that,
it prints one line: press J, and press J again if the game is still paused. A second Ctrl+C does not cut
this short. An in-game reset stops the program; start it again.
If the game hangs, `close()` can take about 20 s, and Ctrl+C is ignored meanwhile.
After any gear or gearbox command (choosing a gear may switch an arcade car to realistic), `close()` puts the
gearbox mode back, if the game reported it (`electrics.values.gearboxMode`, unconfirmed), once the car is at rest; otherwise check it in the game. The parking brake stays on.
`apply()` raises `ValueError` for steering outside -1..1, other inputs outside 0..1, or NaN.
If the speed cannot be read, the car gets full brake. In arcade mode a brake held at rest selects
reverse, so unless the game reports the realistic mode, the car itself uses the parking brake there instead.

### Speed and distance limits
The cap is held by the vehicle: your commands unchanged until 0.5 m/s under it, never a brake below it, then the brake holds it downhill (within
1 km/h on a 2 m/s^2 slope in the fake game). Long paused steps of a moving car are cut into 50 ms slices.
`mcp_probe.py --drive` holds 30 km/h (`--max-speed`). `calibrate` takes `--max-speed` (80 km/h) and
`--max-distance` (300 m from each run's start), asks before starting, lowers its speed targets to the cap,
brakes at the distance limit (and records the braking), and lists cut runs in the meta file.
`bridge_core.calibrate()` called without limits uses the bridge's own cap if it has one, otherwise none.

## Safety and errors
- No throttle is accepted until the watchdog's clock (the vehicle physics-step hook) has been
  seen to tick. If it never ticks, `prepare` raises and nothing drives.
- 2 s after each `reset()` the car must be within 3 m of its start and 30 degrees of how it stood there.
  If not, one line says how far off it is, the program stops and no more throttle is accepted.
- If the vehicle is reloaded or reset outside the program, one `McpError` says so.
- Each program run has its own session id, so a second run on the same car works. Run one at a time.
- `calibrate` measures the delays at the end (the car moves again) and writes `input_delay_s`,
  `input_delay_range_s` and `input_delay_method` to the meta file, if it could measure them.
- While stepping, each step is at least three requests, each waiting up to one rendered frame,
  so it runs slower than real time. That does not add simulation delay.
- In real time (the fallback), pose and vehicle report are not from the same tick.

## Unverified (see the tags in mcp_backend.py)
Rebinding the vehicle's `onPhysicsStep` (the whole time base depends on it); steering_input,
abs/esc/tcs, `shiftToGearIndex`, wheel node names; DecalRoad calls for road export;
`getJBeamFilename`. The read-only probe looks most of these up. Road ids are not BeamNGpy's ids. The car is
adopted, not spawned, and no map is loaded for you.

## Tests (no game)
    pip install numpy pytest lupa
    python -m pytest -q          # about 3 minutes, mostly the 24-run calibration
