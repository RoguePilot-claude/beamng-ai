# beamng-fallback: Steam BeamNG.drive through its built-in MCP server

**SWITCH THE MCP SERVER OFF AFTER USE:** Options > Advanced > General > "Enable MCP server"
(hidden in the simplified options menu). While it is on, any program on the PC can run Lua and
write files through it, and the game's Lua checks no Origin or token, so a web page in your
browser may be able to as well (the read-only probe reports whether it is accepted).

**Nothing here has been run against the game.** Tested only against `fake_mcp_server.py`,
which runs the same Lua in two stub VMs. It is not a model of the game.

## 1. Switch the server on
Off by default. Use the menu above, or add `-enablemcp` to the Steam launch options.
**The flag writes the setting, so it stays on** until you untick it. Never use `-mcpremote`.

## 2. Read-only probe (nothing to install, nothing moves)
    python mcp_probe.py
Needs only `mcp_probe.py` and `mcp_client.py`. It uses the `run_lua` tool, but only to read.
No car needed. Send back the whole output.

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
    b = mcp_backend.connect()      # map loaded and car spawned by you
    s = b.read_state(); b.send(steer, pedal); b.step(0.05)
    b.close()
    python mcp_backend.py calibrate --out cal.csv

Physics stays paused between steps. If your program dies the game stays paused with the car
frozen; when you unpause (J), the car brakes within about 0.15 s of simulation, then sets the parking
brake and releases the controls. From 50 km/h the fake car needs 1.6 s and 12.5 m.
In real time the car brakes after `--watchdog` seconds without a message (default 0.5, about 23 m in all).
`close()` brakes and unpauses. An in-game reset stops the program; start it again.
The gearbox mode set for driving (realistic, or arcade as a fallback) is not restored, because reading the
previous mode is not confirmed to work: check it in the game afterwards. The parking brake stays on.
`mcp_probe.py --drive` holds 30 km/h (`--max-speed`). `calibrate` takes `--max-speed` (100 km/h) and
`--max-distance` (600 m per run), asks before starting and lists cut runs in the meta file.

## Safety and errors
- No throttle is accepted until the watchdog's clock (the vehicle physics-step hook) has been
  seen to tick. If it never ticks, `prepare` raises and nothing drives.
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
`safeTeleport` rotation; `getJBeamFilename`. Road ids are not BeamNGpy's ids. The car is
adopted, not spawned, and no map is loaded for you.

## Tests (no game)
    pip install numpy pytest lupa
    python -m pytest -q          # about 3 minutes, mostly the 22-run calibration
