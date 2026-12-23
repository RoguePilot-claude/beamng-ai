# beamng-bridge

Bridge between the driving AI and BeamNG. **Written and tested without BeamNG; never run against the game.**

## Backends

| Backend | For | State |
|---|---|---|
| MCP (Lin Swarm 2, separate module) | Steam **BeamNG.drive** | in progress, not part of this delivery |
| `beamng_bridge.py` (BeamNGpy) | **BeamNG.tech only** | tested against mocks |

Steam BeamNG.drive ships without `lua/ge/extensions/tech/techCore.lua`, which `-tcom` needs
(checked on the Windows PC by Win), so BeamNGpy cannot connect to it.

## Setup (Python 3.12)

    pip install -r requirements.txt            # requirements-beamngpy.txt for the BeamNG.tech backend
    python -m pytest -q                        # no game needed; BeamNGpy tests skip if not installed
    python bridge_core.py --backend MODULE probe                  # FIRST
    python bridge_core.py --backend MODULE calibrate --out cal.csv
    python bridge_core.py --backend MODULE roads
    python bridge_core.py --backend MODULE export --roads ID ID --out track.json

Add the backend's own options (BeamNGpy: `--home DIR --level NAME`). The interface is in `INTERFACE.md`.

## BeamNGpy backend (BeamNG.tech): versions

- BeamNGpy **1.38** (released 2026-12-21) is listed as compatible with **BeamNG.tech 0.41**
  ([README](https://github.com/BeamNG/BeamNGpy), [releases](https://github.com/BeamNG/BeamNGpy/releases)).
- No official per-call list of .tech-only features exists. Camera, lidar and AdvancedIMU are not used.

## Check on first run

`probe` runs checks 1-7 and prints PASS / FAIL / UNKNOWN for each, then exits (status 1 on any FAIL, or any UNKNOWN other than check 6).
It loads `smallgrid`, spawns the car and drives it gently for a few seconds. It writes no files.
Check 8 is not covered. Checks 3 and 6 mention BeamNGpy-backend details.

1. The backend connects to the game.
2. Deterministic mode: a warning means it fell back to real time (timing is then approximate).
3. No "Wheel angle cannot be measured" warning. The BeamNGpy backend's vehicle-Lua snippet (`WHEEL_LUA`) is written from
   memory of BeamNG's Lua API, not from docs. If it fails, `delta` is **only an estimate** from the steering
   input times 0.6 rad, and the steering sign is assumed (+1 = right in BeamNG).
4. The car turns **left** for `send(+0.2, 0.3)`. Calibrate aborts if yaw rate comes out negative.
5. The gearbox shows D. Which `gear` number means Drive is undocumented, so 2, 3, 1 are tried and read back;
   failing that it uses arcade mode and swaps brake for parking brake below 0.5 m/s.
6. The RWD config was found. The layout of `get_available_vehicles()` is assumed; otherwise pass
   `--config vehicles/etk800/NAME.pc` (and check it really is RWD).
7. CG: a warning means x, y, vx, vy are at the reference node. Also check `cg_offset...` in the meta file
   looks like a plausible offset (under about 2 m).
8. `smallgrid` is big enough for the top-speed run (several km) and the car starts on the ground.

## Conventions and limits

- psi anticlockwise from +x, vy/steer/delta left positive; x, y, vx, vy at the CG.
- `r` and `ax, ay` are backward differences over simulation time (about 25 ms lag at 20 Hz).
  Call `read_state` at a steady rate; the first sample after a reset is 0.
- `half_width` is the median road width / 2. Road order is yours; segments are flipped to fit,
  `--reverse` flips the whole track. Gaps and open ends raise warnings.

## Calibration CSV

`time,x,y,psi,vx,vy,r,delta,steer,pedal,manoeuvre,run,ax,ay` plus `<out>.meta.json`.
`steer, pedal` are the command held from that row's time to the next. Each run starts from rest.
Run 1 is a short low-speed `circle` used to check the turn direction; the first `accel` at pedal 1.0
includes the coast-down. 24 runs: 1 check, 2 accel (1.0, 0.5), 2 brake (-1, -0.4), 6 circles
(±0.15, ±0.3, ±0.6), 4 step steers (±0.1, ±0.25), then 3 `brake_turn` (24, 22, 18 m/s; settle into the turn,
then brake with steer held), 2 `power_turn` (12 m/s), a repeat full-throttle `accel`, a repeat full
`brake` from 20 m/s, and 2 `steer_flick` (20 km/h, 1 s straight, 1 s at +0.6, 1 s at -0.6, 1 s straight, brake; the second
mirrored), which show how fast the wheels turn. A spinning run is cut 1 s after the spin starts.

From the command line the runs stay within 80 km/h (`--max-speed`) and 300 m of their start (`--max-distance`):
speed targets above the cap are lowered to just under it, `accel` ends there (the coast-down stays), circles end
3 s after reaching it, the straight run-up of `step_steer` ends early enough to leave room to steer, and at the distance limit the run brakes to a stop, which is recorded. Run numbers and CSV
columns do not change. `calibrate()` called without limits uses the bridge's own cap, if any.

Leave ABS/TCS/ESC the same for every run and the same as the policy will drive with. The script does not
change them; check `assists` in the meta file (null means the game did not report them).

## Checking your copy

    Get-FileHash * -Algorithm SHA256      # PowerShell; compare with SHA256SUMS
