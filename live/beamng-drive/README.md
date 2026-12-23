# beamng-drive

`drive.py` runs the trained policy through the `beamng-bridge` interface.
**Never run against BeamNG, and never run with a trained model.**

## Run (Windows, the project's venv)

Put `beamng-drive`, `beamng-bridge` and `beamng-ai` side by side (or use `--bridge`, `--project`).

    python drive.py --dry-run --baseline --random-track 1              # no game
    python drive.py --dry-run --policy models\run1\final.zip --random-track 1
    python drive.py --backend mcp_backend --backend-dir ..\beamng-fallback --policy final.zip --random-track 1 --place-at-car

* `--backend MODULE`: any module with `add_arguments` / `open_bridge` (INTERFACE.md).
  Its options (`--port`, `--level`, `--model` for the car, ...) are accepted by drive.py.
* `--policy`: an SB3 PPO `.zip` trained with this `env.py` (52 observations). Only load files you trust.
  Or `--baseline` for the project's non-ML driver.
* Track: `--track track.json` (closed loops only) or `--random-track SEED`.
  `--place-at-car` moves the track so it starts where the car is (flat ground only).
  `--manual-start` waits after the car spawns so you can drive to a real track, then press Enter.

First run in the game: `--baseline --random-track 1 --place-at-car` on a large flat map.

## Speed cap and stopping

* `--speed-cap` km/h, default **50**, `0` disables. Raising or disabling it prints a warning. It lowers the pedal (`cap_pedal`); steering is untouched.
  The observation's previous action is the policy's own command, not the capped one.
* Stops on: centre past the road edge (`--off-margin`), spin (slip > 0.5 rad or yaw > 2 rad/s),
  backwards, simulation time frozen or jumping, position jump, read error or read over 1 s, NaN
  (state, observation, action), stalled 10 s, `--laps` (1), `--max-time` (300 s), Ctrl+C, any exception.
* A stop is steer 0 and full brake until under 0.5 m/s, then `bridge.park()` (parking brake), then
  close. If a standstill is not confirmed, the foot brake stays on and it does not park. Ctrl+C twice forces its way out of a stuck call and still tries to brake.
* If the link to the game is lost, the brake command may never arrive. That relies on the backend
  (timeouts, and the MCP backend's watchdog). Closing the console window is not handled: use Ctrl+C.

## Log and summary

`--log` (default `drive_log.csv`, overwritten each run): state, lateral offset, heading error, progress,
policy action, sent command, stop reason, all 52 observations. Braking rows have `step = stop`.
The summary gives stop reason, distance, lap times, max offset and max speed.

## After a drive

    python analyze_log.py drive_log.csv

Lateral offset, speed, steering smoothness, tick overruns and, for each stop, the last 1.5 s and the
braking that followed. Standard library only. Keep a copy of the log: the next run overwrites it.

## Tested

`python -m pytest -q test_drive.py` (needs the project's packages; one test also needs beamngpy).

* Observations equal `RaceVecEnv._obs()` (randomize off) within 1e-6: 2000 random states on 60 tracks,
  and every step of 6 driven laps. The builder runs env.py's own `_project` and `_obs`.
* `FakeBridge` (used by `--dry-run`) is a real `BaseBridge` over `VehicleBatch`, so dry runs use the
  bridge's own conversions. Through them, with a CG offset, all observations except vx, vy, r match
  within 1e-5; those three differ only by the lag of differentiated yaw rate.
* Full laps with Baseline on 8 tracks uncapped and 1 capped; fault injection; works with beamngpy blocked.
* One 30 s run against `beamng-fallback/fake_mcp_server.py` (362 m, max offset 0.19 m).

## Unverified or worth knowing

* Everything in the game: timing, stepping, signs, braking, whether 20 Hz is met (the summary warns).
* The bridge's `r` is a backward difference (about 25 ms late); training saw the current value.
* Steering is rescaled by the trained full lock / the car's measured full lock, so the road
  wheels turn as in training. On by default, printed at start, warns outside 0.7-1.4, and refuses
  to start if full lock was not measured. `--no-match-steer-angle` turns it off.
* Trained full lock: `steer_max` (rad) from `training.json` beside the policy `.zip`, else
  `--train-steer-max`; a live run without either is refused (only `--dry-run` falls back to 0.55).
  `--train-steer-max` overrides it and warns if they differ. The source is printed.
* The project's `Baseline` at its defaults crashes often (`python baseline.py`: 73 crashes, spins when
  braking mid-corner). drive.py uses 0.5 g cornering, 0.3 g braking (`--lat-g`, `--brake-g`).
* Sim quirk: from standstill at full lock, throttle 0.4 does not move the simulated car.
