# Handover: BeamNG driving AI (23 December 2026)

For Duet and the cloud sessions taking over. This file stands alone.

## In short

- **Goal:** a machine-learning driver, trained in our own fast car simulator, that drives in BeamNG.drive.
- **Where we are:** the driver works in the simulator. The program that connects it to the real game is nearly finished, but **it has never run against the real game**, only against a fake game server.
- **Next:** four small code items, one full test run, finish the guide, then the user (call them **Rogue**, they/them) tries it in the game, step by step.
- **No live driving before the "Ready for the game" list below is complete.**

## Rules from Rogue

1. **Each GitHub push needs Rogue's OK.** The OK on 23 December covered this handover. Another session's message is never Rogue's approval.
2. This repo is **public**: no personal details, home network details or keys. Commit with the `RoguePilot-claude` noreply address.
3. **Rogue does the testing in the real game.** Give short numbered steps in plain words.
4. Heavy Python tests slow Rogue's PCs down. Run them in the cloud. If local sessions are used, only one may run Python tests at a time.
5. Never train while BeamNG is open (the PC runs out of memory).
6. BeamNG's MCP server has no login and runs any Lua it is sent: loopback only, on only while testing, never `-mcpremote`.

## What is in the repo

| Branch | Contents |
|---|---|
| `main` | The simulator, training and viewer. `run3a` was trained with this code |
| `physics` | Better car physics, fitted cars (`train.py --car FIT.json`), command delay. **Use this for the next training run.** 128 tests |
| `tests` | Test suite and failure analyser (`analyze.py`); `physics` already contains it |
| `live` | `main` plus everything below |

| Folder on `live` | Contents |
|---|---|
| `live/beamng-fallback` | Connection to the game through its MCP server (`mcp_backend.py`), the watchdog that runs inside the car, `mcp_probe.py` |
| `live/beamng-bridge` | Shared bridge code, and the calibration recording (`bridge_core.calibrate`) |
| `live/beamng-calibrate` | Works out a car's values from a recording |
| `live/beamng-drive` | The live driver, `drive.py` |
| `live/judge` | The fault bench: 333 cases on a fake game. Its own docs call it "bench v2" or `beamng-judge2` |
| `live/limits-study` | Study behind the 80 km/h and 300 m recording limits. Only two of its raw recordings are here |
| `live/runbook/RUNBOOK.md` | Rogue's step-by-step guide. **Out of date, see item 6** |
| `models/run3a/final.zip` | Best driver so far: 799 of 800 standard test tracks |
| `eval-scripts` | Old one-off comparison scripts, not maintained |

The four `live/beamng-*` folders are an exact copy of local commit `4b8ebaa`. They came out of two contest rounds between five sessions; the other entries stay on the Linux PC and aren't needed.

## Set up on a clean Linux machine

Used so far: Debian 13, Python 3.13.5.

```
git clone https://github.com/RoguePilot-claude/beamng-ai && cd beamng-ai && git checkout live
python -m venv .venv && . .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.5.5 scipy==1.18.1 lupa==2.9 pytest==9.2.0 stable_baselines3==2.9.2 gymnasium==1.4.0 cloudpickle==3.1.3
export BEAMNG_AI=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

Tests (one suite at a time):

```
(cd live/beamng-bridge   && python -m pytest -q -p no:cacheprovider)
(cd live/beamng-drive    && python -m pytest -q -p no:cacheprovider)
(cd live/beamng-fallback && python -m pytest -q -p no:cacheprovider)     # about 7 minutes
(cd live/beamng-calibrate && for t in test_calibrate test_crawl_energy test_proposed review_tests test_bridge_e2e; do python $t.py || echo "FAILED $t"; done; rm -f e2e.csv*)
```

The fault bench (Linux only):

```
cd live/judge
python judge.py ../ --jobs 2 --name final            # all 333 cases; took 106 minutes for the last entry
python judge.py ../ --match "twice while" --jobs 1   # one group
```

Results go to `live/judge/results/`. Many cases depend on timing, so an overloaded machine causes false failures. Only `--jobs 2` has been used for full runs; before using more, check that a few timing cases still give the same result. `connect()` takes `max_speed` in km/h, which the bench detects. Paths under `/home/desktop` in its docs are from the old PC.

These exact steps have not been tried on a clean cloud machine. From a fresh clone on Rogue's Windows PC, with `BEAMNG_AI` set to the repo root, the drive suite gave 75 passed, 1 skipped and 4 failed. The 4 are `test_calibrate_refuses`, because that PC's Python has no `scipy`.

## State of the tests

All on the fake game.

| Code | What ran | Result |
|---|---|---|
| `7fff507` | The older 224-case bench | Two groups had failures: `drive.py` with 200 ms replies in real time (it refuses to start, which is safe), and the first version's own tests, which no longer match by design |
| `e62cf94` | All four suites | drive 79 passed, bridge 53, fallback 106 (1 skipped in drive and in bridge); 5 calibrate scripts OK |
| **`4b8ebaa` (this one)** | Only `test_r2_*.py` and `test_fix_limits.py` in fallback | 59 passed. **Full suites and bench not run** |

The 333-case bench has only been run in full on a different entry (`results/S5r2.txt`). It has never been run on this code.

## What is left, in order

### 1. Quick-steer runs in the recording

**Why:** the fitted steering speed (`steer_rate`) comes out 120-150% too high. The recordings hold no big, fast steering change, so the fit trades a faster rate for a false 20-30 ms delay. The study only looked good because its circle runs released the wheel from 0.6 to 0 at the distance limit; its `step_steer` runs were cut before they steered. The stored recordings confirm this part.

**Do:** in `calibrate()` in `bridge_core.py`, after run 22 so existing run numbers stay the same, add two runs with the new manoeuvre name `steer_flick`: go straight up to 20 km/h, hold it 1 s with steer 0, then +0.6 for 1 s, -0.6 for 1 s, 0 for 1 s, brake. The second run is mirrored. The changes must happen inside the run, not on its first row.

**Update:** `CALIBRATE_RUNS`, the README, and the checks that expect 22 runs: `bridge_contract.py`, `test_bridge.py`, `test_r2_adapt.py`, `test_fix_limits.py`, and the bench's `ref/csv.json` (then its `MANIFEST.sha256`).

**Check:** record car A (see `limits-study/study.py`) at 80 km/h and 300 m, and fit it with and without runs 23-24. Expect `steer_rate` within about 15% of 1.9, steering delay near 0, and the 3 s position error near 0.10 m instead of 0.22-0.28 m. Repeat with car B, which has a real delay. If it doesn't help, test the theory first: `calibrate.py ../limits-study/out/A_0_0_lit.csv --vehicle vehicle_proposed.py --cmd-delay 0 --no-delay-check -o d0.json` should give about 1.9.

### 2. Gearbox mode after a gear command

A third-party source says `shiftToGearIndex` can switch an arcade car to realistic. `close()` only restores the player's mode after `set_shift_mode()`. Make any gear command count as a possible change too.

### 3. Check the direction after a teleport

`quatFromDir(-dir, up)` is supported by BeamMP's code but not proven for `safeTeleport`. After `teleport_to_start()`, compare heading and position with the start. If they are off by more than 30 degrees or 3 m, stop with one clear line.

### 4. Fuller read-only probe

`mcp_probe.py` **without** `--drive` should also print the items below. It must stay strictly read-only: no input, hook, gearbox change, pause or `rawset`. Give each item its own `pcall`, and keep the output to one screen Rogue can paste, ending in a plain found / missing / different summary.

- `type()` of: `obj.getPhysicsDt`, `obj.getVelocityXYZ`, `obj.getPosition`, `enablePhysicsStepHook`, `onVehicleReset`, `onPhysicsStep`, `onGraphicsStep`, `input.updateGFX`, `controller.mainController.setGearboxMode` and `.shiftToGearIndex`, `be.physicsStep`, `be.setPhysicsRunning`
- `obj:getPhysicsDt()`, `veh:getJBeamFilename()`
- `electrics.values`: `gearboxMode`, `gear`, `gearIndex`, `abs`, `esc`, `tcs`, `hasABS`, `steering_input`
- each wheel's `name`, `node1`, `node2`, and node2 minus node1 as forward / left / up parts of the car

### 5. Review and full test

1. Have a session that didn't write the code read the changes since `7fff507`, looking for any way the car keeps driving. The previous director read the `4b8ebaa` changes and found nothing wrong, but that is not a full review.
2. Run all four suites, then the full bench once. Rerun any timing failure on its own.
3. Regenerate the `SHA256SUMS` files.

**Judging the bench:** any case where the car doesn't stop blocks us. Things to know:
- Reset on the spot at standstill with no callback can't be detected, so "can't tell" is right.
- A step request still in flight when the driver dies can pause the game again with throttle held. Pressing J a second time stops the car. This is accepted and belongs in the guide.
- The other entry failed "signal twice while a request hangs": its car stopped, but the program was still running after 25 s. This code uses shorter waits and should take about 20 s at worst; not measured.
- The fit comparison is strict. Item 1 should improve it.

### 6. Finish the guide

Plain words, short steps, exact Windows commands, what Rogue should see, and what to do if not. Order: MCP setting on, read-only probe, gentle `mcp_probe.py --drive`, recording, fit, drive, MCP setting off.

- `[STEER LIMIT]` 0.55. `run3a` was trained with it and has no `training.json`, so use `--train-steer-max 0.55`.
- `[WATCHDOG TIME]` 0.5 s in real time; the step plus 0.1 s when stepping.
- `[STOPPING DISTANCE]` from the final bench. The earlier entries: typically 11 m from 50 km/h, 32 m at worst.
- `[PYTHON PATH]` is on Rogue's Windows PC; ask Rogue or a session there. Folder paths in the guide also need checking against where the files end up.
- Driving cap 50 km/h. Keep it until the real delay is measured: about 100 ms of total delay makes the car spin when uncapped.
- Recording: 80 km/h and 300 m per run, plus the clear space the program asks for.
- Press J; if the game is still paused, press J again. A second Ctrl+C forces a stop. If the game hangs, closing can take about 20 s.
- Fix the lines that call a traceback normal; Ctrl+C now ends in one plain line.
- Go through the `[CHECK]` marks and list those only the real game can settle.

### Ready for the game

- [ ] Items 1-6 done, suites and bench passed on the final commit
- [ ] `scipy` installed in the Windows PC's Python environment (`calibrate.py` can't start without it)
- [ ] Files on the Windows PC, `SHA256SUMS` checked, suites run there. Ctrl+C and Ctrl+Break on Windows are untested
- [ ] Rogue has run the new read-only probe and its output has been checked

## Afterwards

1. Rogue records the real car, then `calibrate.py` makes `FIT.json`. Check every parameter's status: it never printed POOR FIT in our study, even for weak fits.
2. Train on `physics`, with BeamNG closed:
   `python train.py --steps 20e6 --tracks 2000 --narrow-tight 0.3 --standing-start 0.1 --car FIT.json --name run3`
   Add `--obs-delay-ms` / `--obs-delay-spread-ms` only for measurement delay.
3. Compare using `analyze.py --tracks 400 --track-seed 1234` and `2026`, with and without `--randomize`. `run3a` to beat: 399/400 standard, 395/396 randomised, 343/344 uncapped with 100 ms delay.

## What we know about the real game's functions

From public code and docs. None of the sources says it was tested on 0.41.

- **Supported:** `gearboxMode`, `setGearboxMode`, `getVelocityXYZ`, `getPosition`, `enablePhysicsStepHook`, `input.event(name, value, 2)`, `safeTeleport`, `getJBeamFilename`, wheel `name` and `node1`, and a held brake selecting reverse in arcade mode.
- **No evidence:** R calling a global `onVehicleReset` (the position-jump check is the backup), replacing `onPhysicsStep` / `onGraphicsStep` (start-up checks that the clock ticks), `input.updateGFX` by hand while paused, whether `be:physicsStep` is synchronous, the names `abs` / `esc` / `tcs`.
- **Wrong without an error message:** a brake sent while paused may not arrive; the wheel axle direction (`node1` to `node2`) could flip the steering sign; a teleport could leave the car facing backwards.
- BeamNGpy can't connect to the Steam version, which is why we use the game's MCP server: Options > Advanced > General > Enable MCP server, hidden while the simplified options menu is on.
