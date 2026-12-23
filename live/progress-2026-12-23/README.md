# Progress, 23 December 2026

Six short drives the fit had never seen, compared with the car model over 1.5 s windows.
Speeds in m/s, turning in rad/s.

| Fit | Forward | Sideways | Turning | Typical position error |
|---|---|---|---|---|
| Starting values | 0.89 | 0.69 | 0.091 | 0.85 m |
| First fit | 0.68 | 0.17 | 0.055 | 0.56 m |
| **Current fit** | 0.47 | 0.075 | 0.024 | **0.54 m** |
| The game's values held fixed | 0.45 | 0.053 | 0.044 | 0.64 m |
| The same, plus a gearbox side test | 0.48 | 0.086 | 0.032 | 0.64 m |

## Findings
- The current fit stays in use: it has the lowest position error.
- With the game's real full-lock angle the wheel-angle error doubles. The wheels probably do not turn in
  proportion to the steering input, as the model assumes (not tested yet).
- The gearbox side test picks the game's gear 80 % of the time, but it launches about twice as hard as the real
  car, so it has a mistake. What gears would bring is not known yet.
- Stability and traction control never acted in these drives. ABS did in some of the braking.
- Commit 1432c81 passes the 30 km/h test in the game. With the car parked, a control step takes 83-84 ms, as before.

## Next
1. Measure wheel angle against steering input, and put the real curve in the model.
2. Correct the launch in the gearbox side test, then measure again before adding gears.
3. Then: engine curve, tyre grip, open rear differential, ABS and brake split.

The model has not been changed.

## Files
Run both from `live/`. Recordings, fits and the car's data are kept out of the repository.
- `run_check.py`: **drives the car** through the six runs, 80 km/h and 300 m limit. It waits for a parked car first.
- `compare.py`: compares fits with a recording, e.g. `compare.py check2.csv base FIT.json`.
