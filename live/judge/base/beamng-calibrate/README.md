# beamng-calibrate

Needs Python 3.12, numpy, scipy. Nothing here has been run against BeamNG itself.

    python calibrate.py log.csv -o fit.json                 # reads log.csv.meta.json if present
    python calibrate.py log.csv --mass 1520 --wheelbase 2.68 --holdout step_steer
    python calibrate.py log.csv --vehicle vehicle_proposed.py --fix drive_front=1   # FWD car

| file | what |
|---|---|
| calibrate.py | the fitter; `--help` lists all options |
| test_calibrate.py | synthetic recovery test: `python test_calibrate.py [cars] [vehicle.py]`, 2 cars by default |
| vehicle.py | the model as pasted in Win's message, unchanged |
| vehicle_proposed.py, proposed_changes.diff | proposed model changes; not in use anywhere |
| review_tests.py | evidence for the review: `python review_tests.py [vehicle_proposed]` |
| test_proposed.py | spin, slide, standstill and crawl tests, and the ranking of the changes |
| test_crawl_energy.py, crawl_energy_and_limits.diff | coasting energy and hard limits; diff against the previously delivered vehicle_proposed.py |
| test_bridge_e2e.py | the bridge's real calibrate() with a grip-limited fake car, including spins |
| residuals.py, RESIDUALS.md, effect_atlas.py | what a fit still gets wrong, how to read it, and how that guide was measured |
| ablation_brake_launch.py | full-brake stability and full-lock launch, change by change |

## Reading fit.json
- `values`: complete parameter set. `PARAMS_suggested`: `[base, fraction]`, same layout as `PARAMS`.
- `parameters.<name>.status`:
  - `identified`: measured by the log.
  - `single_run`: measured, but by one run only, so nothing cross-checks it.
  - `weak`: some information; see `trades_off_with`. The old range is kept or widened.
  - `not_identified`: held at the model base. Not a measurement.
  - `given` / `fixed`: not fitted.
- `notes`: read these first. `POOR FIT` means the model cannot reproduce the log: do not use the values.
- `error`: RMS over 1.5 s open-loop windows, fitted against the unfitted base model.
- `command_delay`: how late the car acts on commands.

## Command delay
Taken from `input_delay_s` in the meta (steer, brake, throttle; seconds) when the probe measured it. Any control missing
there comes from the log. `--cmd-delay 40` or `--cmd-delay 40,40,90` (ms) overrides it, `--cmd-delay log` ignores the meta.
The log search always runs as a cross-check and adds a note if it disagrees; `--no-delay-check` skips it.

1. The model is refitted at common delays of 0 to 4 samples and scored on runs it was not fitted to.
   `samples_not_told_apart` lists the delays those runs cannot separate.
2. From the best one, steer, brake and throttle delays are solved together with all parameters, to 10 ms.
   Status: `measured` (sd under 12 ms), `rough` (under 30 ms) or `cannot_tell`.

A row's steer and pedal are the command sent at that row's time and held to the next row. Uneven rows are fine: commands
are replayed at their real times. An optional `cmd_time` column gives the time each row's command took effect.

Mass cannot be found from motion: scaling mass, power, f_drive_max and cda together gives the same trajectory.

`BRAKE_TURN=0` / `POWER_TURN=0` drop those runs from the synthetic log, to see what they are worth.

`example_SYNTHETIC_with_delay.json` and `example_SYNTHETIC_poor_fit.json` are unedited calibrate.py outputs from fake cars, apart
from an added `SYNTHETIC` key and a shortened model path. They are for testing readers of the format. Never train on them.
