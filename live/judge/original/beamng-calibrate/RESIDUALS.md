# Reading the first real fit

    python calibrate.py log.csv --vehicle vehicle_proposed.py -o fit.json
    python residuals.py log.csv fit.json

The first command also searches for the command delay (see README).

`residuals.py` shows missing acceleration by situation, log minus model. ax: + = the real car accelerates
more or brakes less. ay and yaw: + = more into the turn. Read only the starred values.

**How the table below was made:** one effect at a time was added to a synthetic RWD car (`effect_atlas.py`), then
the plain model was fitted. One car, one noise seed, effect strengths I chose. Trust the pattern and the sign,
not the size. A real car has several effects at once. A control car with no added effect gave no stars.

Read in this order: notes, command delay, starred residuals, then parameters that moved oddly.

| Effect (strength used) | Starred residuals | Parameters that absorb it | POOR FIT? |
|---|---|---|---|
| Gears, shift gaps | Full throttle ax changes sign with speed: +2.3 at 1-8 m/s, -2.4 at 8-16. Turn + throttle ax -1.2 | f_drive_max -50% | yes |
| Engine braking (0.6 m/s2) | Coast above 28 m/s ax -0.3, with full throttle above 32 ax +0.3 | cda +59%, brake_g +14%, brake_bias -12% | no |
| Locked differential | Yaw negative in every turn, -0.12 to -0.23, growing with ay. ax is also off on the straights, a side effect of the fit | f_drive_max -32%, brake_g -22% | no |
| Open diff (light wheel limits both) | Turn + throttle ax -0.25; turns above 4 m/s2 ay +0.3; sliding ax -0.3, ay -0.4 | B -25%, cda +11% | no |
| Downforce (ClA 1.0) | none | nothing clear: cda -9%, crr +9% | no |
| ABS limits braking to 0.80, no TCS | Full brake ax +1.9 and nothing else | load_sens +101%, fx_cap +8% | no |
| TCS limits drive to 0.70 | Full throttle ax -0.7 to -1.1 up to 24 m/s, then +0.2 to +0.3 | power -12%, f_drive_max -11%, cda -28% | no |
| Locked or spinning wheels lose grip (0.8) | none | fx_cap -14%, load_sens +117%, yaw_k2 -31%, cg_h -22% | no |
| ESC | ay -0.3 to -0.6 in every turn, throttle or not; brake_turn and trail-brake errors are large | mu +11%, load_sens +88%, lf -11% | no |
| Commands act 100 ms late | none | nothing: the delay search now finds it (steer 110, brake 100, throttle 100 ms) | no |
| Engine lag (0.15 s, no command delay) | none | shows as a throttle delay of 70 ms with steer and brake at 0; load_sens +29% | no |

## What this means
- **No POOR FIT flag is not proof of a good fit.** Only gears triggered it.
- **Some effects leave no stars:** downforce, wheel lock or spin, and engine lag. Look at the parameters and the
  throttle delay instead.
- **Throttle delay well above steer and brake delay means engine lag**, not a slow input route. It will differ from
  the probe's figure, because the probe and the fit define the start of a slow rise differently.
- **Delay resolution is 10 ms.** In tests steer read up to 10 ms high. A small leftover error moves steer_rate by a few percent.
- **ABS and TCS pull against each other**, because the model has one fx_cap for both. Full brake wrong while full
  throttle is right, or the reverse, means it needs separate drive and brake caps.
- **Locked differential and ESC look alike in turns** (both turn in less than the model). Check the assists in the meta first;
  ESC should disappear with assists off, a locked differential will not.
- **Strange cda:** suspect engine braking or TCS before aerodynamics. All three hide in it.
- Downforce at ClA 1.0 did not hurt held-out error, so it can be ignored for a stock road car on this evidence.
