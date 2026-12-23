# Runbook: first time driving BeamNG.drive with the AI

**None of this has ever run against the real game.** It has only run against a fake one. Do the steps in
order, watch the screen the whole time, and stop at the first thing that doesn't match.

## To stop at any moment

1. Click the PowerShell window and press **Ctrl+C** (press it once, then wait).
2. If the game is frozen afterwards, press **J** in the game (pause/unpause physics). The car should brake
   and set its parking brake within about a second.
3. If anything still looks wrong, close the game.

Don't use your wheel, pad or keyboard driving keys, and don't reset or reload the car, while a program is
driving.

## Before you start

Put these four folders side by side: `beamng-ai`, `beamng-bridge`, `beamng-fallback`, `beamng-drive`.
Open PowerShell **in the folder that holds them**, then:

    $py = ".\beamng-ai\.venv\Scripts\python.exe"
    & $py -c "import numpy, torch, stable_baselines3; print('ok')"

You should see `ok`. If not, follow "Setup" in `beamng-ai\README.md` first.
If you open a new PowerShell window later, type the `$py = ...` line again.

## Step 1: switch the MCP server on

In the game: **Options > Advanced > General > "Enable MCP server"**. It is hidden in the simplified
options menu. (The Steam launch option `-enablemcp` also works, but see step 7.)

While it is on, **any program on your PC, and possibly a web page in your browser, can control the game
and write files through it.** Close your browser while you work, and do step 7 when you finish.
Never use `-mcpremote`.

## Step 2: read-only probe (nothing moves)

    & $py beamng-fallback\mcp_probe.py

You should see `connected (read-only section)` and a list: server, tools, game version, round-trip times.
The line `foreign Origin header` tells you whether web pages can reach it; `ACCEPTED` means they may.

**Stop if** you see `FAIL  no BeamNG MCP server`: check step 1 and that the game is running.
Keep the whole output and send it back.

## Step 3: driving probe (the car moves)

In the game: load the **Grid (small)** map in Freeroam and spawn one **ETK 800, rear-wheel drive**.
The program does not load maps or spawn cars, and cannot check the drivetrain. Stop the car first.

    & $py beamng-fallback\mcp_probe.py --drive

The car steers, accelerates, brakes and jumps back to its start. This can take several minutes.
You should see:

- the car turn **left** during the gentle turn (check this with your eyes, not only the printout);
- `Probe results` with **PASS** on lines 1, 2, 3, 4, 5 and 7;
- line 6 saying **UNKNOWN** (normal: it cannot inspect your car);
- an `ANSWERS` block, with a line `backend and input route add up to ... s; within one 50 ms step`.

**Stop, and don't go on, if:** any line says FAIL; line 4 isn't PASS or the car turned right; line 7 is
UNKNOWN; or the delay line says the added part is more than one 50 ms step. Send the whole output back.

## Step 4: calibration (the car drives hard, on its own)

Same map and car, stopped, with plenty of empty grid ahead and to the sides.
Leave ABS, traction control and stability control as you want them for the AI drive, and don't change them
between now and step 6.

    & $py beamng-fallback\mcp_backend.py calibrate --out cal.csv

It prints `run 1:` to `run 24:`: full-throttle runs, hard stops, circles that end in a slide, braking while
turning, and two quick left-right swings at 20 km/h. Expect at least 15 minutes, possibly much longer. It runs slower than real time, which is fine.
At the end it moves the car again to time the controls.
When it finishes you have `cal.csv` and `cal.csv.meta.json`.

**Stop if:** run 1 errors (turn direction); the car is about to leave the map or hit something; it rolls
over or is visibly damaged; or an error mentions the car, vehicle or physics hook. Send the output back.
A spin during the circle, brake-turn or power-turn runs is expected.

Optional: `& $py beamng-calibrate\calibrate.py cal.csv -o fit.json` (needs that folder and `scipy`).
If it says `POOR FIT`, don't use its values.

## Step 5: rehearsal without the game

    & $py beamng-drive\drive.py --dry-run --baseline --random-track 1

It should end with `stopped because: laps_done`.

## Step 6: first drives, speed capped at 50 km/h

Same map and car, stopped. The cap of 50 km/h is the default; **don't add `--speed-cap`** for these drives.

**First the simple non-AI driver:**

    & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --baseline --random-track 1 --place-at-car --log drive_baseline.csv

Read the lines it prints before pressing Enter. You should see:

- `speed cap 50 km/h`
- `stepping: deterministic` and `wheel angle: measured`
- a `steering scale` between 0.7 and 1.4

The track is invisible in the game; it starts where your car is, facing the way you face. Press Enter.
It should drive one lap of roughly 300 m, then stop with `stopped because: laps_done`.

**Then the AI, model `run3a`** (only load model files you trust). `training.json` should be in the same folder
as `final.zip`:

    & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --policy beamng-ai\models\run3a\final.zip --random-track 1 --place-at-car --log drive_ai.csv

The line about the trained full lock should name `training.json`. If it says `built-in default`, stop and ask.

**Stop (Ctrl+C) if:** `REAL TIME` or a `WARNING` appears before you press Enter; the car steers the wrong
way, weaves harder and harder, or heads for anything. The program also stops by itself (off the track,
spin, lost connection) and says why. `could not confirm the car stopped` means look at the game now.

Afterwards: `& $py beamng-drive\analyze_log.py drive_ai.csv`

## Step 7: switch the MCP server off

1. **Options > Advanced > General > "Enable MCP server"**: untick it.
2. If you added `-enablemcp` to the Steam launch options, **remove it**, or it switches back on.
3. Check: `& $py beamng-fallback\mcp_probe.py` should now say `FAIL  no BeamNG MCP server`
   (restart the game first if it still connects).
