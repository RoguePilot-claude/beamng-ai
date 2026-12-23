# First time driving BeamNG with the AI

Do the steps in order. This has only run against a pretend game so far, so the first try may not work straight away.
If anything stops or looks wrong, copy what PowerShell printed and send it to Claude.

**To stop the car:** click PowerShell and press **Ctrl+C** once. If the game stays frozen, press **J** in the game, and
**J** again if it is still paused. Don't touch the driving keys or reset the car while a program is driving.
If the game itself hangs, stopping can take about 20 seconds.

You need a big, flat, empty map (about **400 m clear in every direction** from the car) and an
**ETK 800 with rear-wheel drive**. Don't train the AI while BeamNG is open: the PC runs out of memory.

## 1. Get ready

1. Open PowerShell and paste these, one at a time. Do it again in every new PowerShell window.

        cd "[REPO FOLDER]\live"
        $env:BEAMNG_AI = "[REPO FOLDER]"
        $py = "[PYTHON PATH]"

2. Check that Python has what it needs:

        & $py -c "import numpy, scipy, torch, stable_baselines3; print('ok')"

   You should see `ok`.
3. Try a drive without the game:

        & $py beamng-drive\drive.py --dry-run --baseline --random-track 1

   You should see `stopped because: laps_done`.

## 2. Turn the game link on

1. Close your web browser. While the link is on, a web page might be able to control the game.
2. Start BeamNG and go to **Options > Advanced > General**. Tick **Enable MCP server**.
   If it isn't there, turn off the simplified options menu.
3. Load the flat map, spawn the car in the middle and leave the game running, not paused.

## 3. Read-only check (nothing moves)

    & $py beamng-fallback\mcp_probe.py

You should see `connected (read-only section)` and, at the end, `SUMMARY` with FOUND, MISSING and DIFFERENT.
**Send the whole output to Claude and wait for the OK before step 4.** Some missing names are normal.

- `FAIL  no BeamNG MCP server`: check part 2, then run it again.
- `NOT CHECKED`: do what that line says, then run it again.

## 4. Record the car (it drives hard, up to 80 km/h)

1. Set ABS, traction control and stability control the way you want the AI to drive. Leave them like that from now on.
2. Stop the car in the middle of the clear space and run:

        & $py beamng-fallback\mcp_backend.py calibrate --out cal.csv

3. It says how much clear space it needs. Press **Enter** to start.

It makes 24 runs (`run 1:` to `run 24:`), jumping back to the start before each one. That's about 7 minutes of driving,
but it runs slower than real time. Slides and spins are normal. Afterwards it moves the car a bit more to time the controls.

You should end up back at the prompt with two files, `cal.csv` and `cal.csv.meta.json`. A line that starts with
`stopping: moving the car back to its start` means the game put the car in the wrong place: send it to Claude.

## 5. Work out the car's numbers (no game needed)

    & $py beamng-calibrate\calibrate.py cal.csv --vehicle beamng-calibrate\vehicle_proposed.py -o FIT.json

It takes a minute or so and ends with `wrote FIT.json`. Send Claude what it printed. These numbers are for training the
next driver. Part 6 doesn't use them.

## 6. Drive (up to 50 km/h)

The track is invisible. It starts at the car, in the direction it faces. One lap is about 1.1 km and stays within
360 m of the start.

1. Stop the car in the middle of the clear space. First the simple driver, without AI:

        & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --baseline --random-track 1 --place-at-car --log drive_baseline.csv

2. The game freezes while the program waits for you. Check that it says `speed cap 50 km/h`,
   `stepping: deterministic` and `wheel angle: measured`. If not, press Ctrl+C.
3. Press **Enter** and watch. After one lap you should see `stopped because: laps_done`.
4. Put the car back in the middle and run the AI, the same way:

        & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --policy ..\models\run3a\final.zip --train-steer-max 0.55 --random-track 1 --place-at-car --log drive_ai.csv

5. Get a summary to send to Claude:

        & $py beamng-drive\analyze_log.py drive_ai.csv

If your gearbox was on arcade, the program puts it back when it stops. The parking brake stays on.

## 7. Turn the game link off

1. Go to **Options > Advanced > General** and untick **Enable MCP server**. It stays on after you close the game
   until you do this.
2. To check, restart the game and run the read-only check from part 3. This time `FAIL  no BeamNG MCP server` is what you want.
