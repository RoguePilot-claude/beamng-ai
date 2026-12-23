# First time driving BeamNG with the AI

Read this beside the game. Do the steps in order. Watch the screen whenever the car is moving.

**None of this has ever run against the real game.** It has only run against a pretend one.

## Read this before you start

**The MCP setting.** It lets the programs control the game. It is at
**Options > Advanced > General > Enable MCP server**. You only see it when the simplified options menu is **off**.
While it is **ON**, any program on your PC, and maybe a web page, can control the game and write files.
**It stays on after you close the game.** You must untick it yourself (part G).

**Never train the AI while BeamNG is open.** The PC runs out of memory.

**Clear space.** Use a big, flat, empty map with nothing ahead of the car or beside it [CHECK map name].
If the program crashes or you close its window, the car keeps moving for a while:
about **[STOPPING DISTANCE]**, and it only starts braking after **[WATCHDOG TIME]**.

## How to stop, at any moment

1. Click the PowerShell window and press **Ctrl+C** once. Wait.
   A long block of red or white text ending in `KeyboardInterrupt` (a "traceback") is normal.
2. If the game looks frozen, press **J** in the game. J pauses and unpauses. The car should then brake.
3. If the car is still not stopping, close the game.
4. **Then switch the MCP setting off: do part G.** This applies every time you stop, for any reason.
   If you closed the game, open it again to do this.

While a program is driving, don't touch the wheel, pad or driving keys, and don't reset or reload the car.

---

## A. Practice without the game

**A1.** MCP setting: **OFF**. Close BeamNG.

**A2.** MCP setting: **OFF**. Open PowerShell and type:

    cd C:\ClaudeCode

Good: the line now starts with `PS C:\ClaudeCode>`.

**A3.** MCP setting: **OFF**. Tell PowerShell which Python to use. This is the only place the path appears.

    $py = "[PYTHON PATH]"

Good: nothing is printed. If you open a new PowerShell window later, do A2 and A3 again.

**A4.** MCP setting: **OFF**. Check Python has what it needs:

    & $py -c "import numpy, scipy, torch, stable_baselines3; print('ok')"

Good: `ok`. If it names `scipy` as missing, type `& $py -m pip install scipy` and repeat.
Anything else: stop and send the output.

**A5.** MCP setting: **OFF**. Practice drive, no game:

    & $py beamng-drive\drive.py --dry-run --baseline --random-track 1

Good: after a few seconds or a minute, `stopped because: laps_done`.
Different: stop here and send the output. Something is wrong with the setup.
If it says `env.py not found`, the `beamng-ai` folder is not in `C:\ClaudeCode` [CHECK].

---

## B. Look at the game (nothing moves)

**B1.** MCP setting: **OFF**. Close your web browser.

**B2.** MCP setting: **OFF**. Start BeamNG.

**B3.** MCP setting: **OFF, you turn it ON now.** Go to Options > Advanced > General and tick **Enable MCP server**.
Not there? Turn off the simplified options menu first.

**B4.** MCP setting: **ON**. Spawn the ETK 800 on your flat map and leave the game running, not paused (J). Run:

    & $py beamng-fallback\mcp_probe.py

Good: `connected (read-only section)`, a list of lines, and at the end `SUMMARY` with FOUND, MISSING and DIFFERENT.
Some may be missing; Claude will check them. `NOT CHECKED`: do what that line says and run it again. A line saying
`foreign Origin header: ACCEPTED` is possible; keep the browser closed.
`FAIL  no BeamNG MCP server`: check B3 and that the game is running, then try once more.
Still failing: do part G and send the output.

**B5.** MCP setting: **ON**. Copy the whole output into a message and save it. Claude will want it.

---

## C. Short driving test (the car moves, up to 30 km/h [CHECK])

**C1.** MCP setting: **ON**. Load your big flat map in Freeroam [CHECK map name].

**C2.** MCP setting: **ON**. Spawn one **ETK 800, rear-wheel drive**. The program can't check this for you.

**C3.** MCP setting: **ON**. Stop the car. Point it at the longest clear space, at least 500 m [CHECK] ahead,
with room on both sides.

**C4.** MCP setting: **ON**. Run, then watch the car:

    & $py beamng-fallback\mcp_probe.py --drive

The car steers, speeds up, brakes and jumps back to where it started. This can take several minutes.

**C5.** MCP setting: **ON**. Check that the car turned **left** during the gentle turn (use your eyes).
Turned right: stop, do part G.

**C6.** MCP setting: **ON**. Read the result under `Probe results`.

Good, all of these:
- lines `1.` `2.` `3.` `4.` `5.` `7.` say **PASS**;
- line `6.` says **UNKNOWN** (normal: it can't inspect your car);
- under `ANSWERS` there is a line `backend and input route add up to ... s; within one 50 ms step`.

**Do not go on** (send the whole output, then do part G) if you see any of these:
- any `FAIL`, or line 4 or 7 is not `PASS`;
- `MORE THAN ONE 50 ms STEP`;
- `TOTAL: could not be measured`, or no `backend and input route` line at all;
- any line under `ANSWERS` saying `could not tell`.

---

## D. Recording the car (FAST: needs the most room)

The car drives hard on its own, at full throttle up to its **top speed**, then brakes, circles and slides.
In tests with a simulated car, one straight run went **up to 5 km** and passed **250 km/h**.
**If your map does not have that much straight, empty room, do not do this part.** Do part G and tell Claude.

**D1.** MCP setting: **ON**. Put the car, stopped, at one end of the longest clear straight, facing along it,
with wide space on both sides [CHECK map and room needed].

**D2.** MCP setting: **ON**. Leave ABS, traction control and stability control the way you want the AI to drive.
Don't change them again until you have finished.

**D3.** MCP setting: **ON**. Run, and watch the car the whole time:

    & $py beamng-fallback\mcp_backend.py calibrate --out cal.csv

Good: it prints `run 1:` up to `run 24:`, and then the PowerShell prompt comes back with no error.
It takes a long time, 15 minutes or more [CHECK]. A spin during circle, brake_turn or power_turn runs is expected.

**Stop** (see "How to stop") if the car is about to leave the map or hit something, rolls over or is damaged,
run 1 shows an error, or any error mentions the car, the vehicle, "reset" or "physics" [CHECK].

**D4.** MCP setting: **ON**. Check both files exist:

    dir cal.csv*

Good: `cal.csv` and `cal.csv.meta.json`. Missing: send the output of D3, then do part G.

---

## E. Working out the car's numbers (nothing moves)

**E1.** MCP setting: **ON, you turn it OFF now.** Go to Options > Advanced > General and untick **Enable MCP server**.

**E2.** MCP setting: **OFF**. Close BeamNG. This part needs no game.

**E3.** MCP setting: **OFF**. Run:

    & $py beamng-calibrate\calibrate.py cal.csv -o fit.json

Good: it ends with `wrote fit.json`. It can take a few minutes.
If it says `POOR FIT`, don't use the numbers; send the output. You can still do part F, which doesn't use them.
An error: send it, then carry on to part F.

---

## F. First drive (capped at 50 km/h)

The track is **invisible** in the game. It starts where your car is, facing the way you face.
One lap may be 300 m or about 1 km long [CHECK], and can reach several hundred metres from the start.
You need clear flat ground **at least 400 m in every direction** [CHECK].

### Start the game again

**F1.** MCP setting: **OFF**. Check your web browser is still closed, then start BeamNG.

**F2.** MCP setting: **OFF, you turn it ON now.** Go to Options > Advanced > General and tick **Enable MCP server**.

**F3.** MCP setting: **ON**. Load the same map and spawn the same car (ETK 800, rear-wheel drive).
Set ABS, traction control and stability control as they were in part D.

### First, the simple driver (no AI)

**F4.** MCP setting: **ON**. Put the car, stopped, in the middle of a large clear area.

**F5.** MCP setting: **ON**. Run. **Do not add `--speed-cap`**: 50 km/h is already the limit.

    & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --baseline --random-track 1 --place-at-car --log drive_baseline.csv

The game **freezes** while the program waits for you. That is normal.

**F6.** MCP setting: **ON**. Before pressing anything, check what it printed:
- `speed cap 50 km/h`
- `stepping: deterministic` and `wheel angle: measured`
- `steering scale` is a number from 0.7 to 1.4
- no `REAL TIME` and no `WARNING`
- `trained full lock ... built-in default` is **normal for this simple driver**

Anything else: press Ctrl+C, do part G, send the output.

**F7.** MCP setting: **ON**. Press **Enter** and watch. Keep your finger ready for Ctrl+C.

Good: it drives one lap and says `stopped because: laps_done`.
Press Ctrl+C if it steers the wrong way, weaves more and more, or heads for something.
`could not confirm the car stopped`: look at the game at once and press J.
Any other `stopped because:`: do part G and send the output.

### Then the AI

**F8.** MCP setting: **ON**. Stop the car in the middle of the clear area again.

**F9.** MCP setting: **ON**. Run (only ever load model files you trust):

    & $py beamng-drive\drive.py --backend mcp_backend --backend-dir beamng-fallback --policy beamng-ai\models\run3a\final.zip --train-steer-max [STEER LIMIT] --random-track 1 --place-at-car --log drive_ai.csv

**F10.** MCP setting: **ON**. Check the same lines as F6, but this time it must say
`trained full lock ... (from --train-steer-max)`. If it says `built-in default`: Ctrl+C, do part G.

**F11.** MCP setting: **ON**. Press **Enter** and watch, exactly as in F7.

**F12.** MCP setting: **ON**. Summarise the drive:

    & $py beamng-drive\analyze_log.py drive_ai.csv

Good: a short table and a `STOP:` line. Copy it all and save it for Claude.

---

## G. Switch the MCP setting off (always, however you finished)

**G1.** MCP setting: **ON, you turn it OFF now.** Go to Options > Advanced > General and untick **Enable MCP server**.

**G2.** MCP setting: **OFF**. If you ever added `-enablemcp` to BeamNG's Steam launch options, remove it,
or the setting switches itself back on.

**G3.** MCP setting: **OFF**. Close the game and start it again.

**G4.** MCP setting: **OFF**. Check:

    & $py beamng-fallback\mcp_probe.py

Good: `FAIL  no BeamNG MCP server ...`. Here that FAIL is what you want.
If it says `connected`, the setting is still on: do G1 again.

---

## If anything goes wrong

1. Press **Ctrl+C** in PowerShell (the traceback is normal).
2. Press **J** if the game is frozen; close the game if the car won't stop.
3. Switch **Enable MCP server OFF** (open the game again if you closed it).
4. Copy everything PowerShell printed and send it to Claude.
