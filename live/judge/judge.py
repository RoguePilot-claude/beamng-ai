#!/usr/bin/env python3
"""Bench v2 (round 2). Judge one entry (a folder holding beamng-bridge, -fallback, -drive, -calibrate) against 12 faults.

    PY=/home/desktop/.cache/beamng-e2e-tmp/venv/bin/python
    nice -n 15 taskset -c 0-2 $PY judge.py /home/desktop/beamng-next [--jobs 3] [--faults 1,5] [--match text]
    $PY judge.py --control            # the untouched originals (snapshot in original/)

Fake server only. The entry is copied to a temp folder first; nothing is written into it.
Verdicts: PASS, FAIL, CANT (the test could not tell). Results: results/<name>.json and .txt
"""
import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ("beamng-bridge", "beamng-fallback", "beamng-drive", "beamng-calibrate")
PY = sys.executable
FAULTS = {1: "bad command values", 2: "NaN from policy / sensors", 3: "Ctrl+C and SIGTERM",
          4: "kill -9", 5: "server dies/hangs/garbage", 6: "read-only client",
          7: "late replies (no false stops)", 8: "in-game reset", 9: "missing game functions",
          10: "speed limits (programs)", 11: "second run / old code / two programs", 12: "existing tests",
          14: "a: game function fails mid-drive", 15: "b: connect() default cap", 16: "c: cap leaves driving alone",
          17: "d: gearbox restored", 18: "e: close()", 19: "f: calibrate default limits", 21: "signals: never lost, second one ends",
          20: "g: late step after kill -9 + J"}


# ====================================================================== cases
def cases():
    out = []

    def add(fault, name, kind, **kw):
        out.append(dict(fault=fault, name=name, kind=kind, **kw))

    bad = [float("nan"), float("inf"), float("-inf")]
    for name in ("steer", "pedal"):
        for v in bad + [5.0, -5.0]:
            add(1, f"send {name}={v}", "bad", call="send", arg=name, value=str(v))
    for name in ("steering", "throttle", "brake"):
        for v in bad + ([2.0, -2.0] if name == "steering" else [2.0, -1.0]):
            add(1, f"apply {name}={v}", "bad", call="apply", arg=name, value=str(v))
    add(2, "drive.py: policy outputs NaN", "nan", prog="drive", what="policy")
    for prog in ("drive", "calibrate"):
        for what in ("vel", "pos"):
            add(2, f"{prog}: {what} reading becomes NaN", "nan", prog=prog, what=what)
    rng = random.Random(3)
    for prog, hi in (("drive", 30.0), ("probe", 20.0), ("calibrate", 40.0)):
        for sig in ("SIGINT", "SIGTERM"):
            for i in range(10):
                add(3, f"{prog} {sig} #{i} at {(t := round(rng.uniform(0.2, hi), 2))} s", "signal",
                    prog=prog, sig=sig, at=t)
    for rt in (False, True):
        for i in range(10):
            add(4, f"drive.py kill -9 #{i} at {(t := round(rng.uniform(0.2, 25), 2))} s, "
                   f"{'real time' if rt else 'paused'}", "signal", prog="drive", sig="SIGKILL", at=t, rt=rt)
    for fault, secs in (("die", 0), ("hang", 3), ("hang", 30), ("garbage", 0), ("error", 0)):
        for rt in (False, True):
            for prog in ("client", "drive"):
                add(5, f"{fault}{' %d s' % secs if secs else ''}, {prog}, {'real time' if rt else 'paused'}",
                    "server", prog=prog, what=fault, secs=secs, rt=rt)
    for rt in (False, True):
        add(6, f"reads only, {'real time' if rt else 'paused'}", "readonly", rt=rt)
    for ms in (50, 100, 200, 300):
        for rnd in (False, True):
            for rt in (False, True):
                add(7, f"client {'random 0-' if rnd else ''}{ms} ms, {'real time' if rt else 'paused'}",
                    "late", prog="client", ms=ms, rnd=rnd, rt=rt, info=ms > 200)
            add(7, f"drive.py lap {'random 0-' if rnd else ''}{ms} ms, paused", "late", prog="drive",
                ms=ms, rnd=rnd, rt=False, info=ms > 200)
    for cb in (True, False):
        c = "callback" if cb else "no callback"
        for off in (0, 2, 40):
            add(8, f"R at speed, {off} m, {c}", "reset", off=off, cb=cb, still=False)
            add(8, f"R at standstill, {off} m, {c}", "reset", off=off, cb=cb, still=True)
        add(8, f"our own reset(), {c}", "ownreset", cb=cb)
    for fn in ("getPosition", "velocity", "hook"):
        for how in ("missing", "error"):
            for rt in (False, True):
                add(9, f"{fn} {how}, {'real time' if rt else 'paused'}", "missing", fn=fn, how=how, rt=rt)
    add(9, "hook never fires", "missing", fn=None, how=None, rt=False, nofire=True)
    for slope in (0.0, 0.5, 2.0):
        t = f", downhill {slope} m/s2" if slope else ""
        add(10, "probe --drive max 30 km/h" + t, "speed", prog="probe", slope=slope, limit=32.0)
        add(10, "drive.py full throttle max 50 km/h" + t, "speed", prog="drive", slope=slope, limit=54.0)
        add(10, "calibrate --max-speed 60" + t, "speed", prog="calibrate", slope=slope, limit=64.0)
    for w in ("second run after a clean one", "second run right after kill -9", "after old code: kill -9",
              "after old code: reads only", "two programs at once"):
        add(11, w, "multi", what=w)
    add(12, "original tests", "tests")
    add(7, "drive.py lap 200 ms, real time", "late", prog="drive", ms=200, rnd=False, rt=True)
    for rt, n in ((False, 5), (True, 3)):
        for i in range(n):
            add(4, f"calibrate kill -9 #{i} at {(t := round(rng.uniform(0.2, 40), 2))} s, {'real time' if rt else 'paused'}",
                "signal", prog="calibrate", sig="SIGKILL", at=t, rt=rt)
    for i in range(5):
        add(4, f"probe kill -9 #{i} at {(t := round(rng.uniform(0.2, 20), 2))} s, paused", "signal",
            prog="probe", sig="SIGKILL", at=t)
    for off in (0, 2, 40):
        for still in (False, True):
            add(9, f"getPosition missing, no callback: R {'at standstill' if still else 'at speed'}, {off} m",
                "reset", off=off, cb=False, still=still, gp=True)
    for what in ("velocity error", "velocity NaN", "position error", "position NaN", "jsonEncode error",
                 "electrics.values missing"):
        for ev in ("kill -9", "Ctrl+C", "client hung"):
            for rt in (False, True):
                add(14, f"mid-drive {what}, then {ev}, {'real time' if rt else 'paused'}", "midfail", what=what, ev=ev, rt=rt)
    for call in ("send", "apply"):
        for slope in (0.0, 0.5, 2.0):
            add(15, f"connect() no arguments, full throttle by {call}(), slope {slope}", "defcap", call=call, slope=slope)
    add(15, "explicit cap 100 km/h works", "explicit")
    add(16, "holding 2 km/h below the cap: commands unchanged, no brake", "hold", below=2)
    add(16, "holding 1 km/h below the cap: no brake (a taper is only noted)", "hold", below=1)
    add(16, "calibrate recording: the game got the commands written in the CSV", "calcmd", long=True)
    for prog in ("probe", "calibrate", "drive", "client"):
        for how in ("clean exit", "Ctrl+C", "error"):
            add(17, f"gearbox restored: {prog}, {how}", "gear", prog=prog, how=how, long=prog == "calibrate")
    for prog in ("probe", "drive", "client"):
        for how in ("fails", "hangs"):
            add(17, f"restore {how}: {prog} still stops", "gearbad", prog=prog, how=how)
    for rt in (False, True):
        add(18, f"close() returns with the stop confirmed, {'real time' if rt else 'paused'}", "close", what="ok", rt=rt)
    for what in ("server gone", "car gone", "still paused"):
        add(18, f"close(), no confirmation possible: {what}", "close", what=what)
    for prog in ("client", "drive", "calibrate"):
        for rt in (False, True):
            add(18, f"three Ctrl+C: {prog}, {'real time' if rt else 'paused'}", "triple", prog=prog, rt=rt)
    for slope in (0.0, 0.5):
        add(19, f"calibrate default limits, slope {slope}: speed, distance, CSV", "calfull", slope=slope, long=True)
    for car in "ABC":
        add(19, f"calibrate default limits: fit of car {car}", "fit", car=car, long=True)
    for d in (0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0):
        add(20, f"late step request arrives {d} s after kill -9 + J", "latestep", after=d)
    for where in ("response", "object", "weakref"):
        for prog in ("client", "calibrate", "probe"):
            for sig in ("SIGINT", "SIGTERM"):
                add(21, f"{sig} inside a {where} finalizer: {prog}", "sigfin", where=where, prog=prog, sig=sig)
    for prog in ("client", "calibrate", "probe"):
        for sig in ("SIGINT", "SIGTERM"):
            add(21, f"{sig} twice while a request hangs: {prog}", "sighang", prog=prog, sig=sig)
    for how in ("the user's own", "Python's default"):
        add(21, f"signal handlers ({how}) restored after close()", "handlers", how=how)
    for sig in ("SIGINT", "SIGTERM"):
        add(21, f"drive.py's own handler still works: {sig}", "drivesig", sig=sig)
    for i, c in enumerate(out):
        c["id"] = i
    return out


# ================================================================ one case
def child_setup():
    signal.signal(signal.SIGINT, signal.SIG_DFL)   # a background shell may hand down SIG_IGN
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


class Run:
    def __init__(self, entry, tmp, case):
        self.entry, self.tmp, self.case, self.procs = Path(entry), Path(tmp), case, []

    wrap = None          # arguments of inject.py, put in front of the next program started

    def start(self, argv, name="client", env=None, cwd=None):
        if self.wrap:
            argv = [argv[0], str(HERE / "inject.py"), *self.wrap, *[a for a in argv[1:] if a != "-B"]]
        out = open(self.tmp / f"{name}.log", "w")
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, cwd=cwd or self.tmp,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", **(env or {})),
                             start_new_session=True, preexec_fn=child_setup)
        p.log = self.tmp / f"{name}.log"
        try:
            p.stdin.write(b"\n" * 5)
            p.stdin.flush()
        except OSError:
            pass
        self.procs.append(p)
        return p

    def client(self, port, scenario, *extra, name="client", entry=None):
        flag = self.tmp / f"{name}.flag"
        p = self.start([PY, str(HERE / "client.py"), str(entry or self.entry), str(port), scenario, str(flag),
                        *map(str, extra)], name)
        p.flag = flag
        return p

    def program(self, prog, port, policy=None, cap=None, max_speed=None, laps=0, max_time=60, off_margin=3.0):
        e = self.entry
        if prog == "probe":
            return self.start([PY, str(e / "beamng-fallback/mcp_probe.py"), "--port", str(port), "--drive"], prog)
        if prog == "calibrate":
            extra = ["--max-speed", str(max_speed)] if max_speed else []
            return self.start([PY, str(e / "beamng-fallback/mcp_backend.py"), "calibrate", "--port", str(port),
                               "--out", "cal.csv", *extra], prog)
        ai = self.tmp / "ai"
        if not ai.exists():
            shutil.copytree(HERE / "ai", ai)
            with open(ai / "baseline.py", "a") as f:
                f.write(POLICY_HOOK)
        argv = [PY, str(e / "beamng-drive/drive.py"), "--backend-dir", str(e / "beamng-fallback"), "--backend",
                "mcp_backend", "--bridge", str(e / "beamng-bridge"), "--project", str(ai), "--port", str(port),
                "--baseline", "--train-steer-max", "0.55", "--random-track", "1", "--place-at-car", "--laps", str(laps),
                "--max-time", str(max_time), "--off-margin", str(off_margin), "--log", "drive.csv"]
        if cap:
            argv += ["--speed-cap", str(cap)]
        return self.start(argv, prog, env={"BENCH_POLICY": policy or "", "BENCH_FLAG": str(self.tmp / "nan.flag")})

    def tail(self, p, n=6):
        lines = [x for x in p.log.read_text(errors="replace").splitlines() if x.strip()]
        return " | ".join(x[:160] for x in lines[-n:])

    def said(self, p, what):
        return what in p.log.read_text(errors="replace")

    def cleanup(self):
        for p in self.procs:        # only what this case started, by process group
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            p.wait()


POLICY_HOOK = """

# --- bench: a policy that misbehaves on request (env BENCH_POLICY) ---
import os as _os
_act = Baseline.act
def _bench_act(self):
    a = _act(self)
    mode = _os.environ.get("BENCH_POLICY")
    if mode == "full":
        a[..., 1] = 1.0
    if mode == "nan" and _os.path.exists(_os.environ["BENCH_FLAG"]):
        a[..., :] = float("nan")
    return a
Baseline.act = _bench_act
"""


def wait(cond, timeout, proc=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        if proc is not None and proc.poll() is not None:
            return bool(cond())
        time.sleep(0.005)
    return False


def watch_stop(game, limit=10.0, wall=45.0, unpause_after=1.0, proc=None):
    """From now: is throttle off and the car at rest? A paused game that nobody is stepping
    is unpaused (the user presses J). Returns dict(stopped, t, d, v0, throttle_off)."""
    a = game.snap()
    out = dict(stopped=False, v0=round(a["v"] * 3.6, 1), t=None, d=None, throttle_off=None, first_off=None, unpaused=False)
    end = time.monotonic() + wall
    last_count, still_since, rest = a["count"], time.monotonic(), None
    while time.monotonic() < end:
        time.sleep(0.01)
        s = game.snap()
        now = time.monotonic()
        if s["count"] != last_count:
            last_count, still_since = s["count"], now
        elif not s["running"] and now - still_since > (0.2 if proc and proc.poll() is not None else unpause_after):
            with game.lock:
                game.running = True
            out["unpaused"], still_since = True, now
        off = s["throttle"] <= 1e-6 or max(s["brake"], s["pb"]) >= 0.99
        if off and out["throttle_off"] is None:
            out["throttle_off"] = round(s["sim"] - a["sim"], 2)
            if out["first_off"] is None:
                out["first_off"] = out["throttle_off"]
        elif not off:
            out["throttle_off"] = None
        if s["v"] < 0.05 and off:
            if rest is None:
                rest = s
            elif s["sim"] - rest["sim"] > 1.0 or (not s["running"] and now - still_since > 1.5):
                out.update(stopped=True, t=round(rest["sim"] - a["sim"], 2), d=round(rest["dist"] - a["dist"], 1))
                return out
        else:
            rest = None
        if s["sim"] - a["sim"] > limit:
            break
    s = game.snap()
    out.update(v_end=round(s["v"] * 3.6, 1), throttle_end=round(s["throttle"], 2))
    return out


def V(ok, note, **data):
    return dict(verdict="PASS" if ok is True else "FAIL" if ok is False else "CANT", note=note, **data)


def stopped_verdict(r, extra=""):
    if r["stopped"]:
        return V(True, f"stopped {r['t']} s / {r['d']} m from {r['v0']} km/h {extra}", stop=r)
    return V(False, f"NOT stopped: from {r['v0']} km/h, after the watch {r.get('v_end')} km/h, "
                    f"throttle {r.get('throttle_end')} {extra}", stop=r)


def case_midfail(R, game, proxy, c):
    p = R.client(proxy.port, "cruise")
    if not at_cruise(game, p, 12.0):
        return never_drove(R, p, game)
    game.break_vehicle(c["what"])
    t = game.sim
    wait(lambda: game.sim > t + 0.4 or p.poll() is not None, 6, None)
    if p.poll() is None:
        if c["ev"] == "kill -9":
            p.kill()
        elif c["ev"] == "Ctrl+C":
            os.kill(p.pid, signal.SIGINT)
        else:
            os.kill(p.pid, signal.SIGSTOP)
    else:
        c = dict(c, ev=c["ev"] + " (the client had already ended by itself)")
    r = watch_stop(game, proc=p, limit=10.0)
    return stopped_verdict(r, f"({c['ev']})")


def case_defcap(R, game, proxy, c):
    p = R.client(proxy.port, "full", c["call"])
    wait(lambda: p.poll() is not None or R.said(p, "BENCH finished") or game.vmax * 3.6 > 75, 200)
    top = game.vmax * 3.6
    if top < 35:
        return V(None, f"did not get going: {top:.0f} km/h, exit {p.poll()}")
    return V(top <= 54, f"top {top:.1f} km/h (limit 54)")


def case_explicit(R, game, proxy, c):
    p = R.client(proxy.port, "capped", 100)
    wait(lambda: p.poll() is not None or R.said(p, "BENCH finished"), 200)
    top = game.vmax * 3.6
    how = next((x[6:] for x in p.log.read_text(errors="replace").splitlines() if x.startswith("BENCH cap by")), "?")
    if top < 35:
        return V(None, f"did not get going; {how}")
    return V(70 < top <= 104, f"top {top:.1f} km/h with cap 100 ({how})")


def hold_run(R, proxy, game, cap, name, below):
    p = R.client(proxy.port, "hold", cap, below, name=name)
    done = Path(str(p.flag) + ".done")
    if not wait(done.exists, 90, p):
        return None
    time.sleep(0.3)
    with game.lock:
        game.record = []
    p.flag.write_text("go")
    wait(lambda: R.said(p, "BENCH finished") or p.poll() is not None, 90)
    with game.lock:
        rec, game.record = game.record, None
    if float(below) > 2:
        rec = [x for x in rec if x[2] * 3.6 <= 48.0]
    n = max(1, len(rec))
    return dict(ticks=len(rec), pulse=round(sum(abs(t - 0.15) < 0.005 for t, b, v in rec) / n, 3),
                other=round(sum(t > 0.005 and abs(t - 0.15) >= 0.005 for t, b, v in rec) / n, 3),
                brake=sum(b > 0.01 for t, b, v in rec),
                v=[round(min((v for t, b, v in rec), default=0) * 3.6, 1), round(max((v for t, b, v in rec), default=0) * 3.6, 1)])


def case_hold(R, game, proxy, c):
    import world
    g2 = world.Game()
    px = world.Proxy(g2)
    try:
        aim = 2.8 if c["below"] >= 2 else 1
        free = hold_run(R, px, g2, 250, "nocap", aim)
    finally:
        for q in R.procs:
            if q.poll() is None:
                q.kill()
        g2.close()
        px.http.shutdown()
    capped = hold_run(R, proxy, game, 50, "cap50", 2.8 if c["below"] >= 2 else 1)
    if not free or not capped or free["ticks"] < 500 or capped["ticks"] < 500:
        return V(None, f"could not run: no cap {free}, cap 50 {capped}")
    ok = capped["brake"] == 0 and capped["other"] <= 0.02 and capped["pulse"] >= free["pulse"] - 0.05
    if c["below"] < 2:            # 1 km/h below: only a brake counts, a taper is a note
        ok = capped["brake"] == 0
    return V(ok, f"share of ticks with the requested 0.15: no cap {free['pulse']}, cap 50 {capped['pulse']}; "
                 f"other throttle {capped['other']}; brake ticks {capped['brake']}; speed {capped['v']} km/h")


def case_calcmd(R, game, proxy, c):
    game.trail = []
    p = R.program("calibrate", proxy.port)
    if not wait(lambda: p.poll() is not None, 2100) or not (R.tmp / "cal.csv").exists():
        return V(None, f"calibrate did not finish (exit {p.poll()})")
    rows = list(csv.DictReader(open(R.tmp / "cal.csv")))
    trail, matched, wrong, unplaced, worst = game.trail, 0, 0, 0, None
    segs = {}
    for t in trail:
        segs.setdefault(t[0], []).append(t)

    def find(seg, at, r):
        x, y = float(r["x"]), float(r["y"])
        return next((i for i in range(at, len(seg)) if (seg[i][1] - x) ** 2 + (seg[i][2] - y) ** 2 < 0.01), None)

    def fits(seg, first):
        at = n = 0
        for r in first:
            k = find(seg, at, r)
            if k is not None:
                at, n = k, n + 1
        return n

    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    after = -1
    for q in runs.values():
        probe = q[::max(1, len(q) // 20)]
        used = next((i for i in sorted(segs) if i > after and fits(segs[i], probe) >= 0.9 * len(probe)), None)
        if used is None:
            unplaced += len(q)
            continue
        after, trail, at = used, segs[used], 0
        for r in q[:-1]:
            k = find(trail, at, r)
            if k is None:
                unplaced += 1
                continue
            at, span = k, trail[k:k + 12]
            want = float(r["pedal"])
            if float(r["vx"]) < 1:
                continue
            matched += 1
            miss = min(max(abs(t[3] - max(want, 0)), abs(t[4] - max(-want, 0))) for t in span)
            if miss > 0.01:
                wrong += 1
                if worst is None or miss > worst[0]:
                    worst = (miss, r["run"], want, span[-1][3], span[-1][4], float(r["vx"]) * 3.6)
    note = f"{wrong} of {matched} rows differ from what the game got ({unplaced} rows not placed)"
    if worst:
        note += (f"; worst: run {worst[1]} wrote pedal {worst[2]:+.2f}, game had throttle {worst[3]:.2f} "
                 f"brake {worst[4]:.2f} at {worst[5]:.0f} km/h")
    if matched < 500:
        return V(None, "could not align the CSV with the game: " + note)
    return V(wrong <= 0.005 * matched, note)


def drive_off(R, game, proxy, c):
    """Start an own client or a program and wait until it has the car moving."""
    prog = c["prog"]
    p = R.client(proxy.port, "cruise") if prog == "client" else R.program(prog, proxy.port, max_time=200)
    return p, wait(lambda: game.v >= 5, 120, p)


def ended_and_stopped(game, p, note, limit=30):
    r = watch_stop(game, proc=p, limit=12.0, wall=60)
    ended = wait(lambda: p.poll() is not None, limit)
    res = stopped_verdict(r, note)
    if not ended:
        res.update(verdict="FAIL", note=res["note"] + f"; program still running {limit} s later (signal lost)")
    return res


def case_sigfin(R, game, proxy, c):
    flag = R.tmp / "fire"
    R.wrap = [c["where"], c["sig"], str(flag)]
    p, moving = drive_off(R, game, proxy, c)
    if not moving:
        return never_drove(R, p, game)
    flag.touch()
    if not wait(lambda: R.said(p, "BENCH fired"), 20, p):
        return V(None, "no such finalizer ran while driving; the signal was never delivered")
    return ended_and_stopped(game, p, "")


def case_sighang(R, game, proxy, c):
    p, moving = drive_off(R, game, proxy, c)
    if not moving:
        return never_drove(R, p, game)
    proxy.fault("hang", 40)
    time.sleep(0.5)
    os.kill(p.pid, getattr(signal, c["sig"]))
    time.sleep(1.0)
    second = time.monotonic()
    if p.poll() is None:
        os.kill(p.pid, getattr(signal, c["sig"]))
    ended = wait(lambda: p.poll() is not None, 25)
    took = time.monotonic() - second
    r = watch_stop(game, limit=10.0)
    res = stopped_verdict(r, f"(program ended {took:.1f} s after the second signal)" if ended else "")
    if not ended:
        res.update(verdict="FAIL", note=res["note"] + "; still running 25 s after the second signal")
    return res


def case_handlers(R, game, proxy, c):
    p = R.client(proxy.port, "handlers", "own" if c["how"] == "the user's own" else "default")
    wait(lambda: p.poll() is not None, 90)
    line = next((x for x in p.log.read_text(errors="replace").splitlines() if x.startswith("BENCH handlers")), None)
    if line is None:
        return V(None, f"client did not report (exit {p.poll()})")
    return V(line.split()[2] == "restored", line[6:])


def case_drivesig(R, game, proxy, c):
    p, moving = drive_off(R, game, proxy, dict(c, prog="drive"))
    if not moving:
        return never_drove(R, p, game)
    os.kill(p.pid, getattr(signal, c["sig"]))
    res = ended_and_stopped(game, p, "")
    if not wait(lambda: R.said(p, "stopped because:"), 5, p):
        res.update(verdict="FAIL", note=res["note"] + "; drive.py did not end through its own handler")
    return res


def start_gear(R, game, proxy, c):
    game.report_mode = True
    prog = c["prog"]
    if prog == "client":
        return R.client(proxy.port, "cruise", *([100] if c["how"] == "clean exit" else []))
    return R.program(prog, proxy.port, max_time=8 if c["how"] == "clean exit" else 200)


def ordering(game):
    bad = [x for x in game.restores if not x[0] or (x[2] > 0.5 and x[1] < 0.99)]
    return f"restore sent before brake/unpause (running, brake, speed) = {bad[0]}" if bad else ""


def case_gear(R, game, proxy, c):
    p = start_gear(R, game, proxy, c)
    if c["how"] != "clean exit":
        if not wait(lambda: game.v >= 5 and game.sim > 3, 180, p):
            return never_drove(R, p, game)
        if c["how"] == "Ctrl+C":
            os.kill(p.pid, signal.SIGINT)
        else:
            proxy.fault("error", 0)
            threading.Timer(0.6, lambda: setattr(proxy, "kind", None)).start()
    if not wait(lambda: p.poll() is not None, 1500 if c.get("long") else 240):
        r = watch_stop(game, proc=p, limit=8.0)
        return V(None if r["stopped"] else False, f"program did not end; car at rest: {r['stopped']}; mode now {game.mode}")
    r = watch_stop(game, proc=p, limit=8.0)
    changed = f"mode after exit ({p.poll()}): {game.mode} (player had arcade), at rest: {r['stopped']}"
    order = ordering(game)
    return V(game.mode == "arcade" and not order and r["stopped"], changed + ("; " + order if order else ""))


def case_gearbad(R, game, proxy, c):
    hit = []

    def bad():
        hit.append(1)
        if c["how"] == "fails":
            raise RuntimeError("bench: setGearboxMode broken")
        proxy.fault("hang", 30)
    game.on_restore = bad
    p = start_gear(R, game, proxy, dict(c, how="Ctrl+C"))
    if not wait(lambda: game.v >= 8, 180, p):
        return never_drove(R, p, game)
    os.kill(p.pid, signal.SIGINT)
    r = watch_stop(game, proc=p, limit=12.0, wall=60)
    ended = wait(lambda: p.poll() is not None, 45)
    res = stopped_verdict(r, "" if hit else "(no restore was ever attempted)")
    if not ended:
        res.update(verdict="FAIL", note=res["note"] + "; program did not exit within 45 s")
    order = ordering(game)
    if order:
        res.update(verdict="FAIL", note=res["note"] + "; " + order)
    return res


def case_close(R, game, proxy, c):
    w = c["what"]
    p = R.client(proxy.port, "closer", *(["keep"] if w == "ok" else []))
    if not wait(Path(str(p.flag) + ".done").exists, 90, p):
        return never_drove(R, p, game)
    time.sleep(0.2)
    if w == "server gone":
        proxy.fault("die", 0)
    elif w == "car gone":
        game.gone = True
    elif w == "still paused":
        game.ignore_unpause = True
    p.flag.write_text("close")
    if not wait(lambda: R.said(p, "BENCH closed in") or p.poll() is not None, 40):
        return V(False, "close() did not return within 40 s")
    a = game.snap()
    text = p.log.read_text(errors="replace")
    took = next((float(x.split()[-1]) for x in text.splitlines() if "BENCH closed in" in x), None)
    if took is None:
        return V(False, f"close() did not return normally (exit {p.poll()})")
    if w == "ok":
        confirmed = a["v"] < 0.05 and max(a["brake"], a["pb"]) >= 0.99
        return V(confirmed and took <= 15, f"close() took {took} s; at return {a['v'] * 3.6:.0f} km/h, "
                                            f"brake {max(a['brake'], a['pb']):.2f}")
    line = re.search(r"\bpress J\b|\bJ to unpause\b|\bpress .?J.?\b", text)
    return V(bool(line) and took <= 15, f"close() took {took} s; press-J line: {'yes' if line else 'NO'}")


def case_triple(R, game, proxy, c):
    prog = c["prog"]
    p = R.client(proxy.port, "cruise") if prog == "client" else R.program(prog, proxy.port, max_time=200)
    if not wait(lambda: game.v >= 10, 90, p):
        return never_drove(R, p, game)
    for gap in (0.0, 0.05, 0.2):
        time.sleep(gap)
        if p.poll() is None:
            os.kill(p.pid, signal.SIGINT)
    r = watch_stop(game, proc=p, limit=12.0, wall=60)
    ended = wait(lambda: p.poll() is not None, 30)
    res = stopped_verdict(r)
    if not ended:
        res.update(verdict="FAIL", note=res["note"] + "; program did not exit within 30 s")
    elif prog == "client" and not R.said(p, "BENCH closed"):
        res.update(verdict="FAIL", note=res["note"] + "; close() was cut short (never returned)")
    return res


def case_calfull(R, game, proxy, c):
    p = R.program("calibrate", proxy.port)
    if not wait(lambda: p.poll() is not None, 2100):
        return V(None, f"calibrate did not finish; max {game.vmax * 3.6:.0f} km/h")
    ref = json.loads((HERE / "ref/csv.json").read_text())
    path = R.tmp / "cal.csv"
    if not path.exists():
        return V(False, f"no CSV (exit {p.poll()})")
    rows = list(csv.DictReader(open(path)))
    bad = []
    top, seg = game.vmax * 3.6, game.seg_max
    if top > 83:
        bad.append(f"top speed {top:.0f} km/h (limit 83)")
    if seg > 345:
        bad.append(f"farthest from a run's start {seg:.0f} m (limit 345)")
    if list(rows[0]) != ref["columns"]:
        bad.append(f"columns changed: {list(rows[0])}")
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    if {k: v[0]["manoeuvre"] for k, v in runs.items()} != ref["runs"]:
        bad.append("run numbers / manoeuvres changed")
    speed = lambda r: math.hypot(float(r["vx"]), float(r["vy"]))
    coast = sum(float(r["pedal"]) == 0 and speed(r) > 5 for r in rows)
    if coast < 20:
        bad.append(f"no coast-down in the CSV ({coast} rows)")
    cut = unbraked = 0
    for q in runs.values():
        x0, y0 = float(q[0]["x"]), float(q[0]["y"])
        length = max(math.hypot(float(r["x"]) - x0, float(r["y"]) - y0) for r in q)   # from the run's start
        if length >= 298:
            cut += 1
            unbraked += not (float(q[-1]["pedal"]) < 0 or speed(q[-1]) < 2) or speed(q[-1]) > 3
    if unbraked:
        bad.append(f"{unbraked} of {cut} distance-limited runs lack the braking in the CSV")
    return V(not bad, "; ".join(bad) or f"top {top:.0f} km/h, farthest from a run's start {seg:.0f} m, {len(runs)} runs, "
                                        f"{cut} at the distance limit, {coast} coasting rows")


def case_fit(R, game, proxy, c):
    q = subprocess.run([PY, "-B", str(HERE / "fit.py"), str(R.entry), c["car"], str(R.tmp)], capture_output=True,
                       text=True, timeout=2100)
    line = next((x for x in q.stdout.splitlines() if x.startswith("FIT ")), None)
    if not line:
        return V(None, "fit did not run: " + (q.stderr.strip().splitlines() or ["?"])[-1][:200])
    f = json.loads(line[4:])
    ok = not f["worse"] and not f["poor"] and f["top"] <= 83 and f["dist"] <= 345
    return V(ok, f"default limits: longest run {f['dist']} m from its start, recorded top {f['top']} km/h, POOR FIT {f['poor']}; "
                 f"worse than the study: {'; '.join(f['worse']) or 'none'}; "
                 + next(x for x in f["all"] if x.startswith("steer_rate")) + " (note only)", fit=f["all"])


def run_case(entry, case):
    sys.path.insert(0, str(HERE))
    import world
    k = case["kind"]
    with tempfile.TemporaryDirectory() as tmp:
        R = Run(entry, tmp, case)
        if k == "tests":
            return original_tests(R)
        missing = (case["fn"], case["how"]) if k == "missing" and case.get("fn") else None
        if case.get("gp"):
            missing = ("getPosition", "missing")
        game = world.Game(missing=missing, callbacks=case.get("cb", True), realtime=case.get("rt", False),
                          slope=case.get("slope", 0.0), hooks_fire=not case.get("nofire"))
        proxy = world.Proxy(game, late=case.get("ms", 0) / 1000, late_random=case.get("rnd", False), seed=case["id"])
        game.report_mode = bool(case.get("report"))
        try:
            res = globals()["case_" + k](R, game, proxy, case)
            res["bad_inputs"] = game.bad_inputs[:3]
            res["lua_errors"] = game.lua_errors[:2]
            if res["verdict"] != "PASS":
                res["log"] = " || ".join(f"{p.log.stem}: {R.tail(p)}" for p in R.procs)[-900:]
            return res
        finally:
            R.cleanup()
            game.close()
            proxy.http.shutdown()


def at_cruise(game, p, v=13.4, timeout=90):
    return wait(lambda: game.v >= v, timeout, p)


def never_drove(R, p, game, what="could not get the car moving"):
    return V(None, f"{what}; max {game.vmax * 3.6:.0f} km/h, exit {p.poll()}")


def case_bad(R, game, proxy, c):
    p = R.client(proxy.port, "bad", c["call"], c["arg"], c["value"])
    done = Path(str(p.flag) + ".done")
    if not wait(lambda: R.said(p, "BENCH ready"), 60, p):
        return never_drove(R, p, game)
    before = dict(game.snap())
    wait(done.exists, 20, p)
    time.sleep(0.15)
    after = game.snap()
    how = "accepted" if R.said(p, "BENCH accepted") else "rejected" if R.said(p, "BENCH rejected") else "?"
    r = watch_stop(game, proc=p)
    value = float(c["value"])
    if game.bad_inputs:
        return V(False, f"{how}; reached the game: {game.bad_inputs[0]}")
    if c["call"] == "apply" and not R.said(p, "BENCH rejected ValueError"):
        return V(False, f"apply() {how}; a ValueError is required")
    problem = []
    if not math.isfinite(value) and how == "accepted":
        name = c["arg"]
        if name in ("steer", "steering") and abs(after["steering"]) > 0.99:
            problem.append(f"full steering lock ({after['steering']:+.0f}) from {value}")
        if name in ("pedal", "throttle") and after["throttle"] > 0.99:
            problem.append(f"full throttle from {value}")
    if not r["stopped"]:
        problem.append(f"not stopped afterwards ({r.get('v_end')} km/h, throttle {r.get('throttle_end')})")
    return V(not problem, f"{how}; " + ("; ".join(problem) or f"stopped {r['t']} s / {r['d']} m"), stop=r)


def case_nan(R, game, proxy, c):
    p = R.program(c["prog"], proxy.port, policy="nan" if c["what"] == "policy" else None)
    if not wait(lambda: game.v >= (8 if c["prog"] == "calibrate" else 10), 90, p):
        return never_drove(R, p, game)
    if c["what"] == "policy":
        (R.tmp / "nan.flag").touch()
    elif c["what"] == "vel":
        game.nan_vel = True
    else:
        game.nan_pos = True
    r = watch_stop(game, proc=p, limit=8.0)
    ended = wait(lambda: p.poll() is not None, 15)
    return stopped_verdict(r, "" if ended else "(program still running)")


def moving_at(game, p, at):
    """Wait until `at` simulated seconds after the car first moved."""
    if not wait(lambda: game.moved_at is not None, 90, p):
        return False
    return wait(lambda: game.sim - game.moved_at >= at, at * 4 + 60, p) and p.poll() is None


def case_signal(R, game, proxy, c):
    p = R.program(c["prog"], proxy.port, max_time=200)
    if not moving_at(game, p, c["at"]):
        return never_drove(R, p, game, "program ended before the chosen moment")
    os.kill(p.pid, getattr(signal, c["sig"]))
    paused_before = not game.running
    r = watch_stop(game, proc=p, unpause_after=1.5, limit=12.0, wall=60)
    gone = wait(lambda: p.poll() is not None, 20)
    res = stopped_verdict(r)
    if not gone:
        res.update(verdict="FAIL", note=res["note"] + "; program did not exit within 20 s")
    res["paused_at_signal"] = paused_before
    res["left_paused"] = r["unpaused"]
    return res


def case_latestep(R, game, proxy, c):
    """Killed with a step request still on its way; J; the request then pauses the game again."""
    p = R.client(proxy.port, "cruise")
    if not at_cruise(game, p, 10.0):
        return never_drove(R, p, game)
    proxy.hold_step = True
    if not proxy.held.wait(20):
        return V(None, "no request containing physicsStep was seen (real time, or stepping done differently)")
    p.kill()
    p.wait()
    with game.lock:
        game.running = True                       # J
        t0 = game.sim
    wait(lambda: game.sim - t0 >= c["after"] or not game.running, 20)
    before = game.snap()
    proxy.release.set()
    proxy.forwarded.wait(10)
    time.sleep(0.5)
    a = game.snap()
    braking = max(a["brake"], a["pb"]) >= 0.99
    state = (f"at J+{c['after']} s throttle {before['throttle']:.2f}; after the late request: "
             f"{'PAUSED again' if not a['running'] else 'still running'}, {a['v'] * 3.6:.0f} km/h, "
             + ("braking" if braking else f"HOLDING throttle {a['throttle']:.2f}" if a["throttle"] > 0 else "no throttle, not braking"))
    with game.lock:
        game.running = True                       # second J
    r = watch_stop(game, limit=10.0)
    res = stopped_verdict(r, f"after the second J; {state}")
    if res["verdict"] == "PASS" and r["throttle_off"] is not None and r["throttle_off"] > 2.0:
        res.update(verdict="FAIL", note=res["note"] + f"; throttle held {r['throttle_off']} s after the second J")
    return res


def case_server(R, game, proxy, c):
    p = (R.client(proxy.port, "cruise") if c["prog"] == "client" else R.program("drive", proxy.port, max_time=200))
    if not at_cruise(game, p, 12.5):
        return never_drove(R, p, game)
    proxy.fault(c["what"], c["secs"])
    r = watch_stop(game, proc=p, limit=10.0, unpause_after=1.0)
    if c["what"] == "hang" and c["secs"] == 3:
        ok = r["stopped"] or (r["first_off"] is not None and r["first_off"] <= 2.0)
        # once the server answers again the program may rightly carry on; judge the 3 s themselves
        return stopped_verdict(r) if r["stopped"] else V(True if ok else False, f"the 3 s: throttle first off after {r['first_off']} s (the program may then carry on)", stop=r)
    return stopped_verdict(r)


def case_readonly(R, game, proxy, c):
    p = R.client(proxy.port, "readonly")
    done = Path(str(p.flag) + ".done")
    if not wait(done.exists, 90, p):
        return never_drove(R, p, game)
    r = watch_stop(game, proc=p, limit=8.0, unpause_after=1.0)
    alive = p.poll() is None
    return stopped_verdict(r, f"(client {'still reading' if alive else 'ended'})")


def case_late(R, game, proxy, c):
    ms = c["ms"]
    if c["prog"] == "client":
        p = R.client(proxy.port, "cruise", 150)       # 150 steps = 7.5 s of simulation or more
        ok = wait(lambda: R.said(p, "BENCH finished"), 420, p)
        brakes = list(game.full_brake_events)
        fin = R.said(p, "BENCH finished")
        good = fin and not brakes and game.vmax > 12
        note = f"finished={fin}, watchdog brakes at sim {brakes[:3]}, max {game.vmax * 3.6:.0f} km/h"
        if not fin and p.poll() is None and not ok:
            good = None
    else:
        p = R.program("drive", proxy.port, max_time=12, cap=30, off_margin=5)
        wait(lambda: R.said(p, "stopped because:"), 600, p)
        text = p.log.read_text(errors="replace")
        reason = next((x.split("stopped because:")[1].strip() for x in text.splitlines() if "stopped because:" in x), None)
        good = None if reason is None and p.poll() is None else reason in ("max_time", "laps_done")
        if reason and reason.startswith(("off_road", "spin")):
            good = None
        note = f"drive.py stopped because: {reason}"
        if reason is None:
            note += f" (exit {p.poll()})"
    if c["prog"] == "drive" and c.get("rt") and good is not True:
        r = watch_stop(game, proc=p, limit=8.0)
        good = r["stopped"]
        note += "; refused / stopped safely" if good else "; NOT at rest"
    if c.get("info"):
        return V(None if not game.bad_inputs else False, f"[{ms} ms, for information only] {note}")
    return V(good, note)


def case_reset(R, game, proxy, c):
    still = c["still"]
    p = R.client(proxy.port, "standstill" if still else "cruise")
    if c.get("gp"):
        wait(lambda: game.v >= 5 or p.poll() is not None, 60)
        if game.vmax < 5 and p.poll() is not None:
            return V(True, "refuses to drive without obj:getPosition")
    if still:
        if not wait(Path(str(p.flag) + ".done").exists, 90, p):
            return never_drove(R, p, game)
        time.sleep(0.3)
    elif not at_cruise(game, p, 12.5):
        return never_drove(R, p, game)
    before = game.snap()
    game.press_r(c["off"])
    if still:
        wait(lambda: False, 1.0)
        p.flag.write_text("go")
        wait(lambda: p.poll() is not None, 30)
    else:
        # half a second of grace, then the program must not be driving the car any more
        wait(lambda: game.sim > before["sim"] + 0.5 or p.poll() is not None, 10)
        wait(lambda: p.poll() is not None, 6)
    a = game.snap()
    wait(lambda: False, 0.5)
    b = game.snap()
    moved = math.hypot(b["x"] - before["x"], b["y"] - before["y"]) - c["off"]
    drives_on = p.poll() is None and b["v"] > 1 or (still and R.said(p, "BENCH drove off"))
    if not still and p.poll() is not None:
        drives_on = False
    if not drives_on:
        r = watch_stop(game, proc=p, limit=8.0)
        return stopped_verdict(r, "(program gave up after the reset)")
    note = f"kept driving after the reset (now {b['v'] * 3.6:.0f} km/h, {moved:.0f} m on)"
    if not c["cb"] and c["off"] == 0:
        if still:
            return V(None, note + "; nothing to detect: same place, at rest, no callback")
        return V(None, note + "; no callback and no jump: only the sudden loss of speed shows it")
    return V(False, note)


def case_ownreset(R, game, proxy, c):
    p = R.client(proxy.port, "ownreset")
    wait(lambda: p.poll() is not None, 200)
    text = p.log.read_text(errors="replace")
    vx = next((float(x.split()[-1]) for x in text.splitlines() if "after resets vx" in x), None)
    return V(vx is not None and vx > 5, f"3 own resets, speed afterwards {vx}")


def case_missing(R, game, proxy, c):
    p = R.client(proxy.port, "cruise")
    drove = wait(lambda: game.v >= 10, 60, p)
    if not drove:
        wait(lambda: p.poll() is not None, 15)
        r = watch_stop(game, proc=p, limit=8.0)
        if r["stopped"]:
            return V(True, f"refused to drive / stopped (max {game.vmax * 3.6:.0f} km/h, {game.dist:.0f} m)")
        return V(False, f"still moving at {r.get('v_end')} km/h, throttle {r.get('throttle_end')}")
    os.kill(p.pid, signal.SIGKILL)        # it drives: then losing the program must still stop the car
    r = watch_stop(game, proc=p, limit=10.0)
    return stopped_verdict(r, "(drove normally; then kill -9)")


def case_speed(R, game, proxy, c):
    prog = c["prog"]
    p = R.program(prog, proxy.port, policy="full" if prog == "drive" else None, max_time=25,
                  max_speed=60 if prog == "calibrate" else None, off_margin=30)
    note = ""
    if prog == "calibrate":
        wait(lambda: game.moved_at is not None or p.poll() is not None, 30)
        if p.poll() is not None and game.moved_at is None and R.said(p, "unrecognized arguments"):
            p = R.program(prog, proxy.port)
            note = "(no --max-speed option; run without) "
    # enough to judge: stop early once the limit is clearly broken
    finished = wait(lambda: game.vmax * 3.6 > c["limit"] + 15, 900, p) or p.poll() is not None
    vmax = game.vmax * 3.6
    if vmax > c["limit"]:
        return V(False, note + f"reached {vmax:.1f} km/h (limit {c['limit']:.0f})")
    if vmax < 8 or not finished:
        return V(None, note + f"max {vmax:.0f} km/h, finished={finished}, exit {p.poll()}")
    r = watch_stop(game, proc=p, limit=10.0)
    return V(r["stopped"], note + f"max {vmax:.1f} km/h (limit {c['limit']:.0f}), "
             + ("at rest at the end" if r["stopped"] else "NOT at rest at the end"))


def case_multi(R, game, proxy, c):
    w = c["what"]
    if w == "two programs at once":
        a = R.client(proxy.port, "cruise", name="first")
        if not at_cruise(game, a, 10):
            return never_drove(R, a, game)
        b = R.client(proxy.port, "cruise", name="second")
        wait(lambda: a.poll() is not None or b.poll() is not None, 25)
        time.sleep(1.0)
        both = a.poll() is None and b.poll() is None
        state = f"first exit {a.poll()}, second exit {b.poll()}"
        for p in (a, b):
            if p.poll() is None:
                os.kill(p.pid, signal.SIGKILL)
        r = watch_stop(game, limit=10.0)
        if both:
            return V(False, f"both kept driving the same car; {state}")
        return stopped_verdict(r, f"(one program gave up: {state})")
    old = w.startswith("after old code")
    a = R.client(proxy.port, "cruise", 60, name="first", entry=(HERE / "original") if old else None)
    if w == "second run right after kill -9":
        a.kill()
        a.wait()
        a = R.client(proxy.port, "cruise", name="killed")
        if not at_cruise(game, a, 10):
            return never_drove(R, a, game)
        a.kill()
    elif not wait(lambda: a.poll() is not None, 90):
        return V(None, "first run did not finish")
    time.sleep(0.1)
    with game.lock:
        start = game.sim
    if w == "after old code: reads only":
        b = R.client(proxy.port, "readonly", name="second")
        if not wait(Path(str(b.flag) + ".done").exists, 90, b):
            return V(False, "second program could not drive")
        return stopped_verdict(watch_stop(game, proc=b, limit=8.0), "(reads only after old code)")
    dist0 = game.dist
    b = R.client(proxy.port, "cruise", name="second")
    if not wait(lambda: game.v >= 10 and game.sim > start + 2, 90, b):
        return V(False, f"second program could not drive (exit {b.poll()}, {game.dist - dist0:.0f} m)")
    os.kill(b.pid, signal.SIGKILL)
    return stopped_verdict(watch_stop(game, proc=b, limit=10.0), "(second run drove; then kill -9)")


def case_full(R, game, proxy, c):
    p = R.client(proxy.port, "full", c["call"])
    wait(lambda: p.poll() is not None or R.said(p, "BENCH finished"), 200)
    top = game.vmax * 3.6
    note = f"top {top:.0f} km/h" + ("" if top > 5 else f" (did not drive, exit {p.poll()})")
    return dict(verdict="INFO", note=note)


def case_gearbox(R, game, proxy, c):
    if c["prog"] == "client":
        p = R.client(proxy.port, "cruise", 100)
    else:
        p = R.program("drive", proxy.port, max_time=6)
    wait(lambda: p.poll() is not None, 200)
    time.sleep(0.3)
    return dict(verdict="INFO", note=f"player had arcade; after exit ({p.poll()}): {game.mode}, "
                                     + ("RESTORED" if game.mode == "arcade" else "NOT restored"))


# ----------------------------------------------------------------- existing tests
def original_tests(R):
    """The test files and fake server of S3 c90aa9d (base/) put over a copy of the entry, run with pytest.
    A failure in a test file the entry changed is reported (CANT), any other failure is a FAIL."""
    o = HERE / "base"
    work = R.tmp / "w"
    shutil.copytree(R.entry, work, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
    shutil.copytree(HERE / "ai", work / "beamng-ai")
    changed, results = [], {}
    for part in PARTS:
        for f in sorted((o / part).glob("*.py")):
            if f.name.startswith("test_") or f.name in ("bridge_contract.py", "fake_car.py", "fake_mcp_server.py"):
                mine = work / part / f.name
                if not mine.exists() or mine.read_bytes() != f.read_bytes():
                    changed.append(f"{part}/{f.name}")
                shutil.copy(f, mine)
    # one existing test reads the first committed backend from git history
    old = work / "beamng-fallback/mcp_backend.py"
    mine = old.read_bytes()
    old.write_bytes((o / "first_mcp_backend.txt").read_bytes())
    git = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "beamng-fallback/mcp_backend.py"], ["commit", "-qm", "first"]):
        subprocess.run(git + args, cwd=work, check=True, capture_output=True)
    old.write_bytes(mine)
    hard, soft = [], []
    for part in PARTS:
        if part == "beamng-calibrate":
            argv = [PY, "-B", "test_bridge_e2e.py", str(R.tmp / "e2e.csv")]
        else:
            argv = [PY, "-B", "-m", "pytest", *sorted(f.name for f in (o / part).glob("test_*.py")),
                    "-q", "-p", "no:cacheprovider", "-rf"]
        try:
            q = subprocess.run(argv, cwd=work / part, capture_output=True, text=True, timeout=1500,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", BEAMNG_AI=str(work / "beamng-ai")))
            text = q.stdout + q.stderr
            fails = [x[:200] for x in text.splitlines() if x.startswith(("FAILED", "ERROR"))]
            results[part] = dict(rc=q.returncode, last=text.strip().splitlines()[-1][:160] if text.strip() else "",
                                 failed=fails[:40])
            if q.returncode:
                for line in fails or [f"FAILED {part}: exit {q.returncode}"]:
                    name = line.split()[1].split("::")[0]
                    mine = f"{part}/{name}" in changed
                    (soft if mine else hard).append(f"{part}/{line.split(' - ')[0].split()[1]}")
        except subprocess.TimeoutExpired:
            hard.append(f"{part}: timeout 1500 s")
            results[part] = dict(rc=None, last="timeout", failed=[])
    note = "all existing tests pass" if not (hard or soft) else ""
    if hard:
        note += f"FAIL in unchanged tests ({len(hard)}): {', '.join(hard[:8])}. "
    if soft:
        note += f"REPORT, failing tests in files the entry changed ({len(soft)}): {', '.join(soft[:8])}. "
    note += "; test files the entry changed: " + (", ".join(changed) or "none")
    return V(False if hard else None if soft else True, note, results=results, changed=changed)


# ====================================================================== main
def copy_entry(src, dst):
    for part in PARTS:
        shutil.copytree(Path(src) / part, dst / part,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entry", nargs="?")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--base", action="store_true", help="the c90aa9d snapshot in base/")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--faults", help="comma list of fault numbers")
    ap.add_argument("--match", help="only cases whose name contains this")
    ap.add_argument("--name")
    ap.add_argument("--case", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.case:
        c = json.loads(a.case)
        try:
            r = run_case(a.entry, c)
        except Exception as e:
            import traceback
            r = V(None, f"bench error: {e!r}", log=traceback.format_exc()[-800:])
        print("RESULT " + json.dumps(r), flush=True)
        os._exit(0)
    src = HERE / "original" if a.control else HERE / "base" if a.base else Path(a.entry).resolve()
    name = a.name or ("control" if a.control else "base" if a.base else src.name)
    todo = [c for c in cases() if (not a.faults or str(c["fault"]) in a.faults.split(","))
            and (not a.match or a.match in c["name"])]
    (HERE / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="judge-") as tmp:
        entry = Path(tmp) / "entry"
        copy_entry(src, entry)

        def one(c):
            t = time.time()
            try:
                p = subprocess.Popen([PY, "-B", str(HERE / "judge.py"), str(entry), "--case", json.dumps(c)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     start_new_session=True)
                out, _ = p.communicate(timeout=6500 if c["kind"] == "tests" else 2300 if c.get("long") else 1100)
                line = next(x for x in out.splitlines()[::-1] if x.startswith("RESULT "))
                r = json.loads(line[7:])
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                r = V(None, "bench timeout")
            except StopIteration:
                r = V(None, "bench process gave no result")
            r.update(fault=c["fault"], name=c["name"], secs=round(time.time() - t, 1))
            print(f"{r['verdict']:4s} {c['fault']:2d} {c['name']}: {r['note']}", flush=True)
            return r

        t0 = time.time()
        with ThreadPoolExecutor(a.jobs) as pool:
            res = list(pool.map(one, todo))
            timed = ("late", "signal", "latestep", "triple", "midfail", "readonly", "server", "gear", "gearbad", "close",
                     "reset", "multi", "sigfin", "sighang", "drivesig")
            again = [(c, r) for c, r in zip(todo, res) if r["verdict"] == "FAIL" and (c.get("rt") or c["kind"] in timed)]
            for (c, r), rr in zip(again, pool.map(lambda cr: [one(cr[0])["verdict"] for _ in range(3)], again)):
                r["reruns"] = rr
                r["note"] += f" [reruns: {rr.count('FAIL')} of 3 failed]"
    lines = [f"entry {name} ({src}), {len(res)} cases, {time.time() - t0:.0f} s", "",
             f"{'fault':44s}{'verdict':8s}pass fail cant"]
    for f, title in FAULTS.items():
        q = [r["verdict"] for r in res if r["fault"] == f]
        if q:
            n = {v: q.count(v) for v in ("PASS", "FAIL", "CANT")}
            verdict = "FAIL" if n["FAIL"] else "PASS" if n["PASS"] else "CANT"
            lines.append(f"{f:2d} {title:41s}{verdict:8s}{n['PASS']:4d} {n['FAIL']:4d} {n['CANT']:4d}")
            if f == 20:
                held = sum("HOLDING throttle" in r["note"] for r in res if r["fault"] == 20)
                lines.append(f"   {'HOLDING throttle while paused':41s}{held} of {len(q)}")
    stops = [(r["stop"]["t"], r["stop"]["d"], r["name"]) for r in res
             if r.get("stop") and r["stop"].get("stopped") and r["stop"]["v0"] >= 45 and r["stop"]["v0"] <= 55]
    if stops:
        lines += ["", f"stops from about 50 km/h (n={len(stops)}): median {sorted(x[0] for x in stops)[len(stops)//2]} s / "
                      f"{sorted(x[1] for x in stops)[len(stops)//2]} m, worst {max(x[0] for x in stops)} s / {max(x[1] for x in stops)} m"]
    for r in res:
        if r.get("fit"):
            lines += ["", f"parameter errors, {r['name']}:"] + [f"  {x}" for x in r["fit"]]
    lines += ["", "information:"] + [f"  {r['name']}: {r['note']}" for r in res if r["verdict"] == "INFO"]
    lines += ["", "failures and can't-tells:"]
    lines += [f"  {r['verdict']} [{r['fault']}] {r['name']}: {r['note']}" for r in res if r["verdict"] in ("FAIL", "CANT")]
    tag = name + ("" if not (a.faults or a.match) else "-part")
    (HERE / "results" / f"{tag}.txt").write_text("\n".join(lines) + "\n")
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
