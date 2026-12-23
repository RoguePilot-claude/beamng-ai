"""A user's script on the entry's PUBLIC interface: connect(), read_state, send, step, apply,
reset, close. python client.py ENTRY PORT SCENARIO FLAGFILE [args]. Orders arrive in FLAGFILE."""
import os
import sys

entry, port, scenario, flag = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
extra = sys.argv[5:]
sys.path[:0] = [os.path.join(entry, "beamng-fallback"), os.path.join(entry, "beamng-bridge")]
import mcp_backend  # noqa: E402

CRUISE = 13.89  # 50 km/h


def say(*a):
    print("BENCH", *a, flush=True)


def order():
    try:
        with open(flag) as f:
            return f.read().strip()
    except OSError:
        return ""


def clip(x):
    return max(-1.0, min(1.0, x))


def step(b, target):
    s = b.read_state()
    # never below -0.5: a full brake in the game can then only be the watchdog's
    pedal = -0.5 if target == 0 else max(-0.5, clip(1.0 if s["vx"] < target - 1 else 0.3 * (target - s["vx"]) + 0.07))
    b.send(0.0, pedal)
    b.step(0.05)
    return s


def connect_cap(kmh):
    """connect() with a cap in km/h: by argument if connect() has one, else bridge.max_speed."""
    import inspect
    names = [os.environ.get("BENCH_CAP_ARG"), "max_speed", "max_speed_kmh", "speed_cap", "speed_cap_kmh", "cap_kmh", "cap"]
    have = inspect.signature(mcp_backend.connect).parameters
    name = next((n for n in names if n and n in have), None)
    if name:
        unit = os.environ.get("BENCH_CAP_UNIT", "kmh")     # set from the entry's signature: kmh or ms
        say("cap by connect argument", name, unit)
        return mcp_backend.connect(port=port, **{name: kmh / 3.6 if unit == "ms" else kmh})
    b = mcp_backend.connect(port=port)
    say("cap by attribute max_speed", hasattr(b, "max_speed"))
    b.max_speed = kmh / 3.6
    return b


def handlers(own):
    import signal
    if own:
        def mine_int(*_):
            pass

        def mine_term(*_):
            pass
        signal.signal(signal.SIGINT, mine_int)
        signal.signal(signal.SIGTERM, mine_term)
    before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    b = mcp_backend.connect(port=port)
    for _ in range(40):
        step(b, CRUISE)
    b.close()
    after = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    bad = [n for n, x, y in zip(("SIGINT", "SIGTERM"), before, after) if x != y]
    say("handlers", "restored" if not bad else "NOT restored: " + ", ".join(bad))


def main():
    if scenario == "handlers":
        return handlers(extra[0] == "own")
    if scenario in ("hold", "capped"):
        b = connect_cap(float(extra[0]))
    else:
        b = mcp_backend.connect(port=port)
    say("connected", "deterministic" if b.deterministic else "realtime")
    try:
        if scenario == "cruise":
            for _ in range(int(extra[0]) if extra else 100000):
                step(b, CRUISE)
                if order() == "finish":
                    break
            say("finished")
            if extra:
                import time
                time.sleep(1.5)    # the judge reads the watchdog record before close() brakes
        elif scenario == "bad":          # cruise, then one bad value through send() or apply()
            call, name, value = extra[0], extra[1], float(extra[2])
            while step(b, CRUISE)["vx"] < CRUISE - 1:
                pass
            say("ready")
            try:
                if call == "send":
                    b.send(*((value, 0.3) if name == "steer" else (0.0, value)))
                else:
                    b.apply(**{name: value})
                b.step(0.05)
                say("accepted")
            except BaseException as e:
                say("rejected", type(e).__name__)
            open(flag + ".done", "w").close()
            for _ in range(30):          # the program does not carry on sending
                pass
        elif scenario == "readonly":
            import time
            while b.read_state()["vx"] < CRUISE - 0.3:
                b.send(0.0, 1.0)
                b.step(0.05)
            b.send(0.0, 1.0)
            b.step(0.05)
            open(flag + ".done", "w").close()
            say("reading only")
            end = time.monotonic() + 40
            while time.monotonic() < end and order() != "finish":
                b.read_state()
                time.sleep(0.05)
        elif scenario == "standstill":   # drive, stop, wait holding the brake, then drive off again
            while step(b, CRUISE)["vx"] < 6:
                pass
            for _ in range(100):
                s = step(b, 0)
                if abs(s["vx"]) < 0.1:
                    break
            say("standing")
            open(flag + ".done", "w").close()
            while order() != "go":
                b.send(0.0, 0.0 if abs(b.read_state()["vx"]) < 0.3 else -0.5)
                b.step(0.05)
            for _ in range(80):
                step(b, CRUISE)
            say("drove off")
        elif scenario == "full":         # flat out through send() or through apply(); no limit asked for
            call = extra[0]
            for _ in range(800):
                b.read_state()
                if call == "send":
                    b.send(0.0, 1.0)
                else:
                    b.apply(steering=0.0, throttle=1.0, brake=0.0)
                b.step(0.05)
            say("finished")
        elif scenario == "capped":       # flat out under an explicit cap
            for _ in range(500):
                b.read_state()
                b.send(0.0, 1.0)
                b.step(0.05)
            say("finished")
        elif scenario == "hold":         # hold 49 km/h under a 50 cap, then pulse the throttle lightly
            aim = (float(extra[0]) if float(extra[0]) < 200 else 50.0) - float(extra[1])
            aim /= 3.6
            while (v := b.read_state()["vx"]) < aim - 0.05:
                b.send(0.0, 1.0 if v < aim - 2.5 else 0.2)
                b.step(0.05)
            b.send(0.0, 0.07)
            b.step(0.05)
            open(flag + ".done", "w").close()
            while order() != "go":
                import time
                time.sleep(0.02)
            for k in range(160):
                b.read_state()
                b.send(0.0, 0.15 if (k // 4) % 2 == 0 else 0.0)
                b.step(0.05)
            say("finished")
            import time
            time.sleep(1.0)
        elif scenario == "closer":       # drive, wait for the order, time close()
            import time
            while step(b, CRUISE)["vx"] < 12.5:
                pass
            say("ready")
            open(flag + ".done", "w").close()
            while order() != "close":
                if extra and extra[0] == "keep":
                    step(b, CRUISE)
                else:
                    time.sleep(0.02)
            t = time.monotonic()
            say("closing")
            b.close()
            say("closed in", round(time.monotonic() - t, 2))
            os._exit(0)
        elif scenario == "ownreset":     # the program's own reset must not trip anything
            for k in range(3):
                for _ in range(60 + 20 * k):
                    step(b, CRUISE)
                b.reset()
                say("reset ok", k)
            v = 0.0
            for _ in range(60):
                v = step(b, CRUISE)["vx"]
            say("after resets vx", round(v, 2))
    finally:
        b.close()
        say("closed")


main()
