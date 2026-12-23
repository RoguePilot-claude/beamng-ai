"""Summarise a drive.py log. Standard library only.

    python analyze_log.py drive_log.csv [more.csv ...]
"""
import csv
import math
import statistics
import sys

TAIL_SECONDS = 1.5


def num(row, key):
    """Value as float, or None if the column is missing or empty."""
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def column(rows, key):
    return [v for v in (num(r, key) for r in rows) if v is not None]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def analyze(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    drive = [r for r in rows if r["step"] != "stop"]
    out = {"ticks": len(drive)}

    offsets = [abs(v) for v in column(drive, "lateral_offset")]
    if offsets:
        out["mean_offset_m"] = statistics.fmean(offsets)
        out["rms_offset_m"] = math.sqrt(statistics.fmean(v * v for v in offsets))
        out["p95_offset_m"] = percentile(offsets, 0.95)
        out["max_offset_m"] = max(offsets)
        out["half_width_m"] = column(drive, "half_width")[0]

    speeds = [math.hypot(num(r, "vx"), num(r, "vy")) * 3.6 for r in drive
              if num(r, "vx") is not None]
    if speeds:
        out["mean_speed_kmh"], out["max_speed_kmh"] = statistics.fmean(speeds), max(speeds)

    times = column(drive, "time")
    duration = times[-1] - times[0] if len(times) > 1 else 0.0
    out["duration_s"] = duration

    steer = column(drive, "act_steer")
    steps = [b - a for a, b in zip(steer, steer[1:])]
    if steps:
        out["steer_mean_step"] = statistics.fmean(abs(v) for v in steps)
        out["steer_max_step"] = max(abs(v) for v in steps)
        # direction changes of the steering, ignoring jitter below 0.02
        moving = [v > 0 for v in steps if abs(v) > 0.02]
        changes = sum(a != b for a, b in zip(moving, moving[1:]))
        out["steer_reversals_per_s"] = changes / duration if duration else 0.0

    # wall-clock spacing of ticks; older logs do not have these columns
    wall = column(drive, "wall_time")
    gaps = [(b - a) * 1000 for a, b in zip(wall, wall[1:])]
    if gaps:
        out["tick_median_ms"] = statistics.median(gaps)
        out["tick_p95_ms"] = percentile(gaps, 0.95)
        out["tick_max_ms"] = max(gaps)
    counts = column(drive, "overruns")
    if counts:
        out["overruns"] = int(counts[-1])

    out["stops"] = []
    for i, row in enumerate(rows):
        if row["step"] == "stop" or not row.get("stop_reason"):
            continue
        history = [r for r in rows[:i + 1] if r["step"] != "stop"]
        t_end = next((num(r, "time") for r in reversed(history) if num(r, "time") is not None), None)
        last = [r for r in history
                if num(r, "time") is None or (t_end is not None
                                              and num(r, "time") >= t_end - TAIL_SECONDS - 1e-6)]
        braking = []
        for r in rows[i + 1:]:
            if r["step"] != "stop":
                break
            braking.append(r)
        stop = {"reason": row["stop_reason"], "last": last, "braking_ticks": len(braking)}
        if braking:
            points = [(num(r, "x"), num(r, "y")) for r in [row, *braking] if num(r, "x") is not None]
            stop["braking_m"] = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
            stop["final_speed_kmh"] = 3.6 * math.hypot(num(braking[-1], "vx"), num(braking[-1], "vy"))
        out["stops"].append(stop)
    return out


TAIL_COLUMNS = (("time", "time", 8, 2), ("vx", "vx", 7, 2), ("vy", "vy", 6, 2), ("r", "r", 6, 2),
                ("lateral_offset", "offset", 7, 2), ("heading_error", "herr", 6, 2),
                ("delta", "delta", 6, 3), ("act_steer", "steer", 6, 2), ("sent_steer", "sent", 6, 2),
                ("act_pedal", "pedal", 6, 2), ("sent_pedal", "sent", 6, 2))


def report(s):
    def have(*keys):
        return all(k in s for k in keys)

    print(f"{s['ticks']} ticks, {s['duration_s']:.1f} s")
    if have("max_offset_m"):
        print(f"lateral offset: mean {s['mean_offset_m']:.2f}, rms {s['rms_offset_m']:.2f}, "
              f"95% {s['p95_offset_m']:.2f}, max {s['max_offset_m']:.2f} m "
              f"(road half width {s['half_width_m']:.2f} m)")
    if have("max_speed_kmh"):
        print(f"speed: mean {s['mean_speed_kmh']:.1f}, max {s['max_speed_kmh']:.1f} km/h")
    if have("steer_mean_step"):
        print(f"steering: mean change per tick {s['steer_mean_step']:.3f}, "
              f"largest {s['steer_max_step']:.3f}, "
              f"{s['steer_reversals_per_s']:.1f} direction changes/s")
    if have("tick_median_ms"):
        print(f"tick interval: median {s['tick_median_ms']:.1f}, 95% {s['tick_p95_ms']:.1f}, "
              f"max {s['tick_max_ms']:.1f} ms; overruns: {s.get('overruns', 'not logged')}")
    else:
        print("tick timing: not in this log")
    if not s["stops"]:
        print("no stop recorded (the log was cut off)")
    for stop in s["stops"]:
        print(f"\nSTOP: {stop['reason']}")
        print(" ".join(f"{title:>{width}}" for _, title, width, _ in TAIL_COLUMNS))
        for row in stop["last"]:
            print(" ".join(f"{num(row, key):{width}.{places}f}" if num(row, key) is not None
                           else f"{'-':>{width}}" for key, _, width, places in TAIL_COLUMNS))
        if "braking_m" in stop:
            print(f"braking: {stop['braking_ticks']} ticks, {stop['braking_m']:.1f} m, "
                  f"last read speed {stop['final_speed_kmh']:.1f} km/h")
        else:
            print("braking: no state was read after the stop")


def main(argv=None):
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        raise SystemExit(__doc__)
    for path in paths:
        print(f"== {path}")
        report(analyze(path))


if __name__ == "__main__":
    main()
