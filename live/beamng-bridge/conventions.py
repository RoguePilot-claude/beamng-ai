"""Pure conversions between BeamNG's frames and the simulator's conventions (no BeamNG needed).

World: X, Y, Z-up, right-handed. psi = 0 along +x, anticlockwise positive.
Body: forward, left. Steer and road-wheel angle are LEFT positive.
"""

import math

import numpy as np


def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def body_axes(direction, up):
    """Unit (forward, left) world vectors from BeamNG's state 'dir' and 'up'."""
    f = np.asarray(direction, float)
    f = f / np.linalg.norm(f)
    left = np.cross(np.asarray(up, float), f)
    return f, left / np.linalg.norm(left)


def heading(direction):
    return math.atan2(direction[1], direction[0])


def yaw_rate(psi, t, prev_psi, prev_t, prev_r=0.0):
    """Backward difference of heading over SIMULATION time (lags by half a sample)."""
    if prev_psi is None or prev_t is None:
        return 0.0
    dt = t - prev_t
    if dt <= 1e-9:
        return prev_r
    return wrap_angle(psi - prev_psi) / dt


def cg_offset(cg_world, pos_world, direction, up):
    """CG position relative to the reference node, as (forward, left, up) metres."""
    f, left = body_axes(direction, up)
    d = np.asarray(cg_world, float) - np.asarray(pos_world, float)
    return float(d @ f), float(d @ left), float(d @ np.cross(f, left))


def state_at_cg(pos, vel, direction, up, r, offset):
    """x, y, vx, vy at the CG from the reference-node position and velocity."""
    f, left = body_axes(direction, up)
    lx, ly, lz = offset
    p = np.asarray(pos, float) + lx * f + ly * left + lz * np.cross(f, left)
    v = np.asarray(vel, float)
    # v_cg = v_ref + omega x r, yaw component only
    return {
        "x": float(p[0]),
        "y": float(p[1]),
        "vx": float(v @ f) - r * ly,
        "vy": float(v @ left) + r * lx,
    }


def body_accel(world_v, prev_world_v, dt, direction, up):
    """(ax, ay) from differentiated world velocity, so gravity is not included."""
    if prev_world_v is None or dt <= 1e-9:
        return 0.0, 0.0
    f, left = body_axes(direction, up)
    a = (np.asarray(world_v, float) - np.asarray(prev_world_v, float)) / dt
    return float(a @ f), float(a @ left)


def world_velocity(psi, vx, vy):
    """Horizontal world velocity from heading and body velocity."""
    c, s = math.cos(psi), math.sin(psi)
    return (vx * c - vy * s, vx * s + vy * c, 0.0)


def wheel_angle(axle, direction, up):
    """Road-wheel heading (left positive) from a wheel's axle vector, either way round."""
    f, left = body_axes(direction, up)
    a = np.asarray(axle, float)
    af, al = float(a @ f), float(a @ left)
    if al < 0:
        af, al = -af, -al
    return math.atan2(-af, al)


def clip(v, lo=-1.0, hi=1.0):
    v = float(v)
    if not math.isfinite(v):  # min/max would turn NaN into full lock or full throttle
        raise ValueError(f"non-finite command: {v}")
    return max(lo, min(hi, v))


def steer_to_beamng(steer, sign):
    """sign is -1 if BeamNG's +1 means right (expected), +1 if it means left."""
    return sign * clip(steer)


def pedal_to_inputs(pedal, vx, guard_reverse=False):
    """pedal in [-1, 1] -> BeamNG throttle, brake, parkingbrake.

    guard_reverse is for gearboxes that pick reverse when the brake is held at a
    standstill: below 0.5 m/s the parking brake is used instead of the pedal.
    """
    pedal = clip(pedal)
    out = {"throttle": max(pedal, 0.0), "brake": max(-pedal, 0.0), "parkingbrake": 0.0}
    if guard_reverse and pedal < 0 and vx < 0.5:
        out["brake"], out["parkingbrake"] = 0.0, -pedal
    return out


def road_edges_to_track(edges):
    """BeamNG edges [{left, middle, right}] -> (Nx2 centreline, widths)."""
    mid = np.array([e["middle"][:2] for e in edges], float)
    width = np.array(
        [math.dist(e["left"][:2], e["right"][:2]) for e in edges], float
    )
    return mid, width


def chain_roads(segments, reverse=False):
    """Join centreline segments, given in driving order, flipping each to fit.

    Returns (points, gaps): gaps[i] is the jump between segment i and i+1.
    The direction of the first segment is chosen to meet the second.
    """
    segs = [np.asarray(s, float) for s in segments]
    if len(segs) > 1:
        a, b = segs[0], segs[1]
        near = lambda p: min(np.linalg.norm(p - b[0]), np.linalg.norm(p - b[-1]))
        if near(a[0]) < near(a[-1]):
            segs[0] = a[::-1]
    pts, gaps = segs[0], []
    for s in segs[1:]:
        if np.linalg.norm(pts[-1] - s[-1]) < np.linalg.norm(pts[-1] - s[0]):
            s = s[::-1]
        gaps.append(float(np.linalg.norm(pts[-1] - s[0])))
        pts = np.vstack([pts, s])
    if reverse:
        pts, gaps = pts[::-1], gaps[::-1]
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.05]
    return pts[keep], gaps


def close_loop(points, half_width):
    """Return (points, end_gap, closed). Drops a repeated final point."""
    pts = np.asarray(points, float)
    gap = float(np.linalg.norm(pts[0] - pts[-1]))
    step = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    closed = gap <= max(2 * half_width, 2 * step)
    if len(pts) > 3 and gap < 0.25 * step:
        pts = pts[:-1]
    return pts, gap, closed
