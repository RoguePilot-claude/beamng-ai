"""Vectorised four-wheel vehicle model with load transfer ("twin-track" model).

Every quantity is an array of shape (N,) so thousands of cars step at once.
Body frame: x forward, y left, yaw anticlockwise positive. Wheel order FL, FR, RL, RR.

Modelled: Pacejka-style lateral tyre curve, friction circle per wheel, tyre load
sensitivity, longitudinal and lateral load transfer with a first-order lag
(stand-in for springs/dampers), roll-stiffness split front/rear, power limit,
brake bias, aero drag, rolling resistance, steering rate limit. When all motion
(forward, sideways and yaw) is below ~5 m/s it blends to a kinematic model, because
tyre slip maths is ill-conditioned near 0. vx is signed: a spun car slides backwards.
Optional: steering that is not proportional, and an engine with gears (drivetrain.py).
"""
import numpy as np

from drivetrain import Drivetrain

G = 9.81

# name: (base value, randomisation +/- fraction)
# Add new parameters at the END: each one's random draws depend on its position here.
PARAMS = {
    "mass":        (1450.0, 0.15),
    "yaw_k2":      (1.50,   0.10),   # Iz = mass * yaw_k2
    "lf":          (1.20,   0.08),   # CG to front axle (m)
    "lr":          (1.50,   0.08),   # CG to rear axle (m)
    "track":       (1.55,   0.05),   # track width (m)
    "cg_h":        (0.55,   0.20),   # CG height (m)
    "mu":          (1.00,   0.15),   # peak friction coefficient
    "B":           (10.0,   0.15),   # tyre stiffness factor
    "C":           (1.90,   0.05),   # tyre shape factor (>1: grip falls past peak)
    "load_sens":   (0.12,   0.40),   # grip lost per unit of extra load ratio
    "power":       (140e3,  0.30),   # W at the wheels (this and f_drive_max: only without a drivetrain)
    "f_drive_max": (7500.0, 0.20),   # N, low-speed traction/torque cap
    "brake_g":     (1.10,   0.15),   # max brake force / (m g)
    "brake_bias":  (0.65,   0.08),   # front share of braking
    "cda":         (0.75,   0.20),   # drag area (m^2)
    "crr":         (0.015,  0.30),   # rolling resistance coeff
    "roll_split":  (0.55,   0.15),   # front share of lateral load transfer
    "susp_tau":    (0.12,   0.40),   # load-transfer lag (s)
    "steer_max":   (0.55,   0.10),   # max road-wheel angle (rad)
    "steer_rate":  (1.60,   0.25),   # rad/s at the road wheels
    # E=0, fx_cap=0.98, drive_front=0 give the original tyre and drivetrain back
    "E":           (0.95,   0.04),   # tyre curvature: keeps grip in a slide (must stay <= 1)
    "fx_cap":      (0.92,   0.05),   # share of the friction circle drive/brake may use (TCS/ABS)
    "drive_front": (0.0,    0.0),    # share of drive at the front: 0 RWD, 1 FWD, ~0.4 AWD
    # 0 = wheels turn in proportion to the steering, on a rigid linkage
    "steer_curve": (0.0,    0.0),    # wheel angle = steer_max * s * (1 + steer_curve * (s^2 - 1))
    "steer_flex":  (0.0,    0.0),    # rad per m/s^2 the front tyres' self-aligning push turns the wheels back
}


# hard upper limits, whatever the randomisation scale
LIMITS = {"E": 1.0, "fx_cap": 0.99, "brake_bias": 1.0, "roll_split": 0.95}
SLOTS = 64  # random numbers drawn per car, so adding a parameter leaves the others unchanged


def tyre_holds(B, C, E):
    """True where the tyre still pushes the right way at 90 degrees of slip, its worst case."""
    ba = B * np.pi / 2
    return C * np.arctan(ba - E * (ba - np.arctan(ba))) < np.pi


def sample_params(n, rng=None, randomize=True, scale=1.0, params=None):
    """params: a fitted car laid out like PARAMS (see car.py); None = the built-in car."""
    assert len(PARAMS) <= SLOTS
    p = {}
    u = rng.uniform(-1, 1, (n, SLOTS)) if randomize and rng is not None else None
    for i, k in enumerate(PARAMS):
        base, frac = (params or PARAMS)[k]
        if u is not None:
            p[k] = base * (1.0 + scale * frac * u[:, i])
        else:
            p[k] = np.full(n, base)
        if k in LIMITS:
            p[k] = np.minimum(p[k], LIMITS[k])
    if params and u is not None:
        _redraw_bad_tyres(p, params, rng, scale)
    return p


def _redraw_bad_tyres(p, params, rng, scale):
    """A fitted car's wide ranges can combine into a tyre that reverses: draw those B, C, E again."""
    for _ in range(100):
        bad = np.flatnonzero(~tyre_holds(p["B"], p["C"], p["E"]))
        if not len(bad):
            return
        for k in ("B", "C", "E"):
            base, frac = params[k]
            p[k][bad] = np.minimum(base * (1.0 + scale * frac * rng.uniform(-1, 1, len(bad))), LIMITS.get(k, np.inf))
    for k in ("B", "C", "E"):
        p[k][bad] = params[k][0]  # car.py has checked that the centre values hold


def steer_for(delta, p):
    """Steering command that gives this road-wheel angle, before any flex (inverse of steer_curve)."""
    want = np.clip(delta / p["steer_max"], -1, 1)
    s, k = want, p["steer_curve"]
    if np.any(k):
        for _ in range(6):  # Newton; the curve always rises within car.py's limits
            s = np.clip(s - (s * (1 + k * (s * s - 1)) - want) / (1 + k * (3 * s * s - 1)), -1, 1)
    return s


class VehicleBatch:
    STATE = ("x", "y", "psi", "vx", "vy", "r", "delta", "axf", "ayf")

    def __init__(self, n, params, drivetrain=None):
        """drivetrain: settings for drivetrain.py, or None for the simple power limit."""
        self.n = n
        self.p = params
        self.drive = Drivetrain(n, drivetrain, params["mass"]) if drivetrain else None
        for k in self.STATE:
            setattr(self, k, np.zeros(n))

    def set_params(self, mask, new):
        for k in self.p:
            self.p[k][mask] = new[k]
        if self.drive:
            self.drive.set_mass(self.p["mass"])

    def _engine_updates(self, pedal, dt, substeps):
        """{substep: (throttle, brake, s covered)}: the engine needs fewer steps than the tyres."""
        count = min(substeps, max(1, int(np.ceil(dt / self.drive.STEP - 1e-9))))
        edges = np.ceil(np.arange(count + 1) * substeps / count - 1e-9).astype(int)
        out = {}
        for a, b in zip(edges[:-1], edges[1:]):
            q = pedal[a:b] if pedal.ndim == 2 else pedal
            gas, brake = np.minimum(np.maximum(q, 0), 1), np.minimum(np.maximum(-q, 0), 1)
            if pedal.ndim == 2:  # a command arriving part-way counts for its share
                gas, brake = gas.mean(0), brake.mean(0)
            out[a] = gas, brake, (b - a) * dt / substeps
        return out

    def step(self, steer_cmd, pedal, dt, substeps=5):
        """steer_cmd, pedal in [-1, 1]; pedal > 0 throttle, < 0 brake.

        Shape (N,), or (substeps, N) for commands that change within the step.
        """
        steer_cmd, pedal = np.asarray(steer_cmd), np.asarray(pedal)
        h = dt / substeps
        p = self.p
        m, L = p["mass"], p["lf"] + p["lr"]
        iz = m * p["yaw_k2"]
        tw2 = p["track"] / 2
        wx = np.stack([p["lf"], p["lf"], -p["lr"], -p["lr"]])
        wy = np.stack([tw2, -tw2, tw2, -tw2])
        fz_f = m * G * p["lr"] / L / 2
        fz_r = m * G * p["lf"] / L / 2
        fz0 = m * G / 4
        flexible = p["steer_flex"].any()
        updates = self._engine_updates(pedal, dt, substeps) if self.drive else {}

        for j in range(substeps):
            if j == 0 or steer_cmd.ndim == 2:
                st, pd = (steer_cmd[j], pedal[j]) if steer_cmd.ndim == 2 else (steer_cmd, pedal)
                throttle = np.clip(pd, 0, 1)
                brake = np.clip(-pd, 0, 1)
                st = np.clip(st, -1, 1)
                target = st * p["steer_max"] * (1 + p["steer_curve"] * (st * st - 1))
            goal = target
            if flexible:
                # the push grows with cornering and is gone once the front tyres slide (slip of 2.5 / B)
                slip = np.abs(self.delta - np.arctan2(self.vy + self.r * p["lf"], np.maximum(np.abs(self.vx), 1.0)))
                goal = target - p["steer_flex"] * self.ayf * np.maximum(1 - slip * p["B"] / 2.5, 0.0)
            self.delta += np.clip(goal - self.delta, -p["steer_rate"] * h, p["steer_rate"] * h)
            d = self.delta
            vx = self.vx
            # w = 1: tyre dynamics, 0: kinematic crawl. Uses total motion, so a slide or
            # spin stays dynamic until the tyres have actually slowed it
            motion = np.sqrt(vx ** 2 + self.vy ** 2 + p["yaw_k2"] * self.r ** 2)
            w = np.clip((motion - 2.0) / 3.0, 0.0, 1.0)
            rolling = np.clip(vx / 0.2, -1.0, 1.0)  # direction passive forces oppose, smooth at 0

            # wheel loads with lagged load transfer; ay > 0 (turning left) loads the right side
            dlong = m * self.axf * p["cg_h"] / L / 2
            dlat = m * self.ayf * p["cg_h"] / p["track"]
            dlf, dlr = dlat * p["roll_split"], dlat * (1 - p["roll_split"])
            fz = np.maximum(np.stack([fz_f - dlong - dlf, fz_f - dlong + dlf,
                                      fz_r + dlong - dlr, fz_r + dlong + dlr]), 0.0)
            mu = p["mu"] * np.clip(1 - p["load_sens"] * (fz / fz0 - 1), 0.5, 1.3)
            fmax = mu * fz

            # longitudinal: open diffs, bias-split brakes
            if self.drive:
                if j in updates:  # its force is then held until the next update
                    f_drive = self.drive.force(*updates[j][:2], vx, updates[j][2])
            else:
                f_drive = throttle * np.minimum(p["f_drive_max"], p["power"] / np.maximum(np.abs(vx), 1.0))
            f_brake = brake * p["brake_g"] * m * G * rolling
            bf = f_brake * p["brake_bias"] / 2
            br = f_brake * (1 - p["brake_bias"]) / 2
            ff = f_drive * p["drive_front"] / 2
            fr = f_drive * (1 - p["drive_front"]) / 2
            fx = np.stack([ff - bf, ff - bf, fr - br, fr - br])
            fx = np.clip(fx, -p["fx_cap"] * fmax, p["fx_cap"] * fmax)
            fy_cap = np.sqrt(np.maximum(fmax ** 2 - fx ** 2, 0.0))

            # lateral: slip angle in each wheel's own frame, valid rolling forwards or backwards
            vxw = vx - self.r * wy
            vyw = self.vy + self.r * wx
            steer = np.stack([d, d, np.zeros_like(d), np.zeros_like(d)])
            c, s = np.cos(steer), np.sin(steer)
            alpha = -np.arctan2(vyw * c - vxw * s, np.maximum(np.abs(vxw * c + vyw * s), 1.0))
            ba = p["B"] * alpha
            ba = ba - p["E"] * (ba - np.arctan(ba))
            fy = w * fy_cap * np.sin(p["C"] * np.arctan(ba))

            fxb, fyb = fx * c - fy * s, fx * s + fy * c
            resist = 0.6 * p["cda"] * vx * np.abs(vx) + p["crr"] * m * G * rolling
            ax = (fxb.sum(0) - resist) / m
            ay = fyb.sum(0) / m
            mz = (wx * fyb - wy * fxb).sum(0)

            # the body frame turns by r*h: rotate exactly (an Euler step inflates speed in a
            # spin); fades with fy, or a crawling turn would gain energy
            ca, sa = np.cos(w * self.r * h), np.sin(w * self.r * h)
            self.vx, self.vy = vx * ca + self.vy * sa + ax * h, self.vy * ca - vx * sa + ay * h
            self.r = self.r + mz / iz * h

            # pull towards kinematic rolling at walking pace, never harder than friction allows
            pull = 1 - w ** (h / 0.01)  # same rate whatever the step size
            r_k = self.vx * np.tan(d) / L
            grip = (1 - w) * p["mu"] * G * h
            grip_r = grip * np.sqrt(p["lf"] * p["lr"]) / p["yaw_k2"]
            e0 = self.vx ** 2 + self.vy ** 2 + p["yaw_k2"] * self.r ** 2
            self.vy = self.vy + np.clip(pull * (r_k * p["lr"] - self.vy), -grip, grip)
            self.r = self.r + np.clip(pull * (r_k - self.r), -grip_r, grip_r)
            # the pull may turn forward speed into sideways and yaw motion, but not create energy
            e1 = self.vx ** 2 + self.vy ** 2 + p["yaw_k2"] * self.r ** 2
            keep = np.where((w < 1) & (e1 > e0), np.sqrt(e0 / np.maximum(e1, 1e-12)), 1.0)
            self.vx, self.vy, self.r = self.vx * keep, self.vy * keep, self.r * keep

            k = h / p["susp_tau"]
            self.axf += (ax - self.axf) * k
            self.ayf += (ay - self.ayf) * k

            cp, sp = np.cos(self.psi), np.sin(self.psi)
            self.x += (self.vx * cp - self.vy * sp) * h
            self.y += (self.vx * sp + self.vy * cp) * h
            self.psi += self.r * h
