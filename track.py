"""Track geometry: closed centreline polylines resampled at fixed spacing.

A track is points (N,2), tangent heading (N,), curvature (N,), half-width.
Procedural tracks are star-shaped polar curves, so they never self-intersect.
Later, tracks exported from BeamNG (road nodes) load through from_points().
"""
import json
import numpy as np

SPACING = 2.0  # metres between centreline samples
NARROW, TIGHT = 4.6, 20.0  # half-width and bend radius (m) below which a track counts as narrow / tight


def _resample_closed(pts, spacing=SPACING):
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(s[-1] / spacing), 16)
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def _smooth_closed(pts, passes=3):
    for _ in range(passes):
        pts = 0.25 * np.roll(pts, 1, axis=0) + 0.5 * pts + 0.25 * np.roll(pts, -1, axis=0)
    return pts


class Track:
    def __init__(self, points, half_width, name="track"):
        pts = _smooth_closed(_resample_closed(np.asarray(points, dtype=np.float64)))
        pts = _resample_closed(pts)
        self.points = pts
        self.n = len(pts)
        self.half_width = float(half_width)
        self.name = name
        d = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        self.heading = np.arctan2(d[:, 1], d[:, 0])
        dh = np.angle(np.exp(1j * (np.roll(self.heading, -1) - np.roll(self.heading, 1))))
        curv = dh / (2 * SPACING)
        # light smoothing so curvature observations aren't noisy
        for _ in range(4):
            curv = 0.25 * np.roll(curv, 1) + 0.5 * curv + 0.25 * np.roll(curv, -1)
        self.curvature = curv
        self.length = self.n * SPACING

    @classmethod
    def random(cls, rng, name=None):
        r0 = rng.uniform(90, 220)
        theta = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
        r = np.ones_like(theta)
        for k in range(2, 7):
            amp = rng.uniform(0, 0.28 / k ** 0.6)
            r += amp * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
        r = r0 * np.clip(r, 0.35, None)
        pts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
        if rng.random() < 0.5:
            pts = pts[::-1]  # clockwise and anticlockwise
        return cls(pts, rng.uniform(4.0, 6.5), name or f"rand{rng.integers(1e9)}")

    @property
    def min_radius(self):
        return 1.0 / np.abs(self.curvature).max()

    @property
    def narrow_tight(self):
        return self.half_width < NARROW and self.min_radius < TIGHT

    @classmethod
    def random_narrow_tight(cls, rng):
        """A random track with a 12-20 m bend (in its mirror image too) on a narrow road."""
        while True:
            t = cls.random(rng)
            t.half_width = float(rng.uniform(4.0, NARROW))
            if min(t.min_radius, t.mirrored().min_radius) >= 12 and t.narrow_tight and t.mirrored().narrow_tight:
                return t

    def mirrored(self):
        """Same track flipped left-right, so training sees equal lefts and rights."""
        return Track(self.points * [1, -1], self.half_width, self.name + "_mirror")

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(np.array(d["points"])[:, :2], d.get("half_width", 5.0), d.get("name", path))

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump({"name": self.name, "half_width": self.half_width,
                       "points": self.points.round(3).tolist()}, f)


def training_tracks(rng, n, narrow_tight=0.0):
    """n tracks, half of them mirror images; the given share is narrow with tight bends.

    0.0 draws exactly the tracks used for run1 and run2. The rest are ordinary random
    tracks, about 3% of which happen to be narrow and tight as well.
    """
    half = (n + 1) // 2
    k = int(round(half * narrow_tight))
    base = [Track.random(rng) for _ in range(half - k)] + [Track.random_narrow_tight(rng) for _ in range(k)]
    return base + [t.mirrored() for t in base]


class TrackBank:
    """Several tracks concatenated so vectorised cars can index any of them."""

    def __init__(self, tracks):
        self.tracks = tracks
        self.offset = np.cumsum([0] + [t.n for t in tracks])[:-1]
        self.size = np.array([t.n for t in tracks])
        self.points = np.concatenate([t.points for t in tracks])
        self.heading = np.concatenate([t.heading for t in tracks])
        self.curvature = np.concatenate([t.curvature for t in tracks])
        self.half_width = np.array([t.half_width for t in tracks])

    def idx(self, track_id, local):
        """Global array index for (track, local index), wrapping around the loop."""
        return self.offset[track_id] + np.mod(local, self.size[track_id])
