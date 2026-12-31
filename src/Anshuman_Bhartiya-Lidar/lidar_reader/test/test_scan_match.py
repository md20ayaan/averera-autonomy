import math

import numpy as np

from lidar_reader.scan_match import build_map, transform, wrap

# A 5 x 4 m room with a cupboard and a box.
CORNERS = [
    [(-2, -1.5), (3, -1.5), (3, 2.5), (1.8, 2.5), (1.8, 1.9), (0.6, 1.9), (0.6, 2.5), (-2, 2.5)],
    [(1.6, -0.7), (2.1, -0.7), (2.1, -0.2), (1.6, -0.2)],
]
WALLS = np.array([(a, b) for c in CORNERS for a, b in zip(c, c[1:] + c[:1])], dtype=float)


def scan_from(pose, rng, beams=720):
    a = np.linspace(-math.pi, math.pi, beams, endpoint=False)
    d = np.column_stack([np.cos(a + pose[2]), np.sin(a + pose[2])])
    best = np.full(beams, np.inf)
    for p, q in WALLS:
        e, w = q - p, p - pose[:2]
        den = d[:, 0] * e[1] - d[:, 1] * e[0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (w[0] * e[1] - w[1] * e[0]) / den
            u = (w[0] * d[:, 1] - w[1] * d[:, 0]) / den
        best = np.where((t > 0) & (u >= 0) & (u <= 1) & (t < best), t, best)
    r = best + rng.normal(0, 0.005, beams)
    keep = np.isfinite(best) & (rng.random(beams) > 0.1) & (r > 0.6)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])[keep]


def test_transform_quarter_turn():
    assert np.allclose(transform(np.array([[1.0, 0.0]]), (2, 3, math.pi / 2)), [[2, 4]])


def test_recovers_hand_motion():
    rng = np.random.default_rng(1)
    k = np.linspace(0, 1, 200)
    truth = np.column_stack([0.8 * np.sin(math.pi * k), 0.5 * np.sin(2 * math.pi * k),
                             2 * math.pi * k])
    points, poses, skipped, used = build_map([scan_from(p, rng) for p in truth])
    assert skipped == 0 and len(used) == len(poses)
    assert np.hypot(*(poses - truth)[:, :2].T).max() < 0.05
    assert max(abs(wrap(a)) for a in (poses - truth)[:, 2]) < math.radians(1.5)
