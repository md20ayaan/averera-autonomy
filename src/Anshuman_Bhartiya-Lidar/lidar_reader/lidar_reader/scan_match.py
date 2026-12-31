"""Join many 2D scans into one map by scan matching (point-to-line ICP).

A pose is (x, y, theta): where the LiDAR was, seen from the first scan.
"""
import math

import numpy as np
from scipy.spatial import cKDTree


def transform(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + np.asarray(pose[:2])


def thin(points, cell):
    """Keep one point per grid cell."""
    if len(points) == 0:
        return points
    _, keep = np.unique(np.floor(points / cell).astype(int), axis=0, return_index=True)
    return points[np.sort(keep)]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Reference:
    """Map points with the direction of the wall at each point."""

    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(points)
        _, idx = self.tree.query(points, k=min(8, len(points)))
        near = points[idx] - points[idx].mean(axis=1, keepdims=True)
        _, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near))
        self.normals = vectors[:, :, 0]


def icp(points, ref, pose, steps=(0.5, 0.3, 0.15, 0.08), iterations=8):
    """Move `pose` until `points` lie on the map. Returns (pose, matched fraction)."""
    pose = np.array(pose, dtype=float)
    for reach in steps:                       # start loose, finish strict
        for _ in range(iterations):
            world = transform(points, pose)
            dist, idx = ref.tree.query(world, distance_upper_bound=reach)
            ok = np.isfinite(dist)
            if ok.sum() < 20:
                return pose, 0.0
            p, n = world[ok], ref.normals[idx[ok]]
            error = np.einsum('ij,ij->i', n, p - ref.points[idx[ok]])
            rel = p - pose[:2]
            jac = np.column_stack([n, n[:, 1] * rel[:, 0] - n[:, 0] * rel[:, 1]])
            weight = 1.0 / (1.0 + (error / (0.3 * reach)) ** 2)
            step = np.linalg.solve((jac * weight[:, None]).T @ jac + 1e-6 * np.eye(3),
                                   -(jac * weight[:, None]).T @ error)
            pose += step
            if np.abs(step).max() < 1e-5:
                break
    dist, _ = ref.tree.query(transform(points, pose))
    return pose, float((dist < 0.08).mean())


def match(points, ref, guess):
    """Try the guess first, then nearby headings if it does not fit well."""
    best = icp(points, ref, guess)
    if best[1] < 0.75:
        for turn in (-10, 10, -20, 20, -35, 35):
            trial = icp(points, ref, (guess[0], guess[1], guess[2] + math.radians(turn)))
            if trial[1] > best[1] + 0.02:
                best = trial
    return best


def build_map(scans, min_match=0.55):
    """scans: list of (N, 2) arrays.

    Returns (map points, poses, skipped count, scans that match the poses).
    """
    pose = np.zeros(3)
    move = np.zeros(3)
    poses, keyframes, used, skipped = [pose.copy()], [scans[0]], [scans[0]], 0
    ref = Reference(thin(scans[0], 0.02))
    last_key = pose.copy()
    for scan in scans[1:]:
        small = thin(scan, 0.03)
        if len(small) < 30:
            skipped += 1
            continue
        new, score = match(small, ref, pose + move)
        if score < min_match:
            skipped += 1
            move[:] = 0.0
            continue
        move = np.array([*(new - pose)[:2], wrap(new[2] - pose[2])])
        pose = new
        poses.append(pose.copy())
        used.append(scan)
        moved = np.hypot(*(pose - last_key)[:2])
        if moved > 0.10 or abs(wrap(pose[2] - last_key[2])) > math.radians(5):
            keyframes.append(transform(scan, pose))
            ref = Reference(thin(np.vstack(keyframes), 0.02))
            last_key = pose.copy()
    return np.vstack(keyframes), np.array(poses), skipped, used
