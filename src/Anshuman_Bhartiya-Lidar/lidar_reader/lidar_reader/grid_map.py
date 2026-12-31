"""Turn matched scans into an occupancy grid, like the maps SLAM tools draw.

For every beam, the cells it passed through are free and the cell it hit is
occupied. Each cell then goes with what the beams said about it.
"""
import math
import os

import numpy as np

from lidar_reader.scan_match import transform

FREE, OCCUPIED, UNKNOWN = 254, 0, 205      # the values ROS map files use


def build_grid(scans, poses, resolution=0.03, margin=0.3, min_hits=2, hit_ratio=0.2):
    """Returns (grid, origin). grid[row, col] is the cell at y=row, x=col."""
    world = [transform(s, p) for s, p in zip(scans, poses)]
    everything = np.vstack(world + [poses[:, :2]])
    origin = everything.min(axis=0) - margin
    cols, rows = np.ceil((everything.max(axis=0) + margin - origin) / resolution).astype(int)
    hits = np.zeros(rows * cols, dtype=int)
    passes = np.zeros(rows * cols, dtype=int)

    def cell(points):
        c = np.floor((points - origin) / resolution).astype(int)
        return c[..., 1] * cols + c[..., 0]

    for points, pose in zip(world, poses):
        start = pose[:2]
        ray = points - start
        length = np.hypot(*ray.T)
        hit_cells = np.unique(cell(points))
        steps = np.arange(0.0, length.max(), resolution * 0.7)
        beam, step = np.nonzero(steps[None, :] < (length - resolution)[:, None])
        along = start + ray[beam] * (steps[step] / length[beam])[:, None]
        free_cells = np.setdiff1d(cell(along), hit_cells)
        hits[hit_cells] += 1               # each scan votes once per cell
        passes[free_cells] += 1

    grid = np.full(rows * cols, UNKNOWN, dtype=np.uint8)
    grid[passes > 0] = FREE
    grid[(hits >= min_hits) & (hits >= hit_ratio * (hits + passes))] = OCCUPIED
    return grid.reshape(rows, cols), origin


def save_ros_map(grid, origin, resolution, base):
    """Write base.pgm and base.yaml for nav2_map_server."""
    with open(base + '.pgm', 'wb') as f:
        f.write(f'P5\n{grid.shape[1]} {grid.shape[0]}\n255\n'.encode())
        f.write(grid[::-1].tobytes())      # image files start at the top row
    with open(base + '.yaml', 'w') as f:
        f.write(f'image: {os.path.basename(base)}.pgm\nmode: trinary\n'
                f'resolution: {resolution}\n'
                f'origin: [{origin[0]:.3f}, {origin[1]:.3f}, 0]\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
