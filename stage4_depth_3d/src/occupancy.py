"""Metric occupancy grid around the vehicle (task 4.7).

Every cell is exactly one of:
  UNKNOWN        not observed: outside the view, hidden behind something, or no depth there
  FREE           ground was seen there and nothing stands on it
  OCCUPIED       an obstacle was seen there
  OCC_INFERRED   hidden part of a detected object (assumed from its size, not observed)
Grid axes: index 0 = forward x from X_MIN, index 1 = left y from Y_MIN, in the vehicle frame.
"""
import cv2
import numpy as np
import open3d as o3d

o3d.utility.random.seed(0)  # the road-plane search is random; fix it so results can be repeated

UNKNOWN, FREE, OCCUPIED, OCC_INFERRED = 0, 1, 2, 3
X_MIN, X_MAX, Y_MIN, Y_MAX, RES = 0.0, 40.0, -15.0, 15.0, 0.2
SHAPE = (int((X_MAX - X_MIN) / RES), int((Y_MAX - Y_MIN) / RES))

GROUND_TOL_M = 0.15          # within this height of the road plane = ground
OBSTACLE_MIN_M = 0.30        # taller than a kerb or road noise ...
OBSTACLE_MAX_M = 2.5         # ... but below overhead things the car can pass under
OBJECT_DEPTH_M = 3.0         # assumed length of a hidden object along the line of sight
OBJECT_WINDOW_M = 2.5        # mask pixels farther than this from the object's median distance
                             # are background that leaked in at the mask edge


def fit_ground_plane(points):
    """Road plane (a, b, c, d) with a*x + b*y + c*z + d = 0 and c > 0, from points ahead of the car."""
    near = (points[:, 0] > 4) & (points[:, 0] < 30) & (np.abs(points[:, 1]) < 4) \
        & (points[:, 2] < -1.0) & (points[:, 2] > -2.6)
    if near.sum() < 200:
        return np.array([0.0, 0.0, 1.0, 1.73])  # fall back to a level road 1.73 m below the sensor
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points[near].astype(np.float64))
    plane, _ = cloud.segment_plane(0.1, 3, 500)
    plane = np.array(plane)
    return plane * np.sign(plane[2])


def cell_index(x, y):
    """Flat cell index of each (x, y), or -1 when outside the grid."""
    ix = np.floor((x - X_MIN) / RES).astype(int)
    iy = np.floor((y - Y_MIN) / RES).astype(int)
    inside = (ix >= 0) & (ix < SHAPE[0]) & (iy >= 0) & (iy < SHAPE[1])
    return np.where(inside, ix * SHAPE[1] + iy, -1)


def build_grid(points, pixels=None, object_ids=None, min_obstacle=3, min_ground=2,
               strict_free=True, free_margin_cells=3):
    """Build the grid from 3D points (N,3) in the vehicle frame.

    pixels (N,2) and object_ids (image of instance ids, 0 = none) let object masks
    override the height rule so cars are never mistaken for road.
    min_obstacle / min_ground: points a cell needs before it counts as occupied / free.
    strict_free: a cell with ANY obstacle point is never free (it becomes unknown instead).
    free_margin_cells: cells within this many cells (0.2 m each) of an obstacle point are never
    free. Stereo positions of obstacle edges are off by 20-60 cm, and without this margin
    about 9% of truly occupied cells were called free (about 2% with a 3-cell margin).
    For the original behaviour use strict_free=False, free_margin_cells=0.
    """
    a, b, c, d = fit_ground_plane(points)
    height = (points @ np.array([a, b, c]) + d) / np.linalg.norm([a, b, c])
    obstacle = (height >= OBSTACLE_MIN_M) & (height <= OBSTACLE_MAX_M)
    ground = np.abs(height) <= GROUND_TOL_M
    labels = np.zeros(len(points), int)
    if object_ids is not None:
        labels = clean_object_labels(points, pixels, object_ids)
        on_object = labels > 0
        obstacle |= on_object & (height > -GROUND_TOL_M) & (height <= OBSTACLE_MAX_M)
        ground &= ~on_object

    cells = cell_index(points[:, 0], points[:, 1])
    size = SHAPE[0] * SHAPE[1]
    count = lambda selected: np.bincount(cells[selected & (cells >= 0)], minlength=size)
    n_obstacle, n_ground = count(obstacle), count(ground)

    free = n_ground >= min_ground
    if strict_free or free_margin_cells:
        near_obstacle = (n_obstacle > 0).reshape(SHAPE).astype(np.uint8)
        if free_margin_cells:
            size_px = 2 * free_margin_cells + 1
            near_obstacle = cv2.dilate(near_obstacle, np.ones((size_px, size_px), np.uint8))
        free &= ~near_obstacle.astype(bool).ravel()
    grid = np.full(size, UNKNOWN, np.uint8)
    grid[free] = FREE
    grid[n_obstacle >= min_obstacle] = OCCUPIED  # an obstacle outranks any ground seen in the same cell
    grid = grid.reshape(SHAPE)

    if object_ids is not None:
        grid = infer_hidden_objects(grid, points, labels)
    return grid


def clean_object_labels(points, pixels, object_ids):
    """Instance id of each point, or 0 if it is not on an object or is background at the mask edge."""
    labels = object_ids[pixels[:, 0], pixels[:, 1]].astype(int)
    for obj in np.unique(labels[labels > 0]):
        mine = labels == obj
        median = np.median(points[mine, 0])
        labels[mine & (np.abs(points[:, 0] - median) > OBJECT_WINDOW_M)] = 0
    return labels


def infer_hidden_objects(grid, points, ids):
    """Mark the unseen far side of each object as OCC_INFERRED (never over observed cells)."""
    for obj in np.unique(ids[ids > 0]):
        xy = points[ids == obj][:, :2]
        cells = np.unique(cell_index(xy[:, 0], xy[:, 1]))
        cells = cells[cells >= 0]
        seen = np.stack(np.divmod(cells, SHAPE[1]), axis=1)
        occupied = grid[seen[:, 0], seen[:, 1]] == OCCUPIED
        if not occupied.any():
            continue
        centres = np.stack([X_MIN + (seen[:, 0] + 0.5) * RES, Y_MIN + (seen[:, 1] + 0.5) * RES], 1)
        centres = centres[occupied]
        away = centres / np.linalg.norm(centres, axis=1, keepdims=True)  # line of sight from sensor
        for depth in np.arange(RES, OBJECT_DEPTH_M + RES, RES):
            moved = centres + depth * away
            flat = cell_index(moved[:, 0], moved[:, 1])
            flat = flat[flat >= 0]
            ix, iy = np.divmod(flat, SHAPE[1])
            hidden = grid[ix, iy] == UNKNOWN
            grid[ix[hidden], iy[hidden]] = OCC_INFERRED
    return grid


def stamp_cones(grid, cones_xy, radius=0.25):
    """Mark cone positions (from task 4.6) as occupied."""
    for x, y in cones_xy:
        for dx in np.arange(-radius, radius + RES, RES):
            for dy in np.arange(-radius, radius + RES, RES):
                flat = cell_index(np.array([x + dx]), np.array([y + dy]))[0]
                if flat >= 0:
                    grid[flat // SHAPE[1], flat % SHAPE[1]] = OCCUPIED
    return grid


def compare(predicted, reference, x_from=5.0):
    """Score a grid against a reference grid, over cells farther than x_from metres."""
    region = np.zeros(SHAPE, bool)
    region[int((x_from - X_MIN) / RES):] = True
    ref_occ = (reference == OCCUPIED) & region
    pred_occ = (predicted == OCCUPIED) & region
    pred_free = (predicted == FREE) & region
    ref_known = (reference != UNKNOWN) & region
    both = ref_known & (predicted != UNKNOWN)
    pct = lambda part, whole: 100 * part / whole if whole else np.nan
    return {
        "known_%": pct(((predicted != UNKNOWN) & region).sum(), region.sum()),
        "reference_known_%": pct(ref_known.sum(), region.sum()),
        # cells we call free that the reference says are occupied: the dangerous error
        "unsafe_free_%": pct((pred_free & ref_occ).sum(), (pred_free & ref_known).sum()),
        "occupied_recall_%": pct((pred_occ & ref_occ).sum(), ref_occ.sum()),
        "occupied_unknown_%": pct(((predicted == UNKNOWN) & ref_occ).sum(), ref_occ.sum()),
        # reference-occupied cells that we call free: the most dangerous mistake
        "occupied_called_free_%": pct((pred_free & ref_occ).sum(), ref_occ.sum()),
        "occupied_precision_%": pct((pred_occ & ref_occ & both).sum(), (pred_occ & both).sum()),
        "inferred_cells": int(((predicted == OCC_INFERRED) & region).sum()),
    }
