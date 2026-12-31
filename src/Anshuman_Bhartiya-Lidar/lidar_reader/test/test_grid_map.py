import math

import numpy as np

from lidar_reader.grid_map import FREE, OCCUPIED, UNKNOWN, build_grid


def test_circle_room():
    a = np.radians(np.arange(0, 360, 0.25))
    scan = np.column_stack([2 * np.cos(a), 2 * np.sin(a)])
    grid, origin = build_grid([scan] * 3, np.zeros((3, 3)), 0.05)

    def at(x, y):
        return grid[math.floor((y - origin[1]) / 0.05), math.floor((x - origin[0]) / 0.05)]

    assert at(0, 0) == at(1.5, 0) == at(0, -1.5) == FREE
    assert at(2.0, 0.01) == OCCUPIED
    assert at(1.8, 1.8) == UNKNOWN
