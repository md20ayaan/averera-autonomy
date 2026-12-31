"""Build one room map from a CSV recorded while moving: make_map walk.csv map.png

Saves map.png (points), map_grid.png (occupancy grid picture), and
map_grid.pgm + map_grid.yaml (the same grid, for the Nav2 map server).
"""
import argparse
import csv
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lidar_reader.grid_map import build_grid, save_ros_map
from lidar_reader.scan_match import build_map


def load(path, min_range):
    scans = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r['valid'] == '1' and float(r['range_m']) >= min_range:
                scans.setdefault(int(r['scan']), []).append((float(r['x_m']), float(r['y_m'])))
    return [np.array(scans[k]) for k in sorted(scans)]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv')
    parser.add_argument('png')
    parser.add_argument('--min-range', type=float, default=0.6,
                        help='ignore closer points, such as the person holding the LiDAR (m)')
    parser.add_argument('--resolution', type=float, default=0.03, help='grid cell size (m)')
    args = parser.parse_args()

    scans = load(args.csv, args.min_range)
    if not scans:
        raise SystemExit('No usable scans in this file.')
    print(f'Matching {len(scans)} scans...')
    points, poses, skipped, used = build_map(scans)

    turned = math.degrees(np.abs(np.diff(np.unwrap(poses[:, 2]))).sum())
    walked = np.hypot(*np.diff(poses[:, :2], axis=0).T).sum()
    print(f'Used {len(poses)} scans, skipped {skipped}. '
          f'Total turning {turned:.0f} deg, total movement {walked:.1f} m')
    if skipped > 0.2 * len(scans):
        print('Many scans did not match. Record again, more slowly and keeping it level.')

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(-points[:, 1], points[:, 0], s=1.5, color='#1e3a8a', alpha=0.35, linewidths=0)
    ax.plot(-poses[:, 1], poses[:, 0], color='#f97316', linewidth=1.5, label='LiDAR path')
    ax.plot(0, 0, 'o', color='#dc2626', markersize=8, label='Start')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=0.3)
    ax.set_xlabel('metres')
    ax.set_ylabel('metres')
    ax.set_title('Room map from moving LiDAR')
    ax.legend(loc='upper right')
    fig.savefig(args.png, dpi=150, bbox_inches='tight')
    print(f'Saved {args.png}')

    base = os.path.splitext(args.png)[0] + '_grid'
    grid, origin = build_grid(used, poses, args.resolution)
    save_ros_map(grid, origin, args.resolution, base)
    # Rows are x (forward) and columns are y (left): put forward up, left on the left.
    h, w = grid.shape
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(grid.T[:, ::-1], cmap='gray', vmin=0, vmax=254, origin='lower',
              interpolation='nearest',
              extent=(-(origin[1] + h * args.resolution), -origin[1],
                      origin[0], origin[0] + w * args.resolution))
    ax.plot(-poses[:, 1], poses[:, 0], color='#f97316', linewidth=1.5)
    ax.set_xlabel('metres')
    ax.set_ylabel('metres')
    ax.set_title('Occupancy grid: white = free, black = wall, grey = unknown')
    fig.savefig(base + '.png', dpi=150, bbox_inches='tight')
    print(f'Saved {base}.png, .pgm and .yaml')


if __name__ == '__main__':
    main()
