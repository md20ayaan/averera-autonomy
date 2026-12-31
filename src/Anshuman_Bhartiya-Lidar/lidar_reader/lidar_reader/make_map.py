"""Build one room map from a CSV recorded while moving: make_map walk.csv map.png"""
import argparse
import csv
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lidar_reader.scan_match import build_map


def load(path, min_range):
    scans = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r['valid'] == '1' and float(r['range_m']) >= min_range:
                scans.setdefault(int(r['scan']), []).append((float(r['x_m']), float(r['y_m'])))
    return [np.array(scans[k]) for k in sorted(scans)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('png')
    parser.add_argument('--min-range', type=float, default=0.6,
                        help='ignore closer points, such as the person holding the LiDAR (m)')
    args = parser.parse_args()

    scans = load(args.csv, args.min_range)
    if not scans:
        raise SystemExit('No usable scans in this file.')
    print(f'Matching {len(scans)} scans...')
    points, poses, skipped = build_map(scans)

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


if __name__ == '__main__':
    main()
