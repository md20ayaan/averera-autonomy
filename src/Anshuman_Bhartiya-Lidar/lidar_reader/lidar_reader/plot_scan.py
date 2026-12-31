"""Draw a saved CSV from above: plot_scan scan.csv scan.png"""
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    if len(sys.argv) != 3:
        sys.exit('Usage: ros2 run lidar_reader plot_scan <scan.csv> <output.png>')
    with open(sys.argv[1]) as f:
        rows = [r for r in csv.DictReader(f) if r['valid'] == '1']
    if not rows:
        sys.exit('No valid readings in this file.')
    # ROS x is forward and y is left, so plot -y across and x up.
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter([-float(r['y_m']) for r in rows], [float(r['x_m']) for r in rows],
               s=4, color='#2563eb', label='LiDAR hits')
    ax.plot(0, 0, marker='^', markersize=12, color='#dc2626', linestyle='none',
            label='LiDAR (points to front)')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=0.3)
    ax.set_xlabel('left  <-  metres  ->  right')
    ax.set_ylabel('back  <-  metres  ->  front')
    ax.set_title('2D LiDAR scan from above')
    ax.legend(loc='upper right')
    fig.savefig(sys.argv[2], dpi=130, bbox_inches='tight')
    print(f'Saved {sys.argv[2]} ({len(rows)} points)')


if __name__ == '__main__':
    main()
