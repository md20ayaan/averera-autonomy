"""Task 4.7: occupancy grids from depth points and object masks, scored against a
grid built from KITTI's LiDAR-derived ground-truth depth.

Needs the depth maps cached by run_4_4.py (data/cache/).

Usage:  python src/run_4_7.py             (all 200 frames)
        python src/run_4_7.py --limit 10  (quick check)
"""
import argparse
import csv
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import completion
import occupancy as occ
import pointcloud
import stereo
from run_4_1 import KITTI, ROOT

OUT = ROOT / "outputs/4_7"
CACHE = ROOT / "data/cache"
METHODS = ("SGBM", "SGBM + network fill", "RAFT-Stereo", "DA-V2 metric")
VARIANTS = ("depth only", "depth + object masks")
FIGURE_FRAMES = 3
COLOURS = ListedColormap(["#4a4a4a", "#9fd8a0", "#d62728", "#ff9f40"])  # unknown, free, occupied, inferred


def grid_from_depth(depth, K, vehicle_from_camera, object_ids=None, **limits):
    points, _, pixels = pointcloud.depth_to_points(depth, K, vehicle_from_camera)
    return occ.build_grid(points, pixels, object_ids, **limits)


def show(ax, grid, title):
    # rows = forward (far at top), columns = left (left of the car on the left of the image)
    ax.imshow(grid[::-1, ::-1], cmap=COLOURS, vmin=0, vmax=3, interpolation="nearest",
              extent=[occ.Y_MAX, occ.Y_MIN, occ.X_MIN, occ.X_MAX])
    ax.plot(0, 0, "w^", ms=9)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("y (m), left of car is positive")
    ax.set_ylabel("x forward (m)")


def draw_figure(frame, left, reference, grids):
    fig = plt.figure(figsize=(16, 9))
    spec = fig.add_gridspec(2, 1 + len(METHODS), height_ratios=[1, 2.2])
    ax = fig.add_subplot(spec[0, :])
    ax.imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
    ax.set_title(f"KITTI {frame}")
    ax.axis("off")
    show(fig.add_subplot(spec[1, 0]), reference, "Reference (LiDAR-derived depth)")
    for column, method in enumerate(METHODS, start=1):
        show(fig.add_subplot(spec[1, column]), grids[method], f"{method} + object masks")
    labels = ["unknown", "free", "occupied (seen)", "occupied (inferred)"]
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLOURS(i)) for i in range(4)],
               labels=labels, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / f"grid_{frame}.png", dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-obstacle", type=int, default=3,
                        help="obstacle points a cell needs to count as occupied")
    parser.add_argument("--free-margin", type=int, default=3,
                        help="cells around an obstacle that can never be free (0.2 m each)")
    parser.add_argument("--loose-free", action="store_true",
                        help="original rule: a cell with a few obstacle points may still be free")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rule = dict(strict_free=not args.loose_free,
                free_margin_cells=0 if args.loose_free else args.free_margin)
    scores = {(m, v): [] for m in METHODS for v in VARIANTS}
    times = []
    frames = sorted((KITTI / "obj_map").glob("*_10.png"))[:args.limit]
    default_run = args.min_obstacle == 3 and not args.loose_free and args.free_margin == 3
    for index, path in enumerate(frames):
        frame = path.name.split("_")[0]
        object_ids = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        f, baseline = stereo.read_kitti_calib(KITTI / "calib_cam_to_cam" / f"{frame}.txt")
        K, vehicle_from_camera = pointcloud.read_calibration(frame)
        gt_depth = stereo.disparity_to_depth(
            stereo.read_kitti_disparity(KITTI / "disp_occ_0" / path.name), f, baseline)
        # LiDAR-derived points are accurate but sparse, so one point per cell is enough
        reference = grid_from_depth(gt_depth, K, vehicle_from_camera, min_obstacle=1, min_ground=1,
                                    strict_free=False, free_margin_cells=0)
        left = cv2.imread(str(KITTI / "image_2" / path.name))
        shown = {}
        for method in METHODS:
            if method == "SGBM + network fill":
                depth = completion.fill_holes(completion.load_relative(frame, left), np.load(
                    CACHE / "SGBM" / f"{frame}.npy").astype(np.float32))
            else:
                depth = np.load(CACHE / method / f"{frame}.npy").astype(np.float32)
            for variant in VARIANTS:
                ids = object_ids if variant == VARIANTS[1] else None
                start = time.perf_counter()
                grid = grid_from_depth(depth, K, vehicle_from_camera, ids,
                                       min_obstacle=args.min_obstacle, **rule)
                if method == "SGBM":
                    times.append(1000 * (time.perf_counter() - start))
                scores[(method, variant)].append(occ.compare(grid, reference))
                if variant == VARIANTS[1]:
                    shown[method] = grid
        if index < FIGURE_FRAMES and default_run:
            draw_figure(frame, left, reference, shown)
            np.savez_compressed(OUT / f"grids_{frame}.npz", reference=reference, **shown)
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(frames)} frames", flush=True)

    tags = ([f"min{args.min_obstacle}"] if args.min_obstacle != 3 else []) + (
        ["original_rule"] if args.loose_free else [f"margin{args.free_margin}"] if args.free_margin != 3 else [])
    table = []
    for (method, variant), rows in scores.items():
        table.append({"method": method, "variant": variant,
                      **{k: np.nanmean([r[k] for r in rows]) for k in rows[0]}})
    name = "summary_" + "_".join(tags) + ".csv" if tags else "summary.csv"
    with open(OUT / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
                         for row in table)
    print(f"grid size {occ.SHAPE[0]}x{occ.SHAPE[1]} cells of {occ.RES} m; "
          f"build time (SGBM) median {np.median(times):.0f} ms")
    for row in table:
        print(f"\n{row['method']} | {row['variant']}")
        for key, value in list(row.items())[2:]:
            print(f"  {key:22s} {value:8.2f}")


if __name__ == "__main__":
    main()
