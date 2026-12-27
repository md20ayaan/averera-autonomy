"""Task 4.2: learned stereo and monocular depth against classical SGBM.

Usage:  python src/run_4_2.py             (all 200 KITTI training pairs)
        python src/run_4_2.py --limit 3   (quick check)
"""
import argparse
import csv
import time

import cv2
import numpy as np

import deep
import stereo
from run_4_1 import KITTI, MIDDLEBURY, ROOT, evaluate, save_figure

OUT = ROOT / "outputs/4_2"
METHODS = ("SGBM", "RAFT-Stereo", "DA-V2 metric", "DA-V2 relative (GT-aligned)")


def timed(function, *images):
    deep.synchronize()
    start = time.perf_counter()
    output = function(*images)
    deep.synchronize()
    return output, 1000 * (time.perf_counter() - start)


def run_pair(models, left, right, gt, focal, baseline, doffs=0.0):
    """Run every method on one pair and score all of them the same way."""
    sgbm, raft, metric, relative = models
    gt_depth = stereo.disparity_to_depth(gt, focal, baseline, doffs)
    disparity, depth, runtime = {}, {}, {}

    for name, function in (("SGBM", sgbm), ("RAFT-Stereo", raft)):
        disp, runtime[name] = timed(function, left, right)
        disp = np.where(disp > 0, disp, np.nan)
        disparity[name] = disp
        depth[name] = stereo.disparity_to_depth(disp, focal, baseline, doffs)

    depth["DA-V2 metric"], runtime["DA-V2 metric"] = timed(metric, left)
    raw, runtime[METHODS[3]] = timed(relative, left)
    depth[METHODS[3]] = deep.align_relative(raw, gt_depth)
    for name in METHODS[2:]:
        depth[name] = np.where(depth[name] > 0.1, depth[name], np.nan)
        disparity[name] = focal * baseline / depth[name] - doffs

    shared = np.isfinite(gt)
    for disp in disparity.values():
        shared &= np.isfinite(disp)

    rows = {}
    for name in METHODS:
        row = evaluate(disparity[name], gt, depth[name], gt_depth)
        valid = np.isfinite(gt) & np.isfinite(disparity[name])
        ratio = depth[name][valid] / gt_depth[valid]
        row["delta1_%"] = 100 * np.mean(np.maximum(ratio, 1 / ratio) < 1.25)
        err = np.abs(disparity[name][shared] - gt[shared])
        row["d1_common_%"] = 100 * np.mean((err > 3) & (err > 0.05 * gt[shared]))
        row["runtime_ms"] = runtime[name]
        rows[name] = row
    return rows, disparity


def load(metric_folder):
    matcher = stereo.make_sgbm()
    return (lambda l, r: stereo.compute_disparity(matcher, l, r),
            deep.RaftStereo(),
            deep.DepthAnything(metric_folder),
            deep.DepthAnything("Depth-Anything-V2-Small-hf"))


def run_kitti(limit):
    models = load("Depth-Anything-V2-Metric-Outdoor-Small-hf")
    frames = sorted((KITTI / "disp_occ_0").glob("*.png"))[:limit]
    collected = {name: [] for name in METHODS}
    for index, gt_path in enumerate(frames):
        left = cv2.imread(str(KITTI / "image_2" / gt_path.name))
        right = cv2.imread(str(KITTI / "image_3" / gt_path.name))
        focal, baseline = stereo.read_kitti_calib(
            KITTI / "calib_cam_to_cam" / f"{gt_path.name.split('_')[0]}.txt")
        gt = stereo.read_kitti_disparity(gt_path)
        if index == 0:  # the first GPU call is slow while kernels compile
            run_pair(models, left, right, gt, focal, baseline)
        rows, disparity = run_pair(models, left, right, gt, focal, baseline)
        for name in METHODS:
            collected[name].append(rows[name])
        if index < 3:
            save_figure(OUT / f"kitti_{gt_path.stem}.png", left, gt, disparity,
                        f"KITTI {gt_path.stem}: disparity (warmer = nearer)")
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{len(frames)} pairs", flush=True)
    return {name: {key: (np.median if key == "runtime_ms" else np.nanmean)([r[key] for r in rows])
                   for key in rows[0]}
            for name, rows in collected.items()}, len(frames)


def run_middlebury():
    calib = dict(line.strip().split("=", 1) for line in open(MIDDLEBURY / "calib.txt"))
    focal = float(calib["cam0"].strip("[]").split()[0])
    baseline, doffs = float(calib["baseline"]) / 1000, float(calib["doffs"])
    left, right = (cv2.imread(str(MIDDLEBURY / f)) for f in ("im0.png", "im1.png"))
    gt = stereo.read_pfm(MIDDLEBURY / "disp0.pfm")
    sgbm, raft, metric, relative = load("Depth-Anything-V2-Metric-Indoor-Small-hf")
    matcher = stereo.make_sgbm(192)

    def half_size_raft(l, r):
        """Full size needs too much memory, so match at half size and scale back up."""
        small = [cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i in (l, r)]
        return 2 * cv2.resize(raft(*small), (l.shape[1], l.shape[0]))

    models = (lambda l, r: stereo.compute_disparity(matcher, l, r), half_size_raft,
              metric, relative)
    run_pair(models, left, right, gt, focal, baseline, doffs)  # warm-up, as for KITTI
    rows, disparity = run_pair(models, left, right, gt, focal, baseline, doffs)
    save_figure(OUT / "middlebury_bicycle1.png", left, gt, disparity, "Middlebury Bicycle1")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="number of KITTI pairs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("device:", deep.DEVICE, flush=True)
    kitti, count = run_kitti(args.limit)
    table = [{"dataset": f"KITTI ({count} pairs)", "method": m, **r} for m, r in kitti.items()]
    table += [{"dataset": "Middlebury Bicycle1", "method": m, **r}
              for m, r in run_middlebury().items()]
    with open(OUT / "benchmark.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: v if k in ("dataset", "method") else round(float(v), 3)
                          for k, v in row.items()} for row in table)
    for row in table:
        print(f"\n{row['dataset']} | {row['method']}")
        for key, value in list(row.items())[2:]:
            print(f"  {key:12s} {value:8.3f}")


if __name__ == "__main__":
    main()
