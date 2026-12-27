"""Task 4.1: benchmark StereoBM vs StereoSGBM on KITTI 2015 and Middlebury Bicycle1.

Usage:  python src/run_4_1.py             (all 200 KITTI training pairs)
        python src/run_4_1.py --limit 10  (quick check)
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import stereo

ROOT = Path(__file__).resolve().parent.parent
KITTI = ROOT / "data/kitti/training"
MIDDLEBURY = ROOT / "data/middlebury/Bicycle1-perfect"
OUT = ROOT / "outputs/4_1"
RANGES_M = ((0, 10), (10, 30), (30, 80))


def evaluate(disp, gt, depth, gt_depth):
    """Compare a prediction with ground truth, only on pixels that have ground truth."""
    has_gt = np.isfinite(gt)
    valid = has_gt & np.isfinite(disp)
    err = np.abs(disp[valid] - gt[valid])
    depth_err = np.abs(depth[valid] - gt_depth[valid])
    result = {
        "coverage_%": 100 * valid.sum() / has_gt.sum(),
        "epe_px": err.mean(),
        # KITTI "D1" outlier: wrong by more than 3 px AND more than 5 %
        "d1_%": 100 * np.mean((err > 3) & (err > 0.05 * gt[valid])),
        # same outlier rule, but a pixel with no answer also counts as wrong (rewards coverage)
        "d1_all_%": 100 * (((err > 3) & (err > 0.05 * gt[valid])).sum() + (has_gt & ~valid).sum())
        / has_gt.sum(),
        "depth_mae_m": depth_err.mean(),
        "abs_rel": np.mean(depth_err / gt_depth[valid]),
    }
    for lo, hi in RANGES_M:
        band = (gt_depth[valid] >= lo) & (gt_depth[valid] < hi)
        result[f"mae_{lo}-{hi}m"] = depth_err[band].mean() if band.any() else np.nan
    return result


def score_common(predictions, gt):
    """D1 on pixels that every method answered, so all are judged on the same ones."""
    shared = np.isfinite(gt)
    for disp in predictions.values():
        shared &= np.isfinite(disp)
    scores = {}
    for name, disp in predictions.items():
        err = np.abs(disp[shared] - gt[shared])
        scores[name] = 100 * np.mean((err > 3) & (err > 0.05 * gt[shared]))
    return scores


def timed_disparity(matcher, left, right, pad=False):
    start = time.perf_counter()
    disp = stereo.compute_disparity(matcher, left, right, pad=pad)
    return disp, 1000 * (time.perf_counter() - start)


def save_figure(path, left, gt, predictions, title):
    vmax = np.nanpercentile(gt, 99)
    panels = [("left image", cv2.cvtColor(left, cv2.COLOR_BGR2RGB)), ("ground truth", gt)]
    panels += list(predictions.items())
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.9 * len(panels)))
    for ax, (name, image) in zip(axes, panels):
        options = {} if image.ndim == 3 else {"cmap": "turbo", "vmin": 0, "vmax": vmax}
        ax.imshow(image, interpolation="nearest", **options)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_kitti(limit):
    # name -> (matcher, pad the left edge?). The tuned versions are described in stereo.py.
    matchers = {"StereoBM": (stereo.make_bm(), False), "StereoSGBM": (stereo.make_sgbm(), False),
                "SGBM tuned (conservative)": (stereo.make_sgbm_tuned(dense=False), True),
                "SGBM tuned (dense)": (stereo.make_sgbm_tuned(dense=True), True)}
    results = {name: [] for name in matchers}
    frames = sorted((KITTI / "disp_occ_0").glob("*.png"))[:limit]
    for index, gt_path in enumerate(frames):
        left = cv2.imread(str(KITTI / "image_2" / gt_path.name))
        right = cv2.imread(str(KITTI / "image_3" / gt_path.name))
        focal, baseline = stereo.read_kitti_calib(
            KITTI / "calib_cam_to_cam" / f"{gt_path.name.split('_')[0]}.txt")
        gt = stereo.read_kitti_disparity(gt_path)
        gt_depth = stereo.disparity_to_depth(gt, focal, baseline)
        predictions = {}
        for name, (matcher, pad) in matchers.items():
            disp, ms = timed_disparity(matcher, left, right, pad)
            depth = stereo.disparity_to_depth(disp, focal, baseline)
            results[name].append({**evaluate(disp, gt, depth, gt_depth), "runtime_ms": ms})
            predictions[name] = disp
        for name, d1 in score_common(predictions, gt).items():
            results[name][-1]["d1_common_%"] = d1
        if index < 3:
            save_figure(OUT / f"kitti_{gt_path.stem}.png", left, gt, predictions,
                        f"KITTI {gt_path.stem}: disparity (warmer = nearer, blank = no value)")
    return {
        name: {key: (np.median if key == "runtime_ms" else np.nanmean)([r[key] for r in rows])
               for key in rows[0]}
        for name, rows in results.items()
    }, len(frames)


def run_middlebury():
    """One indoor scene with far more precise ground truth than KITTI's LiDAR."""
    calib = dict(line.strip().split("=", 1) for line in open(MIDDLEBURY / "calib.txt"))
    focal = float(calib["cam0"].strip("[]").split()[0])
    baseline = float(calib["baseline"]) / 1000  # mm -> m
    doffs = float(calib["doffs"])
    left, right = (cv2.imread(str(MIDDLEBURY / f)) for f in ("im0.png", "im1.png"))
    gt = stereo.read_pfm(MIDDLEBURY / "disp0.pfm")
    gt_depth = stereo.disparity_to_depth(gt, focal, baseline, doffs)
    num_disp = int(np.ceil(int(calib["ndisp"]) / 16) * 16)  # search range, multiple of 16
    results, predictions = {}, {}
    for name, matcher, pad in (("StereoBM", stereo.make_bm(num_disp), False),
                               ("StereoSGBM", stereo.make_sgbm(num_disp), False),
                               ("SGBM tuned (conservative)",
                                stereo.make_sgbm_tuned(num_disp, dense=False), True),
                               ("SGBM tuned (dense)", stereo.make_sgbm_tuned(num_disp), True)):
        disp, ms = timed_disparity(matcher, left, right, pad)
        depth = stereo.disparity_to_depth(disp, focal, baseline, doffs)
        results[name] = {**evaluate(disp, gt, depth, gt_depth), "runtime_ms": ms}
        predictions[name] = disp
    for name, d1 in score_common(predictions, gt).items():
        results[name]["d1_common_%"] = d1
    save_figure(OUT / "middlebury_bicycle1.png", left, gt, predictions,
                "Middlebury Bicycle1")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="number of KITTI pairs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    kitti, count = run_kitti(args.limit)
    table = [{"dataset": f"KITTI ({count} pairs)", "method": m, **r} for m, r in kitti.items()]
    table += [{"dataset": "Middlebury Bicycle1", "method": m, **r}
              for m, r in run_middlebury().items()]
    with open(OUT / "benchmark.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: round(float(v), 3) if k not in ("dataset", "method") else v
                          for k, v in row.items()} for row in table)
    for row in table:
        print(f"\n{row['dataset']} | {row['method']}")
        for key, value in list(row.items())[2:]:
            print(f"  {key:12s} {value:8.3f}")


if __name__ == "__main__":
    main()
