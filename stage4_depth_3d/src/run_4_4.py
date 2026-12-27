"""Task 4.4: range and 3D position of every KITTI object mask, from three depth sources.

Usage:  python src/run_4_4.py              (all 200 frames; first run computes and caches depth)
        python src/run_4_4.py --limit 10   (quick check)
"""
import argparse
import csv

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import objects
import pointcloud
import stereo
from run_4_1 import KITTI, ROOT

OUT = ROOT / "outputs/4_4"
CACHE = ROOT / "data/cache"
METHODS = {"SGBM": "stereo", "RAFT-Stereo": "stereo", "DA-V2 metric": "mono"}
BANDS = ((0, 10), (10, 20), (20, 40), (40, 80))
FIGURE_FRAMES = 3


def get_depth(method, frame, left, right, f, baseline, models):
    """Depth in metres (NaN = unknown). Saved to disk as float16 so reruns are fast."""
    path = CACHE / method / f"{frame}.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    if method == "SGBM":
        depth = stereo.disparity_to_depth(
            stereo.compute_disparity(models["sgbm"], left, right), f, baseline)
    elif method == "RAFT-Stereo":
        if "raft" not in models:
            import deep
            models["raft"] = deep.RaftStereo()
        disp = models["raft"](left, right)
        depth = stereo.disparity_to_depth(np.where(disp > 0, disp, np.nan), f, baseline)
    else:
        if "da" not in models:
            import deep
            models["da"] = deep.DepthAnything("Depth-Anything-V2-Metric-Outdoor-Small-hf")
        depth = models["da"](left)
    depth = np.where((depth > 0.1) & (depth < 200), depth, np.nan)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, depth.astype(np.float16))
    return depth.astype(np.float32)


def collect(limit):
    """Measure every object (>= MIN_MASK_PX) with every method and with the ground truth."""
    models = {"sgbm": stereo.make_sgbm()}
    rows, scenes, small_total = [], {}, 0
    frames = sorted((KITTI / "obj_map").glob("*_10.png"))[:limit]
    for index, path in enumerate(frames):
        frame = path.name.split("_")[0]
        mask_ids = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        ids = [i for i in np.unique(mask_ids)[1:] if (mask_ids == i).sum() >= objects.MIN_MASK_PX]
        small = len(np.unique(mask_ids)) - 1 - len(ids)
        small_total += small
        if not ids:
            rows.append({"frame": frame, "skipped_small": small})
            continue
        left = cv2.imread(str(KITTI / "image_2" / path.name))
        right = cv2.imread(str(KITTI / "image_3" / path.name))
        f, baseline = stereo.read_kitti_calib(KITTI / "calib_cam_to_cam" / f"{frame}.txt")
        K, vehicle_from_camera = pointcloud.read_calibration(frame)
        gt_depth = stereo.disparity_to_depth(
            stereo.read_kitti_disparity(KITTI / "disp_occ_0" / path.name), f, baseline)
        depths = {"GT": gt_depth}
        for method in METHODS:
            depths[method] = get_depth(method, frame, left, right, f, baseline, models)
        for obj in ids:
            mask = mask_ids == obj
            measured = {name: objects.measure_object(d, mask, K, vehicle_from_camera)
                        for name, d in depths.items()}
            if measured["GT"] is None:
                continue
            for method in METHODS:
                m = measured[method]
                rows.append({"frame": frame, "frame_index": index, "object": int(obj),
                             "method": method, "fb": f * baseline, "skipped_small": small,
                             "found": m is not None,
                             "gt_x": measured["GT"]["x"], "gt_y": measured["GT"]["y"],
                             "gt_near": measured["GT"]["x_near"],
                             "mask_px": measured["GT"]["mask_px"], **(m or {})})
        if index < FIGURE_FRAMES:
            scenes[frame] = (left, mask_ids, ids)
        if (index + 1) % 20 == 0:
            print(f"{index + 1}/{len(frames)} frames", flush=True)
    return [r for r in rows if "method" in r], scenes, small_total


def evaluate(rows):
    """Accuracy per method, plus a calibration check of the uncertainty model."""
    summary = []
    for method, kind in METHODS.items():
        mine = [r for r in rows if r["method"] == method]
        found = [r for r in mine if r["found"]]
        for r in found:
            r["err_x"], r["err_y"] = r["x"] - r["gt_x"], r["y"] - r["gt_y"]
            r["err_near"] = r["x_near"] - r["gt_near"]
        fit = [r for r in found if r["frame_index"] % 2 == 0]   # even frames calibrate sigma
        test = [r for r in found if r["frame_index"] % 2 == 1]  # odd frames test it
        model = objects.RangeUncertainty(kind)
        model.fit(np.array([r["x"] for r in fit]), np.array([r["gt_x"] for r in fit]),
                  np.array([r["fb"] for r in fit]))
        for r in found:
            r["sigma"] = model.sigma(r["x"], r["fb"])
            r["centre_x"], r["centre_y"], r["centre_sigma_shift"] = objects.centre_estimate(
                r["x"], r["y"])
            r["centre_sigma"] = np.hypot(r["sigma"], r["centre_sigma_shift"])
            r["z_score"] = abs(r["err_x"]) / r["sigma"]
        abs_err = np.abs([r["err_x"] for r in found])
        entry = {
            "method": method, "objects": len(mine),
            "measured_%": 100 * len(found) / len(mine),
            "median_abs_err_x_m": np.median(abs_err),
            "mean_abs_err_x_m": abs_err.mean(),
            "median_rel_err_%": 100 * np.median([abs(r["err_x"]) / r["gt_x"] for r in found]),
            "median_abs_err_y_m": np.median([abs(r["err_y"]) for r in found]),
            "median_abs_err_nearest_m": np.median([abs(r["err_near"]) for r in found]),
            "within_1sigma_%": 100 * np.mean([r["z_score"] <= 1 for r in test]),
            "within_2sigma_%": 100 * np.mean([r["z_score"] <= 2 for r in test]),
            "sigma_param": model.value,
        }
        for lo, hi in BANDS:
            band = [abs(r["err_x"]) for r in found if lo <= r["gt_x"] < hi]
            entry[f"median_err_{lo}-{hi}m"] = np.median(band) if band else np.nan
            entry[f"n_{lo}-{hi}m"] = len(band)
        summary.append(entry)
    return summary


def draw_figures(rows, scenes):
    colours = {"SGBM": "tab:blue", "RAFT-Stereo": "tab:green", "DA-V2 metric": "tab:orange"}
    for frame, (left, mask_ids, ids) in scenes.items():
        fig, (ax_img, ax_bev) = plt.subplots(1, 2, figsize=(15, 5),
                                             gridspec_kw={"width_ratios": [1.5, 1]})
        overlay = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        for obj in ids:
            contours, _ = cv2.findContours((mask_ids == obj).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (255, 255, 0), 2)
            x0, y0, w, h = cv2.boundingRect(contours[0])
            truth = next((r["gt_x"] for r in rows if r["frame"] == frame and r["object"] == obj),
                         None)
            if truth is not None:
                cv2.putText(overlay, f"{truth:.1f} m", (x0, max(y0 - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        ax_img.imshow(overlay)
        ax_img.set_title(f"KITTI {frame}: object masks and reference range")
        ax_img.axis("off")
        for r in (r for r in rows if r["frame"] == frame):
            if r["method"] == "SGBM":
                ax_bev.scatter(-r["gt_y"], r["gt_x"], marker="x", c="k", s=80, zorder=5,
                               label="reference surface")
            if r["found"]:
                ax_bev.errorbar(-r["y"], r["x"], yerr=r["sigma"], fmt="o", ms=6,
                                c=colours[r["method"]], capsize=3, alpha=0.8,
                                label=f"{r['method']} surface (±1σ)")
                if r["method"] == "SGBM":
                    ax_bev.errorbar(-r["centre_y"], r["centre_x"], yerr=r["centre_sigma"],
                                    fmt="s", ms=6, mfc="none", c="tab:red", capsize=3,
                                    label="SGBM centre estimate (assumption)")
        ax_bev.scatter(0, 0, marker="^", c="k", s=100, label="sensor")
        ax_bev.set_xlabel("left–right (m, left is negative)")
        ax_bev.set_ylabel("forward x (m)")
        ax_bev.set_title("Top view, vehicle frame")
        ax_bev.grid(alpha=0.3)
        handles, labels = ax_bev.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax_bev.legend(unique.values(), unique.keys(), fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUT / f"objects_{frame}.png", dpi=110)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="number of frames")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, scenes, small = collect(args.limit)
    summary = evaluate(rows)
    draw_figures(rows, scenes)
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}
                         for s in summary)
    columns = ["frame", "object", "method", "mask_px", "coverage_%", "x", "y", "z", "x_near",
               "sigma", "centre_x", "centre_y", "centre_sigma", "gt_x", "gt_y", "err_x"]
    with open(OUT / "objects.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for r in rows:
            if r["found"]:
                writer.writerow([round(r[c], 3) if isinstance(r[c], float) else r[c]
                                 for c in columns])
    print(f"objects >= {objects.MIN_MASK_PX} px: {len(rows) // len(METHODS)}; "
          f"ignored as too small: {small}")
    for s in summary:
        print(f"\n{s['method']}")
        for key, value in list(s.items())[1:]:
            print(f"  {key:26s} {value:9.3f}")


if __name__ == "__main__":
    main()
