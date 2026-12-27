"""Task 4.6 on SIMULATED cone tracks: localization error and centreline error, with
sensitivity sweeps. All noise levels are assumptions (see sim_cones.Noise), not measurements.

Usage:  python src/run_4_6.py              (300 random tracks per setting)
        python src/run_4_6.py --trials 50
"""
import argparse
import csv
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pointcloud
import sim_cones as sim
import stereo
import track
from run_4_1 import KITTI, ROOT

OUT = ROOT / "outputs/4_6"
RANGE_BINS = ((5, 15), (15, 25), (25, 40), (40, 50))
ERROR_BANDS = ((0, 20), (20, 35), (35, 50))  # centreline error is reported per distance band
METHODS = ["stereo", "ground contact", "fused", "perfect cones"]
SWEEPS = {
    "noise scale (x nominal)": ("scale", (0.5, 1.0, 2.0, 3.0, 4.0)),
    "distance where half the cones are found (m)": ("detect_mid_m", (12, 17, 22, 30)),
    "wrong-colour rate": ("colour_error", (0.0, 0.03, 0.10, 0.20)),
    "false detections per frame": ("false_per_frame", (0.0, 0.5, 2.0, 5.0)),
}


def make_camera():
    K, vehicle_from_camera = pointcloud.read_calibration("000000")
    f, baseline = stereo.read_kitti_calib(KITTI / "calib_cam_to_cam" / "000000.txt")
    return track.Camera(K, vehicle_from_camera, f * baseline, ground_z=-1.70)


def centreline_error(result, true_centre):
    """Distance from each estimated centreline sample to the true centreline."""
    estimated = np.stack([result["x"], result["y"]], 1)
    return np.sqrt(((estimated[:, None] - true_centre[None]) ** 2).sum(2)).min(1)


def run_one(cam, scene, rng, noise):
    det, truth = sim.simulate_detections(cam, scene, rng, noise)
    results = {}
    for name in METHODS:
        if name == "perfect cones":
            xy, colour, errors = truth["visible_xy"], truth["visible_colour"], None
        else:
            xy, _ = track.LOCATORS[name](cam, det)
            colour = det["colour"]
            real = det["true_id"] >= 0
            errors = (np.linalg.norm(xy[real] - scene["cones"][det["true_id"][real]], axis=1),
                      scene["cones"][det["true_id"][real], 0])
        found = track.reconstruct_centreline(xy, colour) if len(xy) else {"failed": "no cones"}
        results[name] = {"found": found, "cone_errors": errors}
    return det, truth, results


def run_trials(cam, noise, trials, seed=0):
    stats = {m: {"ok": [], "lat": [], "lat_x": [], "lookahead": [], "width": [], "cone_err": [], "cone_x": []}
             for m in METHODS}
    for trial in range(trials):
        rng = np.random.default_rng(seed + trial)
        scene = sim.place_vehicle(sim.make_track(rng), rng)
        _, _, results = run_one(cam, scene, rng, noise)
        for name, r in results.items():
            s, found = stats[name], r["found"]
            s["ok"].append("failed" not in found)
            if "failed" not in found:
                s["lat"].extend(centreline_error(found, scene["centre"]))
                s["lat_x"].extend(found["x"])
                s["lookahead"].append(found["x"].max())
                s["width"].append(np.mean(np.abs(2 * found["half_width"] - scene["width"])))
            if r["cone_errors"] is not None:
                s["cone_err"].extend(r["cone_errors"][0])
                s["cone_x"].extend(r["cone_errors"][1])
    return stats


def summarise(stats):
    rows = {}
    for name, s in stats.items():
        lat, lat_x = np.array(s["lat"]), np.array(s["lat_x"])
        row = {"success_%": 100 * np.mean(s["ok"]),
               "lookahead_median_m": np.median(s["lookahead"]) if s["lookahead"] else np.nan,
               "width_err_mean_m": np.mean(s["width"]) if s["width"] else np.nan}
        for lo, hi in ERROR_BANDS:
            band = lat[(lat_x >= lo) & (lat_x < hi)]
            row[f"err_{lo}-{hi}m_mean"] = band.mean() if len(band) else np.nan
            row[f"err_{lo}-{hi}m_p90"] = np.percentile(band, 90) if len(band) else np.nan
            row[f"err_{lo}-{hi}m_max"] = band.max() if len(band) else np.nan
            row[f"share_{lo}-{hi}m_%"] = 100 * len(band) / max(len(lat), 1)
        if s["cone_err"]:
            err, x = np.array(s["cone_err"]), np.array(s["cone_x"])
            row["cone_err_median_m"] = np.nanmedian(err)
            for lo, hi in RANGE_BINS:
                band = (x >= lo) & (x < hi) & np.isfinite(err)
                row[f"cone_err_{lo}-{hi}m"] = np.median(err[band]) if band.any() else np.nan
        rows[name] = row
    return rows


def example_figure(cam, noise):
    for seed in range(100):  # first track where the method works and a typical number of cones is seen
        rng = np.random.default_rng(seed)
        scene = sim.place_vehicle(sim.make_track(rng), rng)
        det, truth, results = run_one(cam, scene, rng, noise)
        if "failed" not in results["fused"]["found"] and len(det["u"]) >= 12:
            break
    found = results["fused"]["found"]
    xy, _ = track.locate_fused(cam, det)

    fig, (ax_img, ax_top) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax_img.set_facecolor("#222")
    ax_img.set_xlim(0, sim.IMAGE_W)
    ax_img.set_ylim(sim.IMAGE_H, 0)
    f = cam.K[0, 0]
    for i in range(len(det["u"])):
        depth = cam.focal_times_baseline / det["disp"][i] if det["disp"][i] > 0.3 else 20.0
        w, h = f * 0.228 / depth, f * sim.CONE_HEIGHT_M / depth
        colour = "#3b6fe0" if det["colour"][i] == track.BLUE else "#f2c230"
        edge = "red" if det["true_id"][i] < 0 else "white"
        ax_img.add_patch(plt.Rectangle((det["u"][i] - w / 2, det["v_base"][i] - h), w, h,
                                       fc=colour, ec=edge, lw=1.5))
    ax_img.set_title(f"Simulated detections in the camera image ({len(det['u'])} boxes; red outline = false detection)")

    colours = {track.BLUE: "#3b6fe0", track.YELLOW: "#f2c230"}
    for p, c in zip(scene["cones"], scene["colours"]):
        ax_top.scatter(p[1], p[0], s=90, c=colours[c], edgecolors="k", zorder=3)
    ok = np.isfinite(xy[:, 0])
    ax_top.scatter(xy[ok, 1], xy[ok, 0], marker="x", c="k", s=40, zorder=4, label="localized cones (fused)")
    ax_top.plot(scene["centre"][:, 1], scene["centre"][:, 0], "g--", label="true centreline")
    if "failed" not in found:
        ax_top.plot(found["y"], found["x"], "k-", lw=2.5, label="estimated centreline")
        ax_top.fill_betweenx(found["x"], found["y"] - found["half_width"], found["y"] + found["half_width"],
                             color="k", alpha=0.12, label="estimated track width")
    ax_top.scatter(0, 0, marker="^", c="r", s=120, zorder=5, label="vehicle")
    ax_top.set_xlim(12, -12)
    ax_top.set_ylim(-3, 55)
    ax_top.set_xlabel("y (m), left of the car is positive")
    ax_top.set_ylabel("x forward (m)")
    ax_top.set_title("Top view, vehicle frame")
    ax_top.legend(fontsize=8, loc="lower right")
    ax_top.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "example_track.png", dpi=110)
    plt.close(fig)


def sweep_figure(sweep_results, nominal):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (label, (_, values)) in zip(axes, SWEEPS.items()):
        for name in METHODS:
            ax.plot(values, [sweep_results[label][v][name]["err_0-20m_mean"] for v in values],
                    "o-", label=name, ls=":" if name == "perfect cones" else "-")
        ax.set_xlabel(label)
        ax.set_ylabel("mean centreline error, 0-20 m ahead (m)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sensitivity.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=300)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cam, nominal = make_camera(), sim.Noise()

    example_figure(cam, nominal)
    base = summarise(run_trials(cam, nominal, args.trials))
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        columns = list(next(iter(base.values())))
        writer.writerow(["method"] + columns)
        for name, row in base.items():
            writer.writerow([name] + [round(float(row.get(c, np.nan)), 3) for c in columns])
    print(f"{args.trials} simulated tracks, nominal noise")
    for name, row in base.items():
        print(f"\n{name}")
        for key, value in row.items():
            print(f"  {key:24s} {value:8.2f}")

    sweep_results = {}
    with open(OUT / "sensitivity.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "value", "method", "success_%", "err_0-20m_mean",
                         "err_0-20m_p90", "lookahead_median_m"])
        for label, (field, values) in SWEEPS.items():
            sweep_results[label] = {}
            for value in values:
                rows = summarise(run_trials(cam, replace(nominal, **{field: value}), args.trials))
                sweep_results[label][value] = rows
                for name, row in rows.items():
                    writer.writerow([label, value, name, round(row["success_%"], 1),
                                     round(row["err_0-20m_mean"], 3),
                                     round(row["err_0-20m_p90"], 3),
                                     round(row["lookahead_median_m"], 1)])
    sweep_figure(sweep_results, base)
    print("\nsensitivity (mean centreline error 0-20 m ahead, m / success %):")
    for label, per_value in sweep_results.items():
        print(f"  {label}")
        for value, rows in per_value.items():
            print(f"    {value:>6}: " + "  ".join(
                f"{n}={rows[n]['err_0-20m_mean']:.2f}/{rows[n]['success_%']:.0f}" for n in METHODS))


if __name__ == "__main__":
    main()
