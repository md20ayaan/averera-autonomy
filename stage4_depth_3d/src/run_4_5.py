"""Task 4.5: 3D boxes and heading for KITTI vehicles from visible points.

Usage:  python src/run_4_5.py              (needs the depth caches written by run_4_4.py)
        python src/run_4_5.py --limit 10

KITTI's stereo set has no 3D box labels. The same fitting is therefore run on the reference
depth, and the two boxes are compared. This measures how much depth error changes a box; it
does NOT show that either box is correct.
"""
import argparse
import csv

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import boxes3d
import objects
import occupancy
import pointcloud
import stereo
from run_4_1 import KITTI, ROOT

OUT = ROOT / "outputs/4_5"
CACHE = ROOT / "data/cache"
METHODS = ("SGBM", "RAFT-Stereo")
MAX_RANGE_M = 40.0
FIGURE_FRAMES = 4
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6),
         (3, 7))


def object_points(depth, mask, K, vehicle_from_camera, plane):
    """Above-road points of one masked object, with stray background removed."""
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                     iterations=objects.ERODE_PX).astype(bool)
    points, _, _ = pointcloud.depth_to_points(np.where(core, depth, np.nan), K, vehicle_from_camera)
    if not len(points):
        return points
    points = points[boxes3d.height_above(points, plane) > boxes3d.GROUND_CLEARANCE_M]
    if len(points) > 4000:
        points = points[:: len(points) // 4000 + 1]
    return boxes3d.largest_cluster(points) if len(points) else points


def clustered_boxes(depth, K, vehicle_from_camera, plane):
    """Mask-free detection: cluster everything that stands on the road."""
    points, _, _ = pointcloud.depth_to_points(depth, K, vehicle_from_camera, max_depth=MAX_RANGE_M)
    height = boxes3d.height_above(points, plane)
    points = points[(height > occupancy.OBSTACLE_MIN_M) & (height < occupancy.OBSTACLE_MAX_M)]
    cloud = boxes3d.o3d.geometry.PointCloud()
    cloud.points = boxes3d.o3d.utility.Vector3dVector(points.astype(np.float64))
    points = np.asarray(cloud.voxel_down_sample(0.15).points)
    labels = boxes3d.cluster(points, eps=0.5, min_points=8)
    found = []
    for label in range(labels.max() + 1 if len(labels) else 0):
        box = boxes3d.fit_box(points[labels == label], plane)
        # keep car-sized groups; longer ones are walls, hedges or merged rows
        if box and 0.5 <= max(box["visible_length"], box["visible_width"]) <= 7 \
                and box["height"] >= 0.6:
            found.append(box)
    return found


def project(points, K, vehicle_from_camera):
    camera = np.linalg.inv(vehicle_from_camera) @ np.c_[points, np.ones(len(points))].T
    pixels = K @ camera[:3]
    return (pixels[:2] / pixels[2]).T, camera[2]


def draw_figure(frame, left, boxes, plane, K, vehicle_from_camera):
    image = left.copy()
    fig, (ax_image, ax_top) = plt.subplots(1, 2, figsize=(16, 5.5),
                                           gridspec_kw={"width_ratios": [2, 1]})
    for reference, estimate in boxes:
        for box, colour, style, label in ((reference, "black", "--", "from reference depth"),
                                          (estimate, "tab:red", "-", "from SGBM depth")):
            if box is None:
                continue
            eight = boxes3d.corners(box, plane)
            ax_top.plot(*np.array([(-eight[i, 1], eight[i, 0]) for i in (0, 1, 2, 3, 0)]).T,
                        style, color=colour, label=label)
        if estimate is None:
            continue
        pixels, z = project(boxes3d.corners(estimate, plane), K, vehicle_from_camera)
        if (z > 0.5).all():
            for i, j in EDGES:
                cv2.line(image, tuple(map(int, pixels[i])), tuple(map(int, pixels[j])),
                         (0, 255, 255), 2, cv2.LINE_AA)
            text = f"{estimate['x']:.0f} m"
            if boxes3d.heading_trusted(estimate):
                text += f", {estimate['heading_deg']:.0f} deg"
            top = pixels[pixels[:, 1].argmin()]
            cv2.putText(image, text, (int(top[0]) - 20, max(int(top[1]) - 5, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    ax_image.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax_image.set_title(f"KITTI {frame}: 3D boxes from SGBM depth and object masks")
    ax_image.axis("off")
    ax_top.plot(0, 0, "k^", ms=10)
    ax_top.set_aspect("equal")
    ax_top.set_xlabel("left-right (m, left is negative)")
    ax_top.set_ylabel("forward (m)")
    ax_top.set_title("Top view")
    ax_top.grid(alpha=0.3)
    handles, labels = ax_top.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax_top.legend(unique.values(), unique.keys(), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"boxes_{frame}.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="number of frames")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, figures = [], 0
    detection = {m: {"objects": 0, "found": 0, "clusters": 0, "frames": 0} for m in METHODS}
    frames = sorted((KITTI / "obj_map").glob("*_10.png"))[: args.limit]
    for index, path in enumerate(frames):
        frame = path.name.split("_")[0]
        ids = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        f, baseline = stereo.read_kitti_calib(KITTI / "calib_cam_to_cam" / f"{frame}.txt")
        K, vehicle_from_camera = pointcloud.read_calibration(frame)
        reference_depth = stereo.disparity_to_depth(
            stereo.read_kitti_disparity(KITTI / "disp_occ_0" / path.name), f, baseline)
        depths = {m: np.load(CACHE / m / f"{frame}.npy").astype(np.float32) for m in METHODS}
        # one road plane per frame, from SGBM points, shared by all boxes of the frame
        scene, _, _ = pointcloud.depth_to_points(depths["SGBM"], K, vehicle_from_camera)
        plane = occupancy.fit_ground_plane(scene)

        targets, shown = [], []
        for obj in np.unique(ids)[1:]:
            mask = ids == obj
            if mask.sum() < objects.MIN_MASK_PX:
                continue
            reference = boxes3d.fit_box(
                object_points(reference_depth, mask, K, vehicle_from_camera, plane), plane)
            if reference is None or reference["visible_x"] > MAX_RANGE_M:
                continue
            targets.append(reference)
            for method in METHODS:
                box = boxes3d.fit_box(
                    object_points(depths[method], mask, K, vehicle_from_camera, plane), plane)
                if method == "SGBM":
                    shown.append((reference, box))
                row = {"frame": frame, "object": int(obj), "method": method,
                       "ref_x": reference["x"], "fitted": box is not None}
                if box:
                    row.update({k: box[k] for k in (
                        "x", "y", "length", "width", "height", "visible_length", "visible_width",
                        "heading_deg")})
                    row["heading_reported"] = boxes3d.heading_trusted(box)
                    row["surface_error_m"] = float(np.hypot(
                        box["visible_x"] - reference["visible_x"],
                        box["visible_y"] - reference["visible_y"]))
                    row["centre_error_m"] = float(np.hypot(box["x"] - reference["x"],
                                                           box["y"] - reference["y"]))
                    row["heading_diff_deg"] = boxes3d.heading_difference(
                        box["heading_deg"], reference["heading_deg"])
                    row["both_headings"] = (row["heading_reported"]
                                            and boxes3d.heading_trusted(reference))
                rows.append(row)

        for method in METHODS:
            clusters = clustered_boxes(depths[method], K, vehicle_from_camera, plane)
            counts = detection[method]
            counts["frames"] += 1
            counts["clusters"] += len(clusters)
            counts["objects"] += len(targets)
            counts["found"] += sum(any(boxes3d.inside_footprint(
                c, t["visible_x"], t["visible_y"], margin=0.5) for c in clusters) for t in targets)

        if shown and figures < FIGURE_FRAMES:
            left = cv2.imread(str(KITTI / "image_2" / path.name))
            draw_figure(frame, left, shown, plane, K, vehicle_from_camera)
            figures += 1
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(frames)} frames", flush=True)

    summary = []
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        fitted = [r for r in mine if r["fitted"]]
        headed = [r for r in fitted if r["both_headings"]]
        counts = detection[method]
        diffs = np.array([r["heading_diff_deg"] for r in headed])
        summary.append({
            "method": method, "objects": len(mine), "fitted_%": 100 * len(fitted) / len(mine),
            "median_surface_diff_m": np.median([r["surface_error_m"] for r in fitted]),
            "median_centre_diff_m": np.median([r["centre_error_m"] for r in fitted]),
            "heading_reported_%": 100 * np.mean([r["heading_reported"] for r in fitted]),
            "heading_compared": len(headed),
            "median_heading_diff_deg": np.median(diffs),
            "heading_within_10deg_%": 100 * np.mean(diffs <= 10),
            "heading_over_45deg_%": 100 * np.mean(diffs > 45),
            "median_length_m": np.median([r["length"] for r in fitted]),
            "median_width_m": np.median([r["width"] for r in fitted]),
            "median_height_m": np.median([r["height"] for r in fitted]),
            "mask_free_found_%": 100 * counts["found"] / counts["objects"],
            "mask_free_boxes_per_frame": counts["clusters"] / counts["frames"],
        })
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows({k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v
                          for k, v in row.items()} for row in summary)
    columns = list(max(rows, key=len))
    with open(OUT / "boxes.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}
                         for r in rows)
    for row in summary:
        print(f"\n{row['method']}")
        for key, value in list(row.items())[1:]:
            print(f"  {key:28s} {float(value):9.2f}")


if __name__ == "__main__":
    main()
