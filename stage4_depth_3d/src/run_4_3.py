"""Task 4.3: depth -> coloured point cloud in the vehicle frame, filtered and exported.

Usage:  python src/run_4_3.py                       (5 KITTI frames, SGBM depth)
        python src/run_4_3.py --method raft         (RAFT-Stereo depth instead)
        python src/run_4_3.py --frames 000020 000021
"""
import argparse
import csv
import time

import cv2
import numpy as np
import open3d as o3d

import pointcloud
import stereo
from run_4_1 import KITTI, ROOT

OUT = ROOT / "outputs/4_3"
DEFAULT_FRAMES = ("000000", "000010", "000050", "000100", "000150")
VOXEL_M = 0.10  # keep at most one point per 10 cm cube
RANGE_BANDS = ((0, 20), (20, 50), (50, 80))


def make_cloud(points, colours=None):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colours is not None:
        cloud.colors = o3d.utility.Vector3dVector(np.clip(colours, 0, 1))
    return cloud


def filter_cloud(cloud):
    """Voxel thinning, then drop points that are far from their neighbours.

    Returns the filtered cloud and the percentage of points kept in each range band.
    """
    thinned = cloud.voxel_down_sample(VOXEL_M)
    clean, kept = thinned.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    forward = np.asarray(thinned.points)[:, 0]
    keep = np.zeros(len(forward), bool)
    keep[kept] = True
    kept_pct = [100 * keep[(forward >= lo) & (forward < hi)].mean() for lo, hi in RANGE_BANDS]
    return thinned, clean, kept_pct


def fit_road(cloud):
    """Fit the road plane near the car. Returns height of the plane under the origin
    and its tilt away from horizontal, in degrees."""
    xyz = np.asarray(cloud.points)
    near = (xyz[:, 0] > 5) & (xyz[:, 0] < 25) & (np.abs(xyz[:, 1]) < 3) & (xyz[:, 2] < -1.0)
    road = make_cloud(xyz[near])
    (a, b, c, d), inliers = road.segment_plane(0.1, 3, 1000)
    return -d / c, np.degrees(np.arccos(abs(c) / np.linalg.norm([a, b, c]))), len(inliers) / near.sum()


def render(cloud, path, eye, centre, up, size=(1280, 560)):
    """Draw the cloud to a PNG without opening a window."""
    renderer = o3d.visualization.rendering.OffscreenRenderer(*size)
    renderer.scene.set_background([0.06, 0.06, 0.08, 1.0])
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader, material.point_size = "defaultUnlit", 2.0
    renderer.scene.add_geometry("cloud", cloud, material)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)  # red x, green y, blue z
    mesh_material = o3d.visualization.rendering.MaterialRecord()
    mesh_material.shader = "defaultUnlit"
    renderer.scene.add_geometry("axes", axes, mesh_material)
    renderer.scene.camera.set_projection(60.0, size[0] / size[1], 0.1, 300.0,
                                         o3d.visualization.rendering.Camera.FovType.Vertical)
    renderer.scene.camera.look_at(centre, eye, up)
    o3d.io.write_image(str(path), renderer.render_to_image())
    del renderer


CHASE = dict(eye=[-5, 0, 3.0], centre=[15, 0, -1.2], up=[0, 0, 1])  # behind and above the car
TOP_DOWN = dict(eye=[24, 0, 42], centre=[24, 0, 0], up=[1, 0, 0])  # forward is up the image


def near_ground_slice(cloud):
    """For the top-down picture only: drop sky and treetops, which would hide the road."""
    box = o3d.geometry.AxisAlignedBoundingBox([0, -20, -2.2], [50, 20, 1.5])
    return cloud.crop(box)


def depth_for(method, left, right, gt_disp, f, baseline, models):
    if method == "gt":
        disp = gt_disp
    elif method == "sgbm":
        disp = stereo.compute_disparity(models["sgbm"], left, right)
    else:
        disp = models["raft"](left, right)
        disp = np.where(disp > 0, disp, np.nan)
    return stereo.disparity_to_depth(disp, f, baseline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("sgbm", "raft"), default="sgbm")
    parser.add_argument("--frames", nargs="+", default=DEFAULT_FRAMES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = {"sgbm": stereo.make_sgbm()}
    if args.method == "raft":
        import deep
        models["raft"] = deep.RaftStereo()

    table = []
    for frame in args.frames:
        name = f"{frame}_10.png"
        left = cv2.imread(str(KITTI / "image_2" / name))
        right = cv2.imread(str(KITTI / "image_3" / name))
        gt_disp = stereo.read_kitti_disparity(KITTI / "disp_occ_0" / name)
        f, baseline = stereo.read_kitti_calib(KITTI / "calib_cam_to_cam" / f"{frame}.txt")
        K, vehicle_from_camera = pointcloud.read_calibration(frame)

        points, colours, _ = pointcloud.depth_to_points(
            depth_for(args.method, left, right, gt_disp, f, baseline, models), K,
            vehicle_from_camera, left)
        raw = make_cloud(points, colours)
        start = time.perf_counter()
        thinned, clean, kept_pct = filter_cloud(raw)
        filter_s = time.perf_counter() - start

        gt_points, gt_colours, _ = pointcloud.depth_to_points(
            stereo.disparity_to_depth(gt_disp, f, baseline), K, vehicle_from_camera, left)
        gt_cloud = make_cloud(gt_points, gt_colours)
        # for each LiDAR-derived point: how far is the nearest point in our cloud?
        gap = {label: np.asarray(gt_cloud.compute_point_cloud_distance(c))
               for label, c in (("raw", raw), ("filtered", clean))}
        road_z, tilt, road_share = fit_road(clean)

        tag = f"{frame}_{args.method}"
        o3d.io.write_point_cloud(str(OUT / f"{tag}.ply"), clean)
        render(raw, OUT / f"{tag}_raw_chase.png", **CHASE)
        render(clean, OUT / f"{tag}_filtered_chase.png", **CHASE)
        render(near_ground_slice(clean), OUT / f"{tag}_topdown.png", **TOP_DOWN)

        table.append({
            "frame": frame, "method": args.method, "points_raw": len(points),
            "points_thinned": len(thinned.points), "points_final": len(clean.points),
            **{f"kept_{lo}-{hi}m_%": k for (lo, hi), k in zip(RANGE_BANDS, kept_pct)},
            "filter_s": filter_s, "road_z_m": road_z, "road_tilt_deg": tilt,
            "gt_gap_median_raw_m": np.median(gap["raw"]),
            "gt_gap_median_filtered_m": np.median(gap["filtered"]),
            "gt_gap_p90_filtered_m": np.percentile(gap["filtered"], 90),
        })
        print(", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in table[-1].items()), flush=True)

    with open(OUT / f"benchmark_{args.method}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
                         for row in table)


if __name__ == "__main__":
    main()
