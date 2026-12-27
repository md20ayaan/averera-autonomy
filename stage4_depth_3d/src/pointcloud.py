"""Depth image -> 3D points in the vehicle frame (task 4.3). Plain NumPy; no Open3D needed.

Vehicle frame = the KITTI Velodyne frame: x forward, y left, z up, origin at the LiDAR
(about 1.7 m above the road). The camera frame is x right, y down, z forward.
"""
from pathlib import Path

import numpy as np

KITTI_CALIB_CAMS = Path(__file__).resolve().parent.parent / "data/kitti/training/calib_cam_to_cam"
KITTI_CALIB_VELO = Path(__file__).resolve().parent.parent / "data/kitti/training/calib_velo_to_cam"


def _read_numbers(path):
    rows = {}
    for line in open(path):
        if ":" in line:
            key, values = line.split(":", 1)
            try:
                rows[key] = np.array(values.split(), dtype=float)
            except ValueError:  # the calib_time line is text
                pass
    return rows


def _homogeneous(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    return matrix


def read_calibration(frame_id):
    """Return (K, vehicle_from_camera) for the left colour camera (camera 2).

    K is the 3x3 pinhole matrix of the rectified image. vehicle_from_camera is a 4x4
    matrix taking camera-frame points to the vehicle frame.
    """
    cams = _read_numbers(KITTI_CALIB_CAMS / f"{frame_id}.txt")
    velo = _read_numbers(KITTI_CALIB_VELO / f"{frame_id}.txt")
    projection = cams["P_rect_02"].reshape(3, 4)
    K = projection[:, :3]
    # Camera 2 sits a few centimetres from the reference camera 0; P encodes that as K @ t.
    shift = _homogeneous(np.eye(3), np.linalg.solve(K, projection[:, 3]))
    rectify = _homogeneous(cams["R_rect_00"].reshape(3, 3), np.zeros(3))
    cam0_from_velo = rectify @ _homogeneous(velo["R"].reshape(3, 3), velo["T"])
    cam2_from_velo = shift @ cam0_from_velo
    return K, np.linalg.inv(cam2_from_velo)


def depth_to_points(depth, K, vehicle_from_camera, image_bgr=None, min_depth=0.5, max_depth=80.0):
    """Back-project every valid depth pixel to a 3D point.

    Returns points (N,3) in the vehicle frame, colours (N,3) as RGB in 0..1 (or None), and
    pixels (N,2) as (row, column) so later tasks can link a point to its image pixel.
    """
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    rows, cols = np.nonzero(valid)
    z = depth[rows, cols].astype(np.float64)
    x = (cols - K[0, 2]) * z / K[0, 0]
    y = (rows - K[1, 2]) * z / K[1, 1]
    camera_points = np.stack([x, y, z, np.ones_like(z)])
    points = (vehicle_from_camera @ camera_points)[:3].T
    colours = None if image_bgr is None else image_bgr[rows, cols][:, ::-1] / 255.0
    return points.astype(np.float32), colours, np.stack([rows, cols], axis=1)
