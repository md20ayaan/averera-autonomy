"""Range and 3D position of individual obstacles from a depth map and an instance mask (task 4.4).

Two different quantities, deliberately kept apart:
  * visible-surface range: distance to the part of the object the camera can see (measured);
  * object centre: the middle of the whole object, including hidden parts (estimated from a prior).
"""
import cv2
import numpy as np

import pointcloud

MIN_MASK_PX = 100            # smaller masks are too coarse to measure
ERODE_PX = 2                 # shrink masks so background pixels at the edge do not leak in
HALF_EXTENT_M = (0.9, 2.3)   # assumed half-size of a road vehicle along the line of sight:
                             # half of a car's width (~1.8 m) to half of its length (~4.5 m)


def measure_object(depth, mask, K, vehicle_from_camera):
    """Visible-surface statistics for one object, in the vehicle frame (x forward, y left).

    Returns None if too few valid depth pixels fall inside the mask.
    """
    kernel = np.ones((3, 3), np.uint8)
    core = cv2.erode(mask.astype(np.uint8), kernel, iterations=ERODE_PX).astype(bool)
    if core.sum() < 20:
        core = mask
    masked = np.where(core, depth, np.nan)
    points, _, _ = pointcloud.depth_to_points(masked, K, vehicle_from_camera)
    if len(points) < 20:
        return None
    x, y, z = (np.median(points[:, i]) for i in range(3))
    return {
        "mask_px": int(mask.sum()),
        "coverage_%": 100 * len(points) / core.sum(),
        "x": x, "y": y, "z": z,                       # median surface point
        "x_near": np.percentile(points[:, 0], 10),    # nearest visible surface
        "spread": 1.4826 * np.median(np.abs(points[:, 0] - x)),
    }


def centre_estimate(x, y):
    """Estimate the object's centre by moving the surface point away from the sensor.

    This is an assumption, not a measurement: the camera cannot see the back of the object.
    Returns (centre_x, centre_y, one-sigma uncertainty of the shift in metres).
    """
    low, high = HALF_EXTENT_M
    shift = (low + high) / 2
    direction = np.array([x, y]) / np.hypot(x, y)
    centre = np.array([x, y]) + shift * direction
    return centre[0], centre[1], (high - low) / np.sqrt(12)  # std of a uniform range


class RangeUncertainty:
    """One-sigma error of the surface range, calibrated on data and tested on other data.

    stereo:  sigma = Z^2 * sigma_d / (f*B)   (a fixed pixel error becomes a larger depth
                                             error the farther away the object is)
    mono:    sigma = Z * sigma_rel           (a single-camera network errs in proportion)
    """

    def __init__(self, kind):
        self.kind, self.value = kind, None

    def fit(self, x_est, x_true, fb):
        if self.kind == "stereo":
            samples = np.abs(fb * (1 / x_est - 1 / x_true))  # error in disparity pixels
        else:
            samples = np.abs(x_est - x_true) / x_true
        self.value = 1.4826 * np.median(samples)             # robust standard deviation
        return self.value

    def sigma(self, x, fb):
        return x**2 * self.value / fb if self.kind == "stereo" else x * self.value
