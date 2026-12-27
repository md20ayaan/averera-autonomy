"""Simulated cone tracks seen through the KITTI camera (for testing task 4.6).

Everything here is an ASSUMPTION about what a detector and a stereo camera would produce on
real cones; none of it was measured on real cones. Noise sizes are in the Noise class.
"""
from dataclasses import dataclass

import numpy as np

from track import BLUE, YELLOW, Camera

CONE_HEIGHT_M = 0.325         # a small Formula Student cone
IMAGE_W, IMAGE_H = 1242, 375  # KITTI image size
RANGE_M = (3.0, 50.0)


@dataclass
class Noise:
    scale: float = 1.0           # multiplies all measurement and calibration errors below
    sigma_disp_px: float = 1.0   # stereo disparity error (SGBM objects in task 4.4: 0.85 px)
    sigma_u_px: float = 1.0      # box centre error
    sigma_base_px: float = 1.5   # box bottom edge error
    camera_height_m: float = 0.03   # unknown camera height error, same for the whole frame
    camera_pitch_deg: float = 0.3   # unknown camera tilt error, same for the whole frame
    detect_mid_m: float = 22.0   # distance at which half the cones are found
    detect_slope_m: float = 4.0
    colour_error: float = 0.03   # chance of the wrong colour
    false_per_frame: float = 0.5  # average number of detections where there is no cone

    @classmethod
    def perfect(cls):
        return cls(scale=0.0, detect_mid_m=1e9, colour_error=0.0, false_per_frame=0.0)


def make_track(rng):
    """Random track in a frame where the centreline passes (0, 0) heading along +x at s = 0."""
    s = np.arange(-10.0, 70.0, 0.1)
    curvature = np.zeros_like(s)
    start = 0
    while start < len(s):
        length = int(rng.uniform(8, 20) / 0.1)
        curvature[start:start + length] = 0.0 if rng.random() < 0.3 else \
            np.clip(rng.normal(0, 0.05), -0.11, 0.11)  # tightest turn: radius 9 m
        start += length
    zero = int(10.0 / 0.1)
    heading = np.cumsum(curvature) * 0.1
    heading -= heading[zero]
    x = np.cumsum(np.cos(heading)) * 0.1
    y = np.cumsum(np.sin(heading)) * 0.1
    centre = np.stack([x - x[zero], y - y[zero]], 1)
    normal = np.stack([-np.sin(heading), np.cos(heading)], 1)  # points to the left of travel
    width = rng.uniform(3.0, 4.5)
    cones, colours = [], []
    for side, colour in ((+1, BLUE), (-1, YELLOW)):
        position = rng.uniform(-10, -6)
        while position < 70:
            i = int((position + 10) / 0.1)
            cones.append(centre[i] + side * width / 2 * normal[i])
            colours.append(colour)
            position += rng.uniform(3, 5)
    return {"centre": centre, "cones": np.array(cones), "colours": np.array(colours), "width": width}


def place_vehicle(world, rng):
    """Put the vehicle near the centreline, a little off and a little rotated."""
    offset, heading = rng.uniform(-0.8, 0.8), np.radians(rng.normal(0, 5))
    rotation = np.array([[np.cos(heading), np.sin(heading)], [-np.sin(heading), np.cos(heading)]])
    to_vehicle = lambda p: (p - np.array([0.0, offset])) @ rotation.T
    return {"centre": to_vehicle(world["centre"]), "cones": to_vehicle(world["cones"]),
            "colours": world["colours"], "width": world["width"]}


def simulate_detections(cam: Camera, scene, rng, noise: Noise):
    """What a detector plus stereo camera would report. Returns (detections, truth)."""
    k = noise.scale
    pitch = np.radians(rng.normal(0, noise.camera_pitch_deg)) * k
    shift = rng.normal(0, noise.camera_height_m) * k
    error = np.eye(4)  # the real camera is slightly tilted and at a slightly different height
    error[:3, :3] = [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]]
    error[1, 3] = shift
    cam_from_vehicle = error @ np.linalg.inv(cam.vehicle_from_camera)

    ground = cam.ground_z
    xy = scene["cones"]
    n_true = len(xy)
    false = rng.poisson(noise.false_per_frame)
    xy = np.vstack([xy, np.stack([rng.uniform(5, 30, false), rng.uniform(-8, 8, false)], 1)])
    colour = np.concatenate([scene["colours"], rng.integers(0, 2, false)])
    ids = np.concatenate([np.arange(n_true), -np.ones(false, int)])

    base = np.column_stack([xy, np.full(len(xy), ground)])
    mid = base + [0, 0, CONE_HEIGHT_M / 2]
    pb = base @ cam_from_vehicle[:3, :3].T + cam_from_vehicle[:3, 3]
    pm = mid @ cam_from_vehicle[:3, :3].T + cam_from_vehicle[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam.K[0, 0] * pm[:, 0] / pm[:, 2] + cam.K[0, 2]
        v_mid = cam.K[1, 1] * pm[:, 1] / pm[:, 2] + cam.K[1, 2]
        v_base = cam.K[1, 1] * pb[:, 1] / pb[:, 2] + cam.K[1, 2]
    depth = pm[:, 2]
    visible = (depth > RANGE_M[0]) & (depth < RANGE_M[1]) & (u >= 0) & (u < IMAGE_W) \
        & (v_mid >= 0) & (v_base < IMAGE_H)
    with np.errstate(over="ignore"):
        found = rng.random(len(xy)) < 1 / (1 + np.exp((depth - noise.detect_mid_m) / noise.detect_slope_m))
    detected = visible & found
    # for false detections there is no cone to see, but they are placed in view the same way
    wrong_colour = rng.random(len(xy)) < noise.colour_error
    colour = np.where(wrong_colour, 1 - colour, colour)

    d = detected
    n = d.sum()
    detections = {
        "u": u[d] + rng.normal(0, noise.sigma_u_px * k, n),
        "v_mid": v_mid[d] + rng.normal(0, noise.sigma_base_px * k, n),
        "v_base": v_base[d] + rng.normal(0, noise.sigma_base_px * k, n),
        "disp": cam.focal_times_baseline / depth[d] + rng.normal(0, noise.sigma_disp_px * k, n),
        "colour": colour[d], "true_id": ids[d],
    }
    truth = {"visible_xy": scene["cones"][visible[:n_true]], "visible_colour": scene["colours"][visible[:n_true]],
             "all_xy": scene["cones"], "centre": scene["centre"]}
    return detections, truth
