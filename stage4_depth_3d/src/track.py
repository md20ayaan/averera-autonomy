"""Cone localization and track reconstruction (task 4.6).

Input: cone detections (pixel position, colour, and optionally a stereo disparity).
Output: cone positions in the vehicle frame and a candidate track centreline.

Conventions: vehicle frame x forward, y left, z up. Blue cones mark the left edge of the
track and yellow cones the right edge (Formula Student convention).
"""
from dataclasses import dataclass

import cv2
import numpy as np

BLUE, YELLOW = 0, 1
TRACK_WIDTH_M = (2.5, 6.0)    # a pair of cones farther or closer apart is not across the track
POLY_DEGREE = 3
MAX_OFF_CURVE_M = 0.75        # a midpoint farther from the fitted curve is dropped
MAX_EDGE_SKEW = 0.5           # |cos| of the angle between a cone pair's line and the path direction
MAX_GAP_M = 8.0               # longer stretches without a cone pair are flagged as missing
MAX_SLOPE = 3.0               # a centreline steeper than this (about 70 degrees) is not believable
ASSUMED_SIGMA_DISP_PX = 1.0   # stereo disparity error the pipeline expects
ASSUMED_SIGMA_BASE_PX = 1.5   # error of the cone base pixel the pipeline expects


@dataclass
class Camera:
    K: np.ndarray                 # 3x3 camera matrix
    vehicle_from_camera: np.ndarray  # 4x4 pose of the camera in the vehicle frame
    focal_times_baseline: float   # stereo constant f*B in pixel*metres
    ground_z: float               # road height in the vehicle frame (about -1.7 m)

    @property
    def centre(self):
        return self.vehicle_from_camera[:3, 3]

    @property
    def height_above_road(self):
        return self.centre[2] - self.ground_z


def _rays(cam, u, v):
    """Camera-frame rays with z = 1 through pixels (u, v): multiply by depth to get a point."""
    pixels = np.stack([u, v, np.ones_like(u)])
    return (np.linalg.inv(cam.K) @ pixels).T


def _to_vehicle(cam, points_camera):
    return points_camera @ cam.vehicle_from_camera[:3, :3].T + cam.centre


def locate_stereo(cam, det):
    """Cone position from stereo depth at the middle of the cone. Returns xy (N,2), depth (N)."""
    disparity = np.where(det["disp"] > 0.3, det["disp"], np.nan)
    depth = cam.focal_times_baseline / disparity
    points = _to_vehicle(cam, _rays(cam, det["u"], det["v_mid"]) * depth[:, None])
    return points[:, :2], depth


def locate_ground(cam, det):
    """Cone position from where its base touches the road: intersect the pixel's ray with the
    road plane. Needs the camera height and tilt to be right, but no depth."""
    direction = _rays(cam, det["u"], det["v_base"]) @ cam.vehicle_from_camera[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (cam.ground_z - cam.centre[2]) / direction[:, 2]
    t = np.where((direction[:, 2] < -1e-3) & (t > 0), t, np.nan)
    return (cam.centre + t[:, None] * direction)[:, :2], t  # t equals the camera-frame depth


def locate_fused(cam, det):
    """Weight stereo and ground-contact depth by their expected errors (error grows as Z^2)."""
    xy_s, z_s = locate_stereo(cam, det)
    xy_g, z_g = locate_ground(cam, det)
    sigma_s = z_s**2 * ASSUMED_SIGMA_DISP_PX / cam.focal_times_baseline
    sigma_g = z_g**2 * ASSUMED_SIGMA_BASE_PX / (cam.K[1, 1] * cam.height_above_road)
    weight_s = np.where(np.isfinite(sigma_s), 1 / sigma_s**2, 0.0)
    weight_g = np.where(np.isfinite(sigma_g), 1 / sigma_g**2, 0.0)
    depth = (np.nan_to_num(z_s) * weight_s + np.nan_to_num(z_g) * weight_g) / (weight_s + weight_g)
    depth = np.where(weight_s + weight_g > 0, depth, np.nan)
    return _to_vehicle(cam, _rays(cam, det["u"], det["v_mid"]) * depth[:, None])[:, :2], depth


LOCATORS = {"stereo": locate_stereo, "ground contact": locate_ground, "fused": locate_fused}


def detection_from_box(cam, box, colour, depth_map=None):
    """Turn a detector's box (x1, y1, x2, y2) into the detection format used here.

    depth_map (metres, NaN = unknown, same size as the left image) supplies the stereo
    disparity: the median depth of the box's central region. Without it, only ground contact works.
    """
    x1, y1, x2, y2 = box
    det = {"u": (x1 + x2) / 2, "v_mid": (y1 + y2) / 2, "v_base": y2, "colour": colour,
           "disp": np.nan}
    if depth_map is not None:
        w, h = x2 - x1, y2 - y1
        window = depth_map[int(y1 + h / 4):int(y2 - h / 4) + 1, int(x1 + w / 4):int(x2 - w / 4) + 1]
        window = window[np.isfinite(window) & (window > 0)]
        if len(window):
            det["disp"] = cam.focal_times_baseline / np.median(window)
    return det


def delaunay_edges(points):
    """Edges of the Delaunay triangulation (pairs of point indices), using OpenCV."""
    subdivision = cv2.Subdiv2D((0, 0, 400, 400))
    shift = np.array([100.0, 200.0])  # the structure only accepts points inside its rectangle
    index = {}
    for i, p in enumerate(points):
        q = np.float32(p + shift)
        subdivision.insert((float(q[0]), float(q[1])))
        index[(q[0], q[1])] = i
    edges = set()
    for tri in subdivision.getTriangleList():
        corners = [index.get((np.float32(tri[2 * k]), np.float32(tri[2 * k + 1]))) for k in range(3)]
        if None in corners:  # triangle touches the structure's own bounding vertices
            continue
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.add((min(corners[a], corners[b]), max(corners[a], corners[b])))
    return edges


def _degree(n_pairs):
    """Use a simple curve when there are few cone pairs, so noise cannot be fitted exactly."""
    return 1 if n_pairs < 4 else 2 if n_pairs < 7 else POLY_DEGREE


def _agrees(mid, edge, coeffs, limit):
    """Which cone pairs sit on the curve and lie across it (not along it)?"""
    slope = np.polyval(np.polyder(coeffs), mid[:, 0])
    off_curve = np.abs(mid[:, 1] - np.polyval(coeffs, mid[:, 0])) / np.sqrt(1 + slope**2)
    along = np.stack([np.ones_like(slope), slope], 1)
    skew = np.abs(np.sum(edge * along, 1)) / np.linalg.norm(along, axis=1)
    return (off_curve <= limit) & (skew <= MAX_EDGE_SKEW)


def _consensus(mid, edge, limit=1.0):
    """Largest set of cone pairs that agree on one straight line (tried through every two
    midpoints). Robust to wrong pairs, unlike a fit to everything."""
    best, best_score = np.zeros(len(mid), bool), (0, 0.0)
    for i in range(len(mid)):
        for j in range(i + 1, len(mid)):
            d = mid[j] - mid[i]
            if abs(d[0]) < 0.5:
                continue
            slope = d[1] / d[0]
            agree = _agrees(mid, edge, np.array([slope, mid[i, 1] - slope * mid[i, 0]]), limit)
            score = (agree.sum(), -np.abs(mid[agree, 1] - (mid[i, 1] + slope * (mid[agree, 0] - mid[i, 0]))).sum())
            if score > best_score:
                best, best_score = agree, score
    return best


def reconstruct_centreline(xy, colour):
    """Candidate centreline from cone positions xy (N,2) and colours (N).

    Steps: Delaunay triangulation of all cones -> keep edges joining a blue and a yellow cone
    at a plausible track width -> their midpoints lie on the centreline -> fit a cubic y(x),
    dropping midpoints that disagree with it.

    Returns a dict with 'x', 'y' (samples every 1 m), 'half_width', 'gaps' (stretches with no
    support), 'pairs' (supporting cone pairs), or {'failed': reason}.
    """
    # ignore failed estimates and cones that are absurdly far away (bad depth)
    ok = np.all(np.isfinite(xy), axis=1)
    ok &= (xy[:, 0] > -5) & (xy[:, 0] < 100) & (np.abs(xy[:, 1]) < 50)
    xy, colour = xy[ok], colour[ok]
    if (colour == BLUE).sum() < 2 or (colour == YELLOW).sum() < 2:
        return {"failed": "fewer than two cones of one colour"}
    if len(xy) < 4:
        return {"failed": "too few cones"}

    pairs = [(a, b) for a, b in delaunay_edges(xy) if colour[a] != colour[b]]
    pairs = [(a, b) for a, b in pairs
             if TRACK_WIDTH_M[0] <= np.linalg.norm(xy[a] - xy[b]) <= TRACK_WIDTH_M[1]]
    if len(pairs) < 2:
        return {"failed": "no plausible cone pairs"}
    pairs = np.array(pairs)
    mid = (xy[pairs[:, 0]] + xy[pairs[:, 1]]) / 2
    edge = xy[pairs[:, 0]] - xy[pairs[:, 1]]
    width = np.linalg.norm(edge, axis=1)
    edge = edge / width[:, None]

    keep = _consensus(mid, edge)
    if keep.sum() < 2:
        return {"failed": "pairs disagree with each other"}
    for _ in range(3):  # refine: fit a curve to the agreeing pairs, then re-test every pair
        coeffs = np.polyfit(mid[keep, 0], mid[keep, 1], _degree(keep.sum()))
        keep = _agrees(mid, edge, coeffs, MAX_OFF_CURVE_M)
        if keep.sum() < 2:
            return {"failed": "pairs disagree with each other"}
    coeffs = np.polyfit(mid[keep, 0], mid[keep, 1], _degree(keep.sum()))

    xs = mid[keep, 0]
    order = np.argsort(xs)
    samples = np.unique(np.append(np.arange(np.ceil(xs.min()), xs.max(), 1.0), xs.max()))
    if np.max(np.abs(np.polyval(np.polyder(coeffs), samples))) > MAX_SLOPE:
        return {"failed": "implausible curve (conflicting cone pairs)"}
    gaps = [(a, b) for a, b in zip(xs[order][:-1], xs[order][1:]) if b - a > MAX_GAP_M]
    return {"x": samples, "y": np.polyval(coeffs, samples),
            "half_width": np.interp(samples, xs[order], width[keep][order] / 2),
            "gaps": gaps, "pairs": pairs[keep], "midpoints": mid[keep]}
