"""3D boxes and heading from visible points (task 4.5).

Two steps: group the above-road points into objects (by mask, or by clustering alone), then
fit a box standing on the road to each group.

A camera sees only the near faces of a car. Each box therefore has two sizes, kept apart:
  * visible: what the points actually cover (measured);
  * full:    grown away from the sensor to a typical car size (assumed).
Heading is the direction of the long axis, modulo 180 degrees: a single frame cannot tell
the front of a parked car from its back. It is reported only when the view supports it.
"""
import numpy as np
import open3d as o3d

TYPICAL_LENGTH, TYPICAL_WIDTH = 4.2, 1.7  # an ordinary car, metres
SIDE_SEEN_M = 2.2        # a visible edge longer than this must be the car's length, not its width
CLUSTER_EPS_M = 0.5      # points closer than this belong to the same group
CLUSTER_MIN_POINTS = 10
GROUND_CLEARANCE_M = 0.25


def height_above(points, plane):
    """Height of each (N,3) point above the road plane (a, b, c, d)."""
    plane = np.asarray(plane, float)
    return (points @ plane[:3] + plane[3]) / np.linalg.norm(plane[:3])


def cluster(points, eps=CLUSTER_EPS_M, min_points=CLUSTER_MIN_POINTS):
    """DBSCAN label of each point (-1 = noise)."""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return np.array(cloud.cluster_dbscan(eps=eps, min_points=min_points))


def largest_cluster(points):
    """Drop stray background points: keep only the biggest group."""
    labels = cluster(points)
    if (labels >= 0).sum() == 0:
        return points[:0]
    return points[labels == np.bincount(labels[labels >= 0]).argmax()]


def axes(angle):
    return (np.array([np.cos(angle), np.sin(angle)]),
            np.array([-np.sin(angle), np.cos(angle)]))


def fit_angle(xy, step_deg=1.0):
    """Angle (0-90 degrees) of the rectangle whose edges the top-view points hug best.

    Seen from above, a car's near faces form a straight line or an "L". For each candidate
    angle, score how close every point lies to an edge of the enclosing rectangle.
    """
    angles = np.radians(np.arange(0.0, 90.0, step_deg))
    scores = []
    for angle in angles:
        distances = []
        for axis in axes(angle):
            along = xy @ axis
            low, high = np.percentile(along, [2, 98])  # ignore a few stray points
            distances.append(np.minimum(np.abs(along - low), np.abs(high - along)))
        scores.append(np.sum(1 / np.maximum(np.minimum(*distances), 0.05)))
    return float(angles[int(np.argmax(scores))])


def fit_box(points, plane):
    """Fit a box to one object's points (vehicle frame). Returns None if there are too few."""
    if len(points) < 20:
        return None
    xy = points[:, :2].astype(np.float64)
    basis = axes(fit_angle(xy))
    spans = [np.percentile(xy @ axis, [2, 98]) for axis in basis]
    sizes = [high - low for low, high in spans]
    # Which axis is the car's length? A long visible edge is the length. A short one (we see
    # only the back or front) is the width, so the length runs the other way.
    longer = int(sizes[1] > sizes[0])
    length_axis = longer if sizes[longer] > SIDE_SEEN_M else 1 - longer
    order = (length_axis, 1 - length_axis)

    centre, visible_centre = np.zeros(2), np.zeros(2)
    full = []
    for index, typical in zip(order, (TYPICAL_LENGTH, TYPICAL_WIDTH)):
        axis, (low, high) = basis[index], spans[index]
        size = max(high - low, typical)
        # grow away from the sensor: keep the edge nearest to it where it was measured
        if low > 0:
            middle = low + size / 2
        elif high < 0:
            middle = high - size / 2
        else:  # the sensor looks straight at this edge, so grow equally both ways
            middle = (low + high) / 2
        centre += middle * axis
        visible_centre += (low + high) / 2 * axis
        full.append(size)

    heights = height_above(points, plane)
    axis = basis[length_axis]
    return {
        "x": float(centre[0]), "y": float(centre[1]),
        "length": float(full[0]), "width": float(full[1]),
        "height": float(np.percentile(heights, 98)),
        "visible_x": float(visible_centre[0]), "visible_y": float(visible_centre[1]),
        "visible_length": float(sizes[order[0]]), "visible_width": float(sizes[order[1]]),
        "heading_deg": float(np.degrees(np.arctan2(axis[1], axis[0])) % 180),
        "points": len(points),
    }


def heading_trusted(box):
    """Heading is reported only for near objects with a long, well-sampled side in view."""
    return box["visible_length"] > SIDE_SEEN_M and box["points"] >= 200 and box["x"] < 30


def heading_difference(a, b):
    """Smallest angle between two headings, each modulo 180 degrees."""
    d = abs(a - b) % 180
    return min(d, 180 - d)


def corners(box, plane):
    """The 8 corners (vehicle frame) of a box standing on the road: 4 bottom then 4 top."""
    along, across = axes(np.radians(box["heading_deg"]))
    half_l, half_w = box["length"] / 2, box["width"] / 2
    base = np.array([[box["x"], box["y"]] + i * half_l * along + j * half_w * across
                     for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    a, b, c, d = plane
    ground = -(a * base[:, 0] + b * base[:, 1] + d) / c
    return np.vstack([np.column_stack([base, ground]),
                      np.column_stack([base, ground + box["height"]])])


def inside_footprint(box, x, y, margin=0.0):
    along, across = axes(np.radians(box["heading_deg"]))
    offset = np.array([x - box["x"], y - box["y"]])
    return (abs(offset @ along) <= box["length"] / 2 + margin
            and abs(offset @ across) <= box["width"] / 2 + margin)
