"""Scan filtering in plain Python. No ROS here, so it is easy to test.

A removed reading becomes NaN ("ignore this beam"). inf ("nothing detected")
is left alone. The number of beams never changes, so angles stay correct.
"""
import math

from lidar_reader.scan_math import beam_angle_deg, to_xy


def limit_range(ranges, min_range, max_range):
    """Remove finite readings that are too close or too far to trust."""
    return [math.nan if math.isfinite(r) and not min_range <= r <= max_range else r
            for r in ranges]


def remove_body(ranges, angle_min, angle_increment, box, front_offset_deg=0.0):
    """Remove points on the car itself.

    box = (front, back, left, right): metres from the LiDAR to each car edge.
    All zeros switches this off.
    """
    front, back, left, right = box
    if not any(box):
        return list(ranges)
    out = []
    for i, r in enumerate(ranges):
        if math.isfinite(r):
            x, y = to_xy(r, beam_angle_deg(i, angle_min, angle_increment, front_offset_deg))
            if -back <= x <= front and -right <= y <= left:
                r = math.nan
        out.append(r)
    return out


def remove_speckles(ranges, window=2, tolerance=0.05):
    """Remove lone points: no neighbour within `window` beams at a similar distance.

    "Similar" means within 5 cm, or within 5% of the distance if that is larger
    (with the default tolerance). The scan is treated as a full circle.
    """
    n = len(ranges)
    out = list(ranges)
    for i, r in enumerate(ranges):
        if not math.isfinite(r):
            continue
        limit = max(tolerance, tolerance * r)
        near = (ranges[(i + d) % n] for d in range(-window, window + 1) if d)
        if not any(math.isfinite(q) and abs(q - r) <= limit for q in near):
            out[i] = math.nan
    return out


def count_valid(ranges):
    return sum(1 for r in ranges if math.isfinite(r))
