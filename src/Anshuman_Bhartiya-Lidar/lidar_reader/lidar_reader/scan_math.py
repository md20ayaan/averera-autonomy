"""Plain-Python scan maths. No ROS here, so it is easy to test."""
import math
from statistics import median

# ROS convention: 0 deg = front, +90 = left, -90 = right (counter-clockwise).
SECTORS = [
    ('FRONT', 0), ('FRONT-LEFT', 45), ('LEFT', 90), ('BACK-LEFT', 135),
    ('BACK', 180), ('BACK-RIGHT', -135), ('RIGHT', -90), ('FRONT-RIGHT', -45),
]


def wrap_deg(angle):
    """Wrap an angle to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def beam_angle_deg(i, angle_min, angle_increment, front_offset_deg=0.0):
    """Angle of beam i in degrees, with 0 at the front of the robot."""
    return wrap_deg(math.degrees(angle_min + i * angle_increment) - front_offset_deg)


def is_valid(r, range_min, range_max):
    """A usable reading is a finite number inside the sensor's limits."""
    return math.isfinite(r) and range_min <= r <= range_max


def to_xy(r, angle_deg):
    """Polar (r, angle) to Cartesian: x is forward, y is left."""
    a = math.radians(angle_deg)
    return r * math.cos(a), r * math.sin(a)


def beams(ranges, angle_min, angle_increment, range_min, range_max, front_offset_deg=0.0):
    """List of (index, angle_deg, range, valid) for one scan."""
    return [(i, beam_angle_deg(i, angle_min, angle_increment, front_offset_deg),
             r, is_valid(r, range_min, range_max)) for i, r in enumerate(ranges)]


def sector_index(angle_deg):
    """Which 45-degree sector an angle falls in (index into SECTORS)."""
    return int(((angle_deg + 22.5) % 360.0) // 45.0) % 8


def summarize(beam_list):
    """Per sector: name, nearest (m), angle of nearest, median (m), valid %."""
    groups = [[] for _ in SECTORS]
    totals = [0] * len(SECTORS)
    for _, angle, r, valid in beam_list:
        k = sector_index(angle)
        totals[k] += 1
        if valid:
            groups[k].append((r, angle))
    rows = []
    for (name, _), good, total in zip(SECTORS, groups, totals):
        pct = 100.0 * len(good) / total if total else 0.0
        if good:
            r, angle = min(good)
            rows.append((name, r, angle, median(g[0] for g in good), pct))
        else:
            rows.append((name, None, None, None, pct))
    return rows


def format_table(rows):
    lines = [f"{'DIRECTION':<12}{'NEAREST':>10}{'AT ANGLE':>11}{'MEDIAN':>10}{'VALID':>8}"]
    for name, near, angle, med, pct in rows:
        if near is None:
            lines.append(f"{name:<12}{'--':>10}{'--':>11}{'--':>10}{pct:>7.0f}%")
        else:
            lines.append(f"{name:<12}{near:>8.2f} m{angle:>7.0f} deg{med:>8.2f} m{pct:>7.0f}%")
    return '\n'.join(lines)
