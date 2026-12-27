"""3D box fitting on made-up cars with known size and heading. No data needed."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import boxes3d  # noqa: E402

ROAD = (0.0, 0.0, 1.0, 1.73)  # level road 1.73 m below the sensor


def visible_faces(centre, heading_deg, length=4.2, width=1.7, noise=0.02):
    """Points on the faces of a box that a sensor at the origin can see."""
    rng = np.random.default_rng(0)
    along, across = boxes3d.axes(np.radians(heading_deg))
    points = []
    for normal, half, tangent, span in ((along, length / 2, across, width),
                                        (across, width / 2, along, length)):
        for sign in (1, -1):
            face = np.asarray(centre) + sign * half * normal
            if face @ (sign * normal) >= 0:
                continue  # facing away from the sensor
            t = rng.uniform(-span / 2, span / 2, int(span * 150))
            xy = face + t[:, None] * tangent + rng.normal(0, noise, (len(t), 2))
            points.append(np.column_stack([xy, rng.uniform(-1.4, -0.23, len(t))]))
    return np.vstack(points)


class Boxes(unittest.TestCase):
    def test_two_visible_faces_give_centre_size_and_heading(self):
        for heading in (0, 30, 75, 120):
            box = boxes3d.fit_box(visible_faces((14, 5), heading), ROAD)
            self.assertLess(boxes3d.heading_difference(box["heading_deg"], heading), 3, heading)
            self.assertLess(np.hypot(box["x"] - 14, box["y"] - 5), 0.3, heading)
            self.assertAlmostEqual(box["height"], 1.5, delta=0.1)

    def test_rear_view_only_runs_the_length_away_from_the_sensor(self):
        box = boxes3d.fit_box(visible_faces((15, 0), 0), ROAD)  # straight ahead: only the back
        self.assertLess(boxes3d.heading_difference(box["heading_deg"], 0), 3)
        self.assertAlmostEqual(box["x"], 15, delta=0.3)
        self.assertLess(box["visible_length"], 0.5)   # measured: almost nothing
        self.assertAlmostEqual(box["length"], 4.2)    # assumed
        self.assertFalse(boxes3d.heading_trusted(box))

    def test_stray_points_are_dropped(self):
        car = visible_faces((14, 5), 0)
        stray = np.random.default_rng(1).uniform((30, -3, -1), (31, -2, 0), (15, 3))
        self.assertEqual(len(boxes3d.largest_cluster(np.vstack([car, stray]))), len(car))

    def test_too_few_points_gives_no_box(self):
        self.assertIsNone(boxes3d.fit_box(np.zeros((5, 3)), ROAD))


if __name__ == "__main__":
    unittest.main()
