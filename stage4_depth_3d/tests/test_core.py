"""Checks of the parts where a silent mistake would hurt most: geometry, the occupancy rules,
hole filling and the cone pipeline. Run:  python -m unittest discover tests -v
No dataset or model files are needed except where a test says so."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import completion  # noqa: E402
import occupancy as occ  # noqa: E402
import pointcloud  # noqa: E402
import sim_cones as sim  # noqa: E402
import stereo  # noqa: E402
import track  # noqa: E402


def synthetic_camera():
    """A camera like KITTI's: 1.63 m above a road that lies 1.70 m below the vehicle origin."""
    K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1]])
    to_vehicle = np.eye(4)
    to_vehicle[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # camera z -> vehicle x, etc.
    to_vehicle[:3, 3] = [0, 0, -0.07]
    return track.Camera(K, to_vehicle, 721.5 * 0.5327, ground_z=-1.70)


class StereoAndGeometry(unittest.TestCase):
    def test_depth_from_disparity(self):
        self.assertAlmostEqual(float(stereo.disparity_to_depth(np.array(35.0), 700, 0.5)), 10.0)
        self.assertAlmostEqual(float(stereo.disparity_to_depth(np.array(30.0), 700, 0.5, doffs=5)), 10.0)

    def test_pfm_reader_flips_rows_and_marks_infinity(self):
        values = np.array([[1, 2, 3], [4, np.inf, 6]], np.float32)  # file order: bottom row first
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.pfm"
            path.write_bytes(b"Pf\n3 2\n-1.0\n" + values[::-1].astype("<f4").tobytes())
            read = stereo.read_pfm(path)
        self.assertEqual(read.shape, (2, 3))
        self.assertEqual(read[0, 0], 1)
        self.assertTrue(np.isnan(read[1, 1]))

    def test_back_projection(self):
        K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
        depth = np.full((480, 640), np.nan)
        depth[240, 370] = 10.0  # 50 px right of the centre, 10 m deep: 1 m to the right
        points, _, pixels = pointcloud.depth_to_points(depth, K, np.eye(4))
        np.testing.assert_allclose(points, [[1.0, 0.0, 10.0]], atol=1e-5)
        self.assertEqual(pixels.tolist(), [[240, 370]])

    def test_road_lands_at_lidar_height(self):
        if not (pointcloud.KITTI_CALIB_VELO / "000000.txt").exists():
            self.skipTest("KITTI calibration not unpacked")
        K, to_vehicle = pointcloud.read_calibration("000000")
        road_point = np.array([0, 1.65, 10.0, 1.0])  # 10 m ahead, camera height below the camera
        x, y, z = (to_vehicle @ road_point)[:3]
        self.assertAlmostEqual(x, 10.0, delta=0.5)
        self.assertAlmostEqual(z, -1.7, delta=0.15)


class Occupancy(unittest.TestCase):
    @staticmethod
    def scene():
        gx, gy = np.meshgrid(np.arange(5, 30, 0.1), np.arange(-8, 8, 0.1))
        ground = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.73)])
        bx, by, bz = np.meshgrid(np.arange(15, 16, 0.1), np.arange(0, 1, 0.1), np.arange(-1.2, -0.2, 0.1))
        box = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])  # a 1 m box about 0.5-1.5 m tall
        keep = ~((ground[:, 0] >= 15) & (ground[:, 0] < 16) & (ground[:, 1] >= 0) & (ground[:, 1] < 1))
        return np.vstack([ground[keep], box])

    @staticmethod
    def cell(grid, x, y):
        return grid[int((x - occ.X_MIN) / occ.RES), int((y - occ.Y_MIN) / occ.RES)]

    def test_free_occupied_and_unknown(self):
        grid = occ.build_grid(self.scene())
        self.assertEqual(self.cell(grid, 15.5, 0.5), occ.OCCUPIED)
        self.assertEqual(self.cell(grid, 10.0, 0.0), occ.FREE)
        self.assertEqual(self.cell(grid, 25.0, 5.0), occ.FREE)
        self.assertEqual(self.cell(grid, 35.0, 0.0), occ.UNKNOWN)   # beyond the data
        self.assertEqual(self.cell(grid, 2.0, 0.0), occ.UNKNOWN)    # closer than the data

    def test_margin_keeps_free_space_away_from_obstacles(self):
        scene = self.scene()
        near = (15.5, 1.3)  # 0.3 m from the box edge
        self.assertEqual(self.cell(occ.build_grid(scene, free_margin_cells=0, strict_free=False), *near), occ.FREE)
        self.assertNotEqual(self.cell(occ.build_grid(scene), *near), occ.FREE)

    def test_flat_road_has_no_obstacles(self):
        flat = self.scene()[:-100]
        flat = flat[flat[:, 2] < -1.7]
        self.assertFalse((occ.build_grid(flat) == occ.OCCUPIED).any())

    def test_cones_are_stamped(self):
        grid = occ.stamp_cones(np.zeros(occ.SHAPE, np.uint8), [(10.0, 2.0)])
        self.assertEqual(self.cell(grid, 10.0, 2.0), occ.OCCUPIED)


class HoleFilling(unittest.TestCase):
    def test_scale_is_recovered_and_holes_filled(self):
        truth = np.tile(np.linspace(5, 50, 200), (100, 1))
        relative = (1 / truth - 0.01) / 0.5  # a network output with unknown scale and offset
        stereo_depth = truth.copy()
        stereo_depth[:, 80:120] = np.nan
        a, b = completion.fit_scale(relative, stereo_depth)
        self.assertAlmostEqual(a, 0.5, places=3)
        self.assertAlmostEqual(b, 0.01, places=4)
        filled = completion.fill_holes(relative, stereo_depth)
        np.testing.assert_allclose(filled, truth, rtol=1e-3)


class ConeTrack(unittest.TestCase):
    def test_noise_free_cones_are_localized_exactly(self):
        cam, rng = synthetic_camera(), np.random.default_rng(1)
        scene = sim.place_vehicle(sim.make_track(rng), rng)
        det, truth = sim.simulate_detections(cam, scene, rng, sim.Noise.perfect())
        true_xy = scene["cones"][det["true_id"]]
        self.assertGreater(len(true_xy), 8)
        for name, tolerance in (("stereo", 1e-6), ("ground contact", 0.01), ("fused", 0.01)):
            xy, _ = track.LOCATORS[name](cam, det)
            self.assertLess(np.nanmax(np.linalg.norm(xy - true_xy, axis=1)), tolerance, name)

    @staticmethod
    def cones_along(radius, spacing=4.0, half_width=1.75):
        """Cones on both sides of a track that bends left with the given radius (None = straight)."""
        def along(s):
            angle = np.zeros_like(s) if radius is None else s / radius
            centre = np.column_stack([s, np.zeros_like(s)]) if radius is None else \
                np.column_stack([radius * np.sin(angle), radius * (1 - np.cos(angle))])
            return centre, np.column_stack([-np.sin(angle), np.cos(angle)])  # normal points left
        s = np.arange(8.0, 40.0, spacing)
        centre, normal = along(s)
        xy = np.vstack([centre + half_width * normal, centre - half_width * normal])
        dense_centre, _ = along(np.arange(0.0, 45.0, 0.05))  # fine sampling to measure error against
        return xy, np.array([track.BLUE] * len(s) + [track.YELLOW] * len(s)), dense_centre

    def test_centreline_of_a_straight_track(self):
        xy, colour, _ = self.cones_along(None)
        result = track.reconstruct_centreline(xy, colour)
        self.assertLess(np.abs(result["y"]).max(), 0.01)
        self.assertAlmostEqual(result["half_width"].mean(), 1.75, delta=0.1)

    def test_centreline_of_a_gentle_bend(self):
        xy, colour, centre = self.cones_along(60.0)  # radius 60 m: a 35 degree turn over 40 m
        result = track.reconstruct_centreline(xy, colour)
        estimated = np.stack([result["x"], result["y"]], 1)
        error = np.sqrt(((estimated[:, None] - centre[None]) ** 2).sum(2)).min(1)
        self.assertLess(error.max(), 0.3)

    def test_a_wrong_coloured_cone_is_ignored(self):
        xy, colour, _ = self.cones_along(None)
        colour = colour.copy()
        colour[3] = track.YELLOW  # one blue cone mislabelled
        result = track.reconstruct_centreline(xy, colour)
        self.assertLess(np.abs(result["y"]).max(), 0.3)

    def test_delaunay_edges_of_a_square_with_a_centre(self):
        points = np.array([[10, 0], [10, 4], [14, 0], [14, 4], [12, 2]], float)
        self.assertEqual(len(track.delaunay_edges(points)), 8)  # four sides and four spokes

    def test_too_few_cones_is_reported_not_guessed(self):
        result = track.reconstruct_centreline(np.array([[10.0, 1], [12, 1], [11, -2]]), np.array([0, 0, 1]))
        self.assertIn("failed", result)


if __name__ == "__main__":
    unittest.main()
