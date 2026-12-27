"""Open an exported point cloud in an interactive Open3D window.

Usage:  python src/view_cloud.py outputs/4_3/000010_sgbm.ply
Mouse: left-drag rotates, wheel zooms, Shift+left-drag pans. Axes: red x forward, green y left, blue z up.
"""
import sys

import open3d as o3d

cloud = o3d.io.read_point_cloud(sys.argv[1])
axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
o3d.visualization.draw_geometries([cloud, axes], window_name=sys.argv[1])
