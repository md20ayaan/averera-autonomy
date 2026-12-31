import math

from lidar_reader.filter_math import (
    count_valid, limit_range, remove_body, remove_speckles)

DEG = math.radians(1)


def test_limit_range_keeps_inf():
    out = limit_range([0.05, 1.0, 13.0, math.inf], 0.15, 12.0)
    assert math.isnan(out[0]) and out[1] == 1.0 and math.isnan(out[2])
    assert out[3] == math.inf


def test_body_box_removes_only_inside():
    ranges = [1.0] * 360
    ranges[0] = 0.2     # front, inside the box
    ranges[180] = 0.2   # back, outside the box
    out = remove_body(ranges, 0.0, DEG, (0.3, 0.1, 0.15, 0.15))
    assert math.isnan(out[0]) and out[180] == 0.2
    assert count_valid(out) == 359


def test_body_box_uses_front_offset():
    ranges = [1.0] * 360
    ranges[90] = 0.2
    out = remove_body(ranges, 0.0, DEG, (0.3, 0.1, 0.1, 0.1), front_offset_deg=90.0)
    assert math.isnan(out[90])


def test_body_box_off_by_default():
    assert remove_body([0.1] * 4, 0.0, DEG, (0.0, 0.0, 0.0, 0.0)) == [0.1] * 4


def test_speckle_removed_but_small_object_kept():
    ranges = [3.0] * 360
    ranges[50] = 1.0                 # lone point: noise
    ranges[100] = ranges[101] = 1.0  # two beams: a thin leg
    out = remove_speckles(ranges)
    assert math.isnan(out[50])
    assert out[100] == out[101] == 1.0
    assert len(out) == 360
