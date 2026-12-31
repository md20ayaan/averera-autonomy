import math

from lidar_reader.scan_math import (
    SECTORS, beam_angle_deg, beams, is_valid, sector_index, summarize, to_xy)


def test_beam_angle_and_offset():
    assert math.isclose(beam_angle_deg(0, 0.0, 0.01), 0.0)
    assert math.isclose(beam_angle_deg(270, 0.0, math.radians(1)), -90.0)  # 0..360 scans wrap
    assert math.isclose(beam_angle_deg(0, 0.0, 0.01, front_offset_deg=90), -90.0)


def test_validity():
    assert is_valid(1.0, 0.05, 12.0)
    for bad in (math.inf, math.nan, 0.0, 13.0):
        assert not is_valid(bad, 0.05, 12.0)


def test_xy_left_is_positive_y():
    x, y = to_xy(2.0, 90.0)
    assert abs(x) < 1e-9 and math.isclose(y, 2.0)


def test_every_sector_centre():
    for k, (_, centre) in enumerate(SECTORS):
        assert sector_index(centre) == k


def test_summary_finds_object_on_left():
    ranges = [3.0] * 360
    ranges[90] = 0.5
    ranges[0] = math.inf
    rows = {r[0]: r for r in summarize(beams(ranges, 0.0, math.radians(1), 0.05, 12.0))}
    assert rows['LEFT'][1] == 0.5 and round(rows['LEFT'][2]) == 90
    assert rows['FRONT'][1] == 3.0 and rows['FRONT'][4] < 100
