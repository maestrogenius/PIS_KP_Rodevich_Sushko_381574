"""Проверка пересчёта краёв охранной зоны в полигон."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ui.zone import initial_percents, normalize_percents, polygon_from_percents, polygon_json, zones_json


def test_default_zone_roundtrip_on_mot17_frame():
    left, top, right, bottom = initial_percents()
    polygon = polygon_from_percents(1920, 1080, left, top, right, bottom)
    assert polygon == [[100, 400], [600, 400], [600, 1000], [100, 1000]]


def test_polygon_json_uses_current_frame_size():
    raw = polygon_json(200, 100, 10, 20, 50, 80)
    assert raw == "[[20,20],[100,20],[100,80],[20,80]]"


def test_crossed_edges_still_make_a_rectangle():
    polygon = polygon_from_percents(100, 100, 80, 70, 20, 10)
    assert polygon[0][0] < polygon[1][0]
    assert polygon[0][1] < polygon[2][1]


def test_zones_json_keeps_one_polygon_and_lists_several():
    one = [{"left": 10, "top": 20, "right": 50, "bottom": 80}]
    two = one + [{"left": 60, "top": 10, "right": 90, "bottom": 40}]
    assert zones_json(200, 100, one) == "[[20,20],[100,20],[100,80],[20,80]]"
    assert zones_json(200, 100, two) == (
        "[[[20,20],[100,20],[100,80],[20,80]],[[120,10],[180,10],[180,40],[120,40]]]"
    )
    assert zones_json(200, 100, []) == ""


def test_normalize_percents_sorts_and_clamps():
    assert normalize_percents(80, 90, -5, 120) == (0.0, 90.0, 80.0, 100.0)


def test_broken_env_zone_falls_back_to_default():
    left, top, right, bottom = initial_percents("не json")
    polygon = polygon_from_percents(1920, 1080, left, top, right, bottom)
    assert polygon[0] == [100, 400]
    assert polygon[2] == [600, 1000]
