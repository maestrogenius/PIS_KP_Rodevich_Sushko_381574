"""
Простые автотесты для проверки основных функций проекта PIS_KP.
Запуск: .venv/Scripts/python.exe -m pytest -v tests/test_project.py
"""

import sys
from pathlib import Path
import numpy as np

# Добавляем корень проекта в путь поиска модулей, чтобы тесты работали из любой среды
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare_yolo_dataset import mot_to_yolo_bbox
from src.models.baseline_hog_iou import calculate_iou
from src.inference.tracker import PeopleDetectorTracker, is_point_in_zone, parse_demo_zone, DEFAULT_DEMO_ZONE


def test_mot_to_yolo_bbox():
    """Проверяет пересчет координат из пикселей MOT17 в формат YOLO (от 0 до 1)."""
    xc, yc, nw, nh = mot_to_yolo_bbox(100, 100, 200, 400, 1000, 1000)
    assert round(xc, 4) == 0.2
    assert round(yc, 4) == 0.3
    assert round(nw, 4) == 0.2
    assert round(nh, 4) == 0.4


def test_calculate_iou():
    """Проверяет расчет пересечения двух прямоугольников IoU."""
    same = calculate_iou([0, 0, 100, 100], [0, 0, 100, 100])
    apart = calculate_iou([0, 0, 100, 100], [200, 200, 300, 300])
    assert same == 1.0
    assert apart == 0.0


def test_parse_demo_zone():
    """Проверяет чтение прямоугольника охранной зоны из строки DEMO_ZONE."""
    assert parse_demo_zone(None) == DEFAULT_DEMO_ZONE
    assert parse_demo_zone("  ") == DEFAULT_DEMO_ZONE
    assert parse_demo_zone("[[10, 20], [30, 20], [30, 40], [10, 40]]") == [
        [10, 20],
        [30, 20],
        [30, 40],
        [10, 40],
    ]
    try:
        parse_demo_zone("не json")
        assert False, "битый DEMO_ZONE должен давать ошибку"
    except ValueError:
        pass


def test_is_point_in_zone():
    """Проверяет срабатывание охранной зоны ROI по точке ног человека."""
    zone = [[100, 100], [500, 100], [500, 500], [100, 500]]
    assert is_point_in_zone(250, 150, 350, 300, zone) is True
    assert is_point_in_zone(10, 10, 50, 50, zone) is False
    zones = [
        [[100, 100], [200, 100], [200, 200], [100, 200]],
        [[300, 300], [400, 300], [400, 400], [300, 400]],
    ]
    assert is_point_in_zone(320, 300, 380, 380, zones) is True
    assert is_point_in_zone(10, 10, 50, 50, zones) is False


def test_tracker_predict_image():
    """Проверяет загрузку основной модели и формат словаря ответа на пустом кадре."""
    detector = PeopleDetectorTracker()
    empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.predict_image(empty_frame, zone_polygon=[[100, 100], [400, 100], [400, 400], [100, 400]])

    assert "total_people" in result
    assert "alarm" in result
    assert "detections" in result
    assert result["total_people"] == 0
    assert result["alarm"] is False
