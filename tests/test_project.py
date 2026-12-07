"""
Простые автотесты для проверки основных функций проекта PIS_KP.
Запуск: .venv/Scripts/python.exe -m pytest -v tests/test_project.py
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Добавляем корень проекта в путь поиска модулей, чтобы тесты работали из любой среды
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.prepare_yolo_dataset import mot_to_yolo_bbox
from src.models.baseline_hog_iou import calculate_iou
from src.inference.tracker import PeopleDetectorTracker, is_point_in_zone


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


def test_is_point_in_zone():
    """Проверяет срабатывание охранной зоны ROI по точке ног человека."""
    zone = [[100, 100], [500, 100], [500, 500], [100, 500]]
    assert is_point_in_zone(250, 150, 350, 300, zone) is True
    assert is_point_in_zone(10, 10, 50, 50, zone) is False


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


def test_tracker_track_video(tmp_path):
    """Проверяет чтение и запись mp4-видео методом track_video() на коротком ролике."""
    input_mp4 = tmp_path / "sample_in.mp4"
    output_mp4 = tmp_path / "sample_out.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(input_mp4), fourcc, 10.0, (640, 480))
    for _ in range(3):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()

    detector = PeopleDetectorTracker()
    result = detector.track_video(
        video_path=input_mp4,
        output_video_path=output_mp4,
        zone_polygon=[[100, 100], [400, 100], [400, 400], [100, 400]],
    )

    assert result["total_frames"] == 3
    assert result["unique_people"] == 0
    assert result["alarm_frames"] == 0
    assert len(result["frames"]) == 3
    assert output_mp4.exists()
    assert output_mp4.stat().st_size > 0
