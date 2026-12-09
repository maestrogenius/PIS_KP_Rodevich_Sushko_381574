"""
Простые автотесты для REST API (src/api/app.py).
Проверяют работоспособность всех эндпоинтов, обработку ошибок (код 400)
и запись лога в logs/api_requests.jsonl.

Запуск:
    .venv\\Scripts\\python.exe -m pytest -v tests/test_api.py
"""

import sys
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np

# Добавляем корень проекта в путь поиска модулей
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.app import LOGS_PATH, app


def make_test_jpg_bytes():
    """Создает простой черный кадр 640x480 и кодирует его в JPEG-байты."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def make_test_mp4_bytes(tmp_path, num_frames=3):
    """Создает короткий тестовый MP4-ролик и возвращает его байты."""
    vid_path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (640, 480))
    for _ in range(num_frames):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()
    return vid_path.read_bytes()


def test_health():
    """Проверяет эндпоинт проверки состояния GET /health."""
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["default_model"] == "best_1280"
    assert "device" in body


def test_detect_image_ok():
    """Проверяет корректный запрос POST /detect-image и запись в файл лога."""
    jpg_bytes = make_test_jpg_bytes()
    with TestClient(app) as client:
        resp = client.post(
            "/detect-image",
            files={"file": ("test.jpg", jpg_bytes, "image/jpeg")},
            data={
                "model_name": "best_1280",
                "conf_threshold": "0.25",
                "zone_polygon": "[[100,100],[400,100],[400,400],[100,400]]",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_people"] == 0
    assert body["alarm"] is False
    assert body["elapsed_ms"] > 0
    assert len(body["annotated_image_base64"]) > 100
    assert LOGS_PATH.exists()


def test_detect_image_invalid_inputs():
    """Проверяет обработку пустого файла, битой картинки, неверного полигона и модели."""
    jpg_bytes = make_test_jpg_bytes()
    with TestClient(app) as client:
        r_empty = client.post("/detect-image", files={"file": ("empty.jpg", b"", "image/jpeg")})
        r_broken = client.post("/detect-image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
        r_model = client.post(
            "/detect-image",
            files={"file": ("test.jpg", jpg_bytes, "image/jpeg")},
            data={"model_name": "unknown_model"},
        )
        r_poly = client.post(
            "/detect-image",
            files={"file": ("test.jpg", jpg_bytes, "image/jpeg")},
            data={"zone_polygon": "bad-json"},
        )
    assert r_empty.status_code == 400
    assert r_broken.status_code == 400
    assert r_model.status_code == 400
    assert r_poly.status_code == 400


def test_track_video_ok_and_download(tmp_path):
    """Проверяет обработку короткого видео POST /track-video и выдачу файла GET /videos/{id}."""
    mp4_bytes = make_test_mp4_bytes(tmp_path, num_frames=3)
    with TestClient(app) as client:
        resp = client.post(
            "/track-video",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
            data={"model_name": "best_1280", "conf_threshold": "0.25"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_frames"] == 3
        assert body["unique_people"] == 0

        vid_resp = client.get(f"/videos/{body['output_video_id']}")
        assert vid_resp.status_code == 200
        assert len(vid_resp.content) > 0
