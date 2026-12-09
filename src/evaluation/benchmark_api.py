"""
Простой замер производительности REST API (время отклика, пропускная способность
и потребление ресурсов CPU, RAM и GPU VRAM).
Сохраняет итоговую таблицу в reports/performance/api_benchmark.csv.

Запуск:
    .venv\\Scripts\\python.exe src/evaluation/benchmark_api.py
"""

import csv
import os
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import numpy as np
import psutil
import torch

# Добавляем корень проекта в путь поиска модулей (файл лежит в src/evaluation/, поэтому parents[2])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.api.app import app


SAMPLE_IMAGE = Path("data/raw/MOT17/MOT17-09-FRCNN/img1/000001.jpg")
SAMPLE_VIDEO = Path("reports/demo_video_input.mp4")
REPORT_CSV = Path("reports/performance/api_benchmark.csv")
DEMO_ZONE = "[[100,400],[600,400],[600,1000],[100,1000]]"

MODELS_TO_TEST = ["best_1280", "yolo11s_coco"]
IMAGE_RUNS = 20


def get_ram_mb(proc):
    """Возвращает текущее потребление оперативной памяти процессом в МБ."""
    return round(proc.memory_info().rss / (1024 * 1024), 1)


def get_gpu_vram_mb():
    """Возвращает пиковое выделение памяти GPU PyTorch в МБ (или 0 на CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)


def benchmark_image_endpoint(client, proc, model_key, img_bytes):
    """Замеряет время отклика и пропускную способность POST /detect-image."""
    files = {"file": ("frame.jpg", img_bytes, "image/jpeg")}
    data = {"model_name": model_key, "conf_threshold": "0.25", "zone_polygon": DEMO_ZONE}

    # Прогрев GPU (2 запроса, не идут в статистику)
    for _ in range(2):
        r = client.post("/detect-image", files=files, data=data)
        assert r.status_code == 200, r.text

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    proc.cpu_percent(interval=None)

    latencies_ms = []
    t_total_start = time.perf_counter()
    for _ in range(IMAGE_RUNS):
        t0 = time.perf_counter()
        r = client.post("/detect-image", files=files, data=data)
        assert r.status_code == 200, r.text
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_total_start

    cpu_pct = round(proc.cpu_percent(interval=None) / (os.cpu_count() or 1), 1)
    mean_ms = round(float(np.mean(latencies_ms)), 1)
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 1)
    rps = round(IMAGE_RUNS / total_sec, 2)

    return {
        "Эндпоинт": "POST /detect-image",
        "Модель": model_key,
        "Объем": f"{IMAGE_RUNS} фото (Full HD)",
        "Средний отклик (мс)": mean_ms,
        "P95 отклик (мс)": p95_ms,
        "Скорость (RPS / FPS)": f"{rps} req/s",
        "CPU (%)": cpu_pct,
        "RAM (МБ)": get_ram_mb(proc),
        "GPU VRAM (МБ)": get_gpu_vram_mb(),
    }


def benchmark_video_endpoint(client, proc, model_key, video_bytes):
    """Замеряет полное время и эффективный FPS обработки видео POST /track-video."""
    files = {"file": ("demo.mp4", video_bytes, "video/mp4")}
    data = {"model_name": model_key, "conf_threshold": "0.25", "zone_polygon": DEMO_ZONE}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    proc.cpu_percent(interval=None)

    t0 = time.perf_counter()
    r = client.post("/track-video", files=files, data=data)
    elapsed_sec = time.perf_counter() - t0
    assert r.status_code == 200, r.text

    body = r.json()
    frames = body["total_frames"]
    cpu_pct = round(proc.cpu_percent(interval=None) / (os.cpu_count() or 1), 1)
    eff_fps = round(frames / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
    per_frame_ms = round((elapsed_sec * 1000.0) / frames, 1) if frames > 0 else 0.0

    return {
        "Эндпоинт": "POST /track-video",
        "Модель": model_key,
        "Объем": f"{frames} кадров (MP4)",
        "Средний отклик (мс)": round(elapsed_sec * 1000.0, 1),
        "P95 отклик (мс)": per_frame_ms,
        "Скорость (RPS / FPS)": f"{eff_fps} FPS",
        "CPU (%)": cpu_pct,
        "RAM (МБ)": get_ram_mb(proc),
        "GPU VRAM (МБ)": get_gpu_vram_mb(),
    }


def main():
    if not SAMPLE_IMAGE.exists():
        raise FileNotFoundError(f"Не найден тестовый кадр: {SAMPLE_IMAGE}")
    if not SAMPLE_VIDEO.exists():
        raise FileNotFoundError(f"Не найден тестовый ролик: {SAMPLE_VIDEO}")

    img_bytes = SAMPLE_IMAGE.read_bytes()
    vid_bytes = SAMPLE_VIDEO.read_bytes()
    proc = psutil.Process(os.getpid())

    rows = []
    print("Запуск замера производительности REST API...")
    with TestClient(app) as client:
        health = client.get("/health").json()
        print(f"Активное устройство: {health['device']}")

        for model_key in MODELS_TO_TEST:
            print(f"  Тест /detect-image для {model_key} ({IMAGE_RUNS} запросов)...")
            rows.append(benchmark_image_endpoint(client, proc, model_key, img_bytes))

            print(f"  Тест /track-video для {model_key} (50 кадров)...")
            rows.append(benchmark_video_endpoint(client, proc, model_key, vid_bytes))

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(REPORT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nТаблица замеров сохранена в: {REPORT_CSV}\n")
    for row in rows:
        print(
            f"{row['Эндпоинт']:18s} | {row['Модель']:12s} | "
            f"отклик: {row['Средний отклик (мс)']} мс | скорость: {row['Скорость (RPS / FPS)']} | "
            f"CPU: {row['CPU (%)']}% | RAM: {row['RAM (МБ)']} МБ | VRAM: {row['GPU VRAM (МБ)']} МБ"
        )


if __name__ == "__main__":
    main()
