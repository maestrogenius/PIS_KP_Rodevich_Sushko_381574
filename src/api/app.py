"""
Простой сервер REST API на базе FastAPI для сервиса детекции и трекинга людей.
Загружает основную модель один раз при старте, валидирует входные данные,
ведет журнал запросов в logs/api_requests.jsonl и предоставляет OpenAPI (/docs).

Запуск:
    .venv\\Scripts\\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
"""

import base64
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import List, Optional
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from pydantic import BaseModel
import torch

from src.inference.tracker import PeopleDetectorTracker


# --- Основные настройки и пути ---
LOGS_PATH = Path("logs/api_requests.jsonl")
TEMP_DIR = Path("temp/api_outputs")
TRACKER_CONFIG = "configs/bytetrack.yaml"
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# Три рабочие конфигурации моделей из HANDOFF.md
MODELS_REGISTRY = {
    "best_1280": {
        "title": "YOLO11s MOT17 Exp2 (1280, по умолчанию)",
        "weights": "models/best_1280.pt",
        "imgsz": 1280,
    },
    "best_exp3_640": {
        "title": "YOLO11s MOT17 Exp3 (640, сбалансированная)",
        "weights": "models/best_exp3_640.pt",
        "imgsz": 640,
    },
    "yolo11s_coco": {
        "title": "YOLO11s COCO (640, предобученная)",
        "weights": "yolo11s.pt",
        "imgsz": 640,
    },
}
DEFAULT_MODEL_KEY = "best_1280"

# Кэш уже загруженных в память моделей (чтобы не читать файл .pt при каждом запросе)
LOADED_TRACKERS = {}


# --- Pydantic-схемы для автоматической документации OpenAPI ---
class DetectionItem(BaseModel):
    bbox: List[float]
    conf: float
    in_zone: bool


class TrackItem(BaseModel):
    id: int
    bbox: List[float]
    conf: float
    in_zone: bool


class FrameLogItem(BaseModel):
    frame: int
    people_count: int
    alarm: bool
    tracks: List[TrackItem]


class HealthResponse(BaseModel):
    status: str
    default_model: str
    device: str
    loaded_models: List[str]


class ModelInfo(BaseModel):
    key: str
    title: str
    weights: str
    imgsz: int
    available: bool


class DetectImageResponse(BaseModel):
    model: str
    elapsed_ms: float
    total_people: int
    alarm: bool
    detections: List[DetectionItem]
    annotated_image_base64: str


class TrackVideoResponse(BaseModel):
    model: str
    elapsed_ms: float
    total_frames: int
    fps: float
    unique_people: int
    max_people_in_frame: int
    alarm_frames: int
    output_video_id: str
    frames: List[FrameLogItem]


# --- Простые вспомогательные функции ---
def get_device_name():
    """Возвращает строку с активным вычислительным устройством (GPU или CPU)."""
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return "cpu"


def get_tracker(model_key, conf_threshold):
    """Возвращает модель из кэша или загружает её один раз с диска."""
    if model_key not in MODELS_REGISTRY:
        valid = ", ".join(MODELS_REGISTRY.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Неизвестная модель '{model_key}'. Доступны: {valid}.",
        )

    if not (0.05 <= conf_threshold <= 0.95):
        raise HTTPException(
            status_code=400,
            detail="Порог уверенности conf_threshold должен быть в диапазоне от 0.05 до 0.95.",
        )

    if model_key not in LOADED_TRACKERS:
        cfg = MODELS_REGISTRY[model_key]
        weights_file = Path(cfg["weights"])
        if model_key != "yolo11s_coco" and not weights_file.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Файл весов не найден на сервере: {cfg['weights']}",
            )
        LOADED_TRACKERS[model_key] = PeopleDetectorTracker(
            weights_path=cfg["weights"],
            tracker_config=TRACKER_CONFIG,
            conf_threshold=conf_threshold,
            imgsz=cfg["imgsz"],
        )

    tracker = LOADED_TRACKERS[model_key]
    tracker.conf_threshold = conf_threshold
    return tracker


def _clean_polygon(points):
    """Проверяет один полигон и возвращает точки [[x, y], ...]."""
    if not isinstance(points, list) or len(points) < 3:
        raise HTTPException(
            status_code=400,
            detail="Полигон охранной зоны должен содержать список минимум из 3 точек [[x, y], ...].",
        )

    cleaned = []
    for pt in points:
        if not isinstance(pt, list) or len(pt) != 2:
            raise HTTPException(
                status_code=400,
                detail="Каждая точка полигона должна быть парой чисел [x, y].",
            )
        try:
            cleaned.append([int(round(float(pt[0]))), int(round(float(pt[1])))])
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="Координаты точек полигона должны быть числами.",
            )
    return cleaned


def parse_zone_polygon(zone_json):
    """
    Читает одну зону [[x, y], ...] или несколько зон [[[x, y], ...], ...].
    Одна зона возвращается списком точек, несколько - списком полигонов.
    """
    if zone_json is None or not zone_json.strip():
        return None

    try:
        points = json.loads(zone_json)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail="Некорректный JSON в поле zone_polygon. Пример: [[100,400],[600,400],[600,1000],[100,1000]]",
        )

    if points == []:
        return None

    if (
        isinstance(points, list)
        and points
        and isinstance(points[0], list)
        and points[0]
        and isinstance(points[0][0], list)
    ):
        return [_clean_polygon(polygon) for polygon in points]

    return _clean_polygon(points)


def write_request_log(endpoint, model_key, status_code, elapsed_ms, summary):
    """Записывает строку лога запроса в файл logs/api_requests.jsonl."""
    LOGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "model": model_key,
        "status_code": status_code,
        "elapsed_ms": round(elapsed_ms, 2),
        "summary": summary,
    }
    with open(LOGS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def encode_image_base64(image_bgr):
    """Кодирует размеченную картинку OpenCV (BGR) в строку base64 (JPEG)."""
    ok, buf = cv2.imencode(".jpg", image_bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Не удалось закодировать размеченное изображение.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def try_convert_to_h264(video_path):
    """Если установлен ffmpeg, перекодирует видео в H.264 для воспроизведения в браузере."""
    if shutil.which("ffmpeg") is None:
        return

    tmp_h264 = video_path.with_name(f"{video_path.stem}_h264.mp4")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_h264),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and tmp_h264.exists():
        tmp_h264.replace(video_path)
    elif tmp_h264.exists():
        tmp_h264.unlink()


# --- Инициализация FastAPI с однократной загрузкой основной модели ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    default_weights = Path(MODELS_REGISTRY[DEFAULT_MODEL_KEY]["weights"])
    if default_weights.exists():
        get_tracker(DEFAULT_MODEL_KEY, 0.25)
    yield


app = FastAPI(
    title="People Detection & Tracking API",
    description="REST API сервиса детекции, трекинга людей и контроля охранных зон ROI (YOLO11s + ByteTrack).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(HTTPException)
async def log_http_errors(request: Request, exc: HTTPException):
    """Записывает ошибки API (400, 404, 500) в общий журнал logs/api_requests.jsonl."""
    write_request_log(request.url.path, "-", exc.status_code, 0.0, {"error": exc.detail})
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


# --- Эндпоинты REST API ---
@app.get("/health", response_model=HealthResponse, tags=["Service"])
def health_check():
    """Проверка состояния сервиса, активного устройства и загруженных моделей."""
    return HealthResponse(
        status="ok",
        default_model=DEFAULT_MODEL_KEY,
        device=get_device_name(),
        loaded_models=list(LOADED_TRACKERS.keys()),
    )


@app.get("/models", response_model=List[ModelInfo], tags=["Service"])
def list_models():
    """Возвращает список доступных конфигураций моделей для выбора в интерфейсе."""
    items = []
    for key, cfg in MODELS_REGISTRY.items():
        available = (key == "yolo11s_coco") or Path(cfg["weights"]).exists()
        items.append(
            ModelInfo(
                key=key,
                title=cfg["title"],
                weights=cfg["weights"],
                imgsz=cfg["imgsz"],
                available=available,
            )
        )
    return items


@app.post("/detect-image", response_model=DetectImageResponse, tags=["Inference"])
async def detect_image(
    file: UploadFile = File(...),
    model_name: str = Form(DEFAULT_MODEL_KEY),
    conf_threshold: float = Form(0.25),
    zone_polygon: Optional[str] = Form(None),
):
    """Детекция людей и проверка охранной зоны ROI на одном изображении."""
    start_ts = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Передан пустой файл изображения.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Не удалось декодировать изображение (поддерживаются JPG, PNG).")

    polygon = parse_zone_polygon(zone_polygon)
    tracker = get_tracker(model_name, conf_threshold)

    res = tracker.predict_image(img_bgr, zone_polygon=polygon)
    annotated = tracker.draw_results(img_bgr, res["detections"], zone_polygon=polygon)
    img_b64 = encode_image_base64(annotated)

    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    write_request_log(
        endpoint="/detect-image",
        model_key=model_name,
        status_code=200,
        elapsed_ms=elapsed_ms,
        summary={
            "filename": file.filename,
            "total_people": res["total_people"],
            "alarm": res["alarm"],
        },
    )

    return DetectImageResponse(
        model=model_name,
        elapsed_ms=round(elapsed_ms, 2),
        total_people=res["total_people"],
        alarm=res["alarm"],
        detections=res["detections"],
        annotated_image_base64=img_b64,
    )


@app.post("/track-video", response_model=TrackVideoResponse, tags=["Inference"])
async def track_video(
    file: UploadFile = File(...),
    model_name: str = Form(DEFAULT_MODEL_KEY),
    conf_threshold: float = Form(0.25),
    zone_polygon: Optional[str] = Form(None),
):
    """Многообъектный трекинг людей (ByteTrack) и контроль охранной зоны ROI на видео."""
    start_ts = time.perf_counter()
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Передан пустой видеофайл.")

    suffix = Path(file.filename or "input.mp4").suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Неподдерживаемый формат видео '{suffix}'. Доступны: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}.",
        )

    polygon = parse_zone_polygon(zone_polygon)
    tracker = get_tracker(model_name, conf_threshold)
    print(f"[API] Старт обработки видео: {file.filename} (модель: {model_name})", flush=True)

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    input_path = TEMP_DIR / f"{job_id}_in{suffix}"
    output_path = TEMP_DIR / f"{job_id}.mp4"
    input_path.write_bytes(raw_bytes)

    try:
        res = tracker.track_video(
            video_path=input_path,
            output_video_path=output_path,
            zone_polygon=polygon,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    finally:
        if input_path.exists():
            input_path.unlink()

    if output_path.exists():
        try_convert_to_h264(output_path)

    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
    print(f"[API] Видео готово: {file.filename} ({res['total_frames']} кадров за {elapsed_ms / 1000:.2f} с)", flush=True)
    write_request_log(
        endpoint="/track-video",
        model_key=model_name,
        status_code=200,
        elapsed_ms=elapsed_ms,
        summary={
            "filename": file.filename,
            "total_frames": res["total_frames"],
            "unique_people": res["unique_people"],
            "alarm_frames": res["alarm_frames"],
        },
    )

    return TrackVideoResponse(
        model=model_name,
        elapsed_ms=round(elapsed_ms, 2),
        total_frames=res["total_frames"],
        fps=res["fps"],
        unique_people=res["unique_people"],
        max_people_in_frame=res["max_people_in_frame"],
        alarm_frames=res["alarm_frames"],
        output_video_id=job_id,
        frames=res["frames"],
    )


@app.get("/videos/{video_id}", tags=["Inference"])
def download_video(video_id: str):
    """Отдаёт размеченное видео по его идентификатору для просмотра в веб-интерфейсе."""
    if not re.fullmatch(r"[a-f0-9]{12}", video_id):
        raise HTTPException(status_code=400, detail="Некорректный идентификатор видео.")

    video_path = TEMP_DIR / f"{video_id}.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Видеофайл не найден.")

    return FileResponse(path=video_path, media_type="video/mp4", filename=f"tracked_{video_id}.mp4")
