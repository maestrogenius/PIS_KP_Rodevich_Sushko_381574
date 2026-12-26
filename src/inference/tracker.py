"""
Программный модуль детекции, трекинга людей и контроля охранных зон (ROI).
Использует нейросеть YOLO11s и трекер ByteTrack из библиотеки Ultralytics,
а также геометрические проверки и отрисовку из библиотеки OpenCV.
"""

from pathlib import Path
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_DEMO_ZONE = [[100, 400], [600, 400], [600, 1000], [100, 1000]]


def load_env_file(path):
    """Подхватывает KEY=VALUE из .env и не затирает уже заданные переменные окружения."""
    path = Path(path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def parse_demo_zone(raw):
    """Читает прямоугольник охранной зоны из DEMO_ZONE: [[x, y], ...]."""
    if raw is None or not str(raw).strip():
        return [point[:] for point in DEFAULT_DEMO_ZONE]
    try:
        points = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"DEMO_ZONE должен быть JSON-списком точек, получено: {raw}") from exc
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("DEMO_ZONE должен содержать минимум три точки [[x, y], ...]")
    zone = []
    for point in points:
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or isinstance(point[0], bool)
            or isinstance(point[1], bool)
        ):
            raise ValueError("Каждая точка DEMO_ZONE задаётся парой чисел [x, y]")
        try:
            zone.append([int(point[0]), int(point[1])])
        except (TypeError, ValueError) as exc:
            raise ValueError("Каждая точка DEMO_ZONE задаётся парой чисел [x, y]") from exc
    return zone


def iter_zones(zone_polygon):
    """Приводит одну зону или список зон к списку полигонов."""
    if not zone_polygon:
        return []
    first = zone_polygon[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        return list(zone_polygon)
    return [zone_polygon]


def is_point_in_zone(x1, y1, x2, y2, zone_polygon):
    """
    Проверяет, зашел ли человек внутрь хотя бы одной охранной зоны.
    Берет центр нижней границы рамки (область ступней) и проверяет
    через библиотечную функцию cv2.pointPolygonTest().
    """
    zones = iter_zones(zone_polygon)
    if not zones:
        return False

    foot_x = (x1 + x2) / 2.0
    foot_y = float(y2)
    for zone in zones:
        poly = np.array(zone, dtype=np.int32)
        result = cv2.pointPolygonTest(poly, (foot_x, foot_y), False)
        if result >= 0:
            return True
    return False


class PeopleDetectorTracker:
    """Основной класс сервиса: поиск людей на фото и сопровождение на видео."""

    def __init__(
        self,
        weights_path=os.environ.get("WEIGHTS_PATH") or "models/best_1280.pt",
        tracker_config=os.environ.get("TRACKER_CONFIG") or "configs/bytetrack.yaml",
        conf_threshold=float(os.environ.get("CONF_THRESHOLD") or 0.25),
        imgsz=int(os.environ.get("IMGSZ") or 1280),
    ):
        # По умолчанию используем веса высокого разрешения models/best_1280.pt (MOTA=50.46%, Precision=93.69%, FP=542 на MOT17).
        # Другие готовые варианты: "yolo11s.pt" (640, универсальная COCO) и "models/best_exp3_640.pt" (640, IDF1=54.53%).
        self.model = YOLO(str(weights_path))
        self.tracker_config = str(tracker_config)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

    def predict_image(self, image_bgr, zone_polygon=None):
        """Находит всех людей на одном изображении (формат BGR из OpenCV)."""
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            classes=[0],
            verbose=False,
        )

        detections = []
        alarm = False
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            coords = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()

            for box, conf in zip(coords, confs):
                x1, y1, x2, y2 = [round(float(v), 1) for v in box]
                in_zone = is_point_in_zone(x1, y1, x2, y2, zone_polygon)
                if in_zone:
                    alarm = True

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": round(float(conf), 2),
                    "in_zone": in_zone,
                })

        return {
            "total_people": len(detections),
            "alarm": alarm,
            "detections": detections,
        }

    def draw_results(self, image_bgr, items, zone_polygon=None):
        """Рисует на кадре охранную зону, рамки людей и статус тревоги."""
        vis = image_bgr.copy()

        for zone in iter_zones(zone_polygon):
            poly = np.array(zone, dtype=np.int32)
            cv2.polylines(vis, [poly], isClosed=True, color=(0, 255, 255), thickness=2)

        alarm_now = False
        for item in items:
            x1, y1, x2, y2 = [int(v) for v in item["bbox"]]
            in_zone = item.get("in_zone", False)
            color = (0, 0, 255) if in_zone else (0, 255, 0)
            if in_zone:
                alarm_now = True

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = f"ID:{item['id']} " if item.get("id", -1) != -1 else ""
            label += f"({item['conf']:.2f})"
            if in_zone:
                label += " ALARM"
            cv2.putText(vis, label, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        status_text = f"People: {len(items)} | ALARM: {'YES' if alarm_now else 'NO'}"
        status_color = (0, 0, 255) if alarm_now else (0, 255, 0)
        cv2.putText(vis, status_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
        return vis

    def track_video(self, video_path, output_video_path=None, zone_polygon=None):
        """Обрабатывает видеофайл с трекингом ByteTrack и сохраняет итоги по кадрам."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видеофайл: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_video_path is not None:
            out_path = Path(output_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        # Обязательно сбрасываем память трекера перед новым видео
        self.model.predictor = None

        frame_idx = 0
        max_people = 0
        alarm_frames = 0
        unique_ids = set()
        frame_logs = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            results = self.model.track(
                source=frame,
                tracker=self.tracker_config,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                classes=[0],
                persist=True,
                verbose=False,
            )

            tracks = []
            alarm_in_frame = False
            boxes = results[0].boxes

            if boxes is not None and len(boxes) > 0:
                coords = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy() if boxes.id is not None else [-1] * len(boxes)

                for box, conf, track_id in zip(coords, confs, ids):
                    tid = int(track_id) if track_id is not None and int(track_id) != -1 else -1
                    x1, y1, x2, y2 = [round(float(v), 1) for v in box]
                    in_zone = is_point_in_zone(x1, y1, x2, y2, zone_polygon)
                    if in_zone:
                        alarm_in_frame = True

                    # В число уникальных людей засчитываем только подтвержденные ID трекера
                    if tid != -1:
                        unique_ids.add(tid)

                    tracks.append({
                        "id": tid,
                        "bbox": [x1, y1, x2, y2],
                        "conf": round(float(conf), 2),
                        "in_zone": in_zone,
                    })

            if len(tracks) > max_people:
                max_people = len(tracks)
            if alarm_in_frame:
                alarm_frames += 1

            frame_logs.append({
                "frame": frame_idx,
                "people_count": len(tracks),
                "alarm": alarm_in_frame,
                "tracks": tracks,
            })

            if writer is not None:
                vis = self.draw_results(frame, tracks, zone_polygon=zone_polygon)
                writer.write(vis)

        cap.release()
        if writer is not None:
            writer.release()

        return {
            "total_frames": frame_idx,
            "fps": round(float(fps), 2),
            "unique_people": len(unique_ids),
            "max_people_in_frame": max_people,
            "alarm_frames": alarm_frames,
            "output_video": str(output_video_path) if output_video_path else None,
            "frames": frame_logs,
        }


def create_demo_video(frames_dir, output_mp4, num_frames=50, fps=25.0):
    """Собирает короткий тестовый mp4-ролик из первых кадров сцены MOT17."""
    images = sorted(Path(frames_dir).glob("*.jpg"))[:num_frames]
    if not images:
        return False

    first = cv2.imread(str(images[0]))
    if first is None:
        return False

    h, w = first.shape[:2]
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is not None:
            writer.write(frame)

    writer.release()
    return True


if __name__ == "__main__":
    # Укажи путь к своему видеофайлу (например, r"C:\Users\alexa\Downloads\video.mp4"),
    # чтобы прогнать его напрямую. Если оставить None, выполнится стандартная проверка на MOT17-09.
    load_env_file(Path(__file__).resolve().parents[2] / ".env")
    CUSTOM_VIDEO_PATH = os.environ.get("CUSTOM_VIDEO_PATH")

    detector = PeopleDetectorTracker()
    try:
        demo_zone = parse_demo_zone(os.environ.get("DEMO_ZONE"))
    except ValueError as exc:
        print(exc)
        raise SystemExit(1) from exc

    if CUSTOM_VIDEO_PATH:
        custom_in = Path(CUSTOM_VIDEO_PATH)
        custom_out = Path("reports") / f"{custom_in.stem}_tracked.mp4"
        video_res = detector.track_video(
            video_path=custom_in,
            output_video_path=custom_out,
        )
        print(f"Обработка видео: {custom_in}")
        print(f"  Обработано кадров: {video_res['total_frames']} ({video_res['fps']} FPS)")
        print(f"  Уникальных людей: {video_res['unique_people']}, макс. в кадре: {video_res['max_people_in_frame']}")
        print(f"  Готовое видео сохранено в: {video_res['output_video']}")
    else:
        # 1. Быстрая проверка на одном кадре из тестовой сцены MOT17-09
        sample_img_path = Path("data/raw/MOT17/MOT17-09-FRCNN/img1/000001.jpg")
        if sample_img_path.exists():
            img = cv2.imread(str(sample_img_path))
            res = detector.predict_image(img, zone_polygon=demo_zone)
            print("1. Проверка на одном кадре:")
            print(f"  Найдено людей: {res['total_people']}, тревога в зоне: {res['alarm']}")

            vis_img = detector.draw_results(img, res["detections"], zone_polygon=demo_zone)
            out_demo = Path("reports/inference_demo.jpg")
            out_demo.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_demo), vis_img)
            print(f"  Картинка сохранена в: {out_demo}")
        else:
            print("Тестовый кадр MOT17 не найден, проверка фото пропущена.")

        # 2. Быстрая проверка track_video() на реальном mp4-ролике (50 кадров MOT17-09)
        frames_dir = Path("data/raw/MOT17/MOT17-09-FRCNN/img1")
        input_mp4 = Path("reports/demo_video_input.mp4")
        output_mp4 = Path("reports/demo_video_output.mp4")

        if frames_dir.exists() and create_demo_video(frames_dir, input_mp4, num_frames=50):
            video_res = detector.track_video(
                video_path=input_mp4,
                output_video_path=output_mp4,
                zone_polygon=demo_zone,
            )
            print("2. Проверка track_video() на реальном mp4:")
            print(f"  Обработано кадров: {video_res['total_frames']} ({video_res['fps']} FPS)")
            print(f"  Уникальных людей: {video_res['unique_people']}, макс. в кадре: {video_res['max_people_in_frame']}")
            print(f"  Кадров с тревогой: {video_res['alarm_frames']}")
            print(f"  Готовое видео сохранено в: {video_res['output_video']}")
        else:
            print("Кадры MOT17-09 не найдены, проверка видео пропущена.")
