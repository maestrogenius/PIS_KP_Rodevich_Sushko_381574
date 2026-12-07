"""
Простой прогон дообученной модели YOLO11s (веса models/best.pt) с трекером ByteTrack.
Использует официальный метод model.track() из библиотеки Ultralytics.
Сохраняет предсказания в reports/predictions/yolo11s_finetuned/ и 10 контрольных картинок (по 5 на сцену).
"""

from pathlib import Path
import time
import cv2
from ultralytics import YOLO


RAW_DIR = Path("data/raw/MOT17")
OUTPUT_DIR = Path("reports/predictions/yolo11s_finetuned")
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

WEIGHTS_PATH = Path("models/best.pt")
TRACKER_CONFIG = "configs/bytetrack.yaml"
CONF_THRESHOLD = 0.25


def save_sample_image(img, frame_results, out_path):
    """Рисует голубые рамки дообученной YOLO11s с номером ID и уверенностью."""
    vis = img.copy()
    color = (255, 200, 0)  # Голубой цвет (BGR), чтобы отличать от зеленой предобученной модели
    for tid, conf, x1, y1, x2, y2 in frame_results:
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(vis, p1, p2, color, 2)
        text = f"ID:{tid} ({conf:.2f})"
        cv2.putText(vis, text, (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def process_scene(scene, model, output_dir):
    """Прогоняет дообученную модель и ByteTrack по кадрам одной тестовой сцены."""
    img_dir = RAW_DIR / scene / "img1"
    if not img_dir.exists():
        print(f"Папка не найдена: {img_dir}")
        return

    images = sorted(img_dir.glob("*.jpg"))
    total = len(images)
    # Те же 5 кадров, что и в baseline и test_pretrained, для прямого сравнения
    sample_indices = {0, total // 4, total // 2, (3 * total) // 4, total - 1}

    # Сбрасываем память трекера перед каждой новой сценой
    model.predictor = None

    predictions = []
    unique_ids = set()
    clean_name = scene.replace("-FRCNN", "")
    start_time = time.time()

    print(f"\nОбработка сцены {clean_name} (всего {total} кадров)...")

    for idx, img_path in enumerate(images):
        frame_idx = int(img_path.stem)
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Официальный вызов детекции и трекинга ByteTrack (класс 0: только люди)
        results = model.track(
            source=img,
            tracker=TRACKER_CONFIG,
            conf=CONF_THRESHOLD,
            classes=[0],
            persist=True,
            verbose=False
        )

        frame_results = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            coords = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy() if boxes.id is not None else [-1] * len(boxes)

            for box, conf, track_id in zip(coords, confs, ids):
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                tid = int(track_id) if track_id is not None and track_id != -1 else 1
                unique_ids.add(tid)
                predictions.append(f"{frame_idx},{tid},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.2f},-1,-1,-1")
                frame_results.append((tid, float(conf), x1, y1, x2, y2))

        if idx in sample_indices:
            sample_path = output_dir / "samples" / f"{clean_name}_frame_{frame_idx:06d}.jpg"
            save_sample_image(img, frame_results, sample_path)

        if (idx + 1) % 200 == 0 or (idx + 1) == total:
            print(f"  кадр {idx + 1} / {total}")

    elapsed = time.time() - start_time
    fps = round(total / elapsed, 2) if elapsed > 0 else 0

    pred_file = output_dir / f"{clean_name}.txt"
    with open(pred_file, "w", encoding="utf-8") as f:
        f.write("\n".join(predictions) + "\n")

    print(f"Сцена {clean_name} завершена за {elapsed:.1f} сек ({fps} FPS).")
    print(f"  Найдено рамок: {len(predictions)}, уникальных ID: {len(unique_ids)}")
    print(f"  Файл предсказаний: {pred_file}")


def main():
    if not WEIGHTS_PATH.exists():
        print(f"Ошибка: файл весов не найден по пути {WEIGHTS_PATH}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Загрузка дообученной модели из {WEIGHTS_PATH}...")
    model = YOLO(str(WEIGHTS_PATH))

    for scene in TEST_SCENES:
        process_scene(scene, model, OUTPUT_DIR)

    print(f"\nГотово. Предсказания и 10 контрольных картинок лежат в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
