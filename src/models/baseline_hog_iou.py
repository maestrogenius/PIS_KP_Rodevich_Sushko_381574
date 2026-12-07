"""
Простой базовый алгоритм (baseline) без нейросетей.
Использует классический детектор людей HOG + SVM из библиотеки OpenCV
и простой IoU-трекер на базе венгерского алгоритма из SciPy.
Сохраняет предсказания в reports/predictions/baseline/ и 10 контрольных картинок (по 5 на сцену).
"""

from pathlib import Path
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


RAW_DIR = Path("data/raw/MOT17")
OUTPUT_DIR = Path("reports/predictions/baseline")
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

IOU_THRESHOLD = 0.3
MAX_LOST = 15


def calculate_iou(box1, box2):
    """Считает долю пересечения двух рамок (от 0.0 до 1.0)."""
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    inter_w = max(0.0, x_right - x_left)
    inter_h = max(0.0, y_bottom - y_top)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def match_tracks(tracks, detections, iou_threshold):
    """Сопоставляет существующие треки с новыми рамками через библиотечный венгерский алгоритм."""
    if not tracks or not detections:
        return [], list(range(len(detections)))

    track_ids = list(tracks.keys())
    cost_matrix = np.ones((len(track_ids), len(detections)), dtype=np.float32)

    for i, tid in enumerate(track_ids):
        old_box = tracks[tid]["bbox"]
        for j, new_box in enumerate(detections):
            cost_matrix[i, j] = 1.0 - calculate_iou(old_box, new_box)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matched_pairs = []
    matched_det_indices = set()

    for r, c in zip(row_ind, col_ind):
        iou = 1.0 - cost_matrix[r, c]
        if iou >= iou_threshold:
            matched_pairs.append((track_ids[r], c))
            matched_det_indices.add(c)

    unmatched_dets = []
    for j in range(len(detections)):
        if j not in matched_det_indices:
            unmatched_dets.append(j)

    return matched_pairs, unmatched_dets


def update_tracks(tracks, next_id, detections, iou_threshold, max_lost):
    """Обновляет координаты треков, удаляет давно пропавшие и выдает новые ID."""
    matched_pairs, unmatched_dets = match_tracks(tracks, detections, iou_threshold)
    matched_track_ids = set()
    frame_results = []

    # 1. Обновляем треки, которые нашлись на этом кадре
    for tid, det_idx in matched_pairs:
        box = detections[det_idx]
        tracks[tid]["bbox"] = box
        tracks[tid]["lost"] = 0
        matched_track_ids.add(tid)
        frame_results.append((tid, box))

    # 2. Увеличиваем счетчик пропусков у потерянных треков и удаляем старые
    alive_tracks = {}
    for tid, info in tracks.items():
        if tid in matched_track_ids:
            alive_tracks[tid] = info
        else:
            info["lost"] += 1
            if info["lost"] <= max_lost:
                alive_tracks[tid] = info

    # 3. Создаем новые ID для впервые появившихся рамок
    for det_idx in unmatched_dets:
        box = detections[det_idx]
        alive_tracks[next_id] = {"bbox": box, "lost": 0}
        frame_results.append((next_id, box))
        next_id += 1

    return alive_tracks, next_id, frame_results


def save_sample_image(img, frame_results, out_path):
    """Рисует найденные HOG-рамки с их ID на картинке для визуального осмотра."""
    vis = img.copy()
    for tid, box in frame_results:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, f"ID:{tid}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def process_scene(scene, hog, output_dir):
    """Прогоняет детектор HOG + трекер по одной тестовой сцене."""
    img_dir = RAW_DIR / scene / "img1"
    if not img_dir.exists():
        print(f"Папка не найдена: {img_dir}")
        return

    images = sorted(img_dir.glob("*.jpg"))
    total = len(images)
    # 5 равномерно выбранных кадров: начало, четверть, середина, три четверти, конец
    sample_indices = {0, total // 4, total // 2, (3 * total) // 4, total - 1}

    tracks = {}
    next_id = 1
    predictions = []
    clean_name = scene.replace("-FRCNN", "")
    start_time = time.time()

    print(f"\nОбработка сцены {clean_name} (всего {len(images)} кадров)...")

    for idx, img_path in enumerate(images):
        frame_idx = int(img_path.stem)
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Классический детектор людей OpenCV (HOG + SVM)
        boxes, _ = hog.detectMultiScale(
            img,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05
        )

        det_boxes = []
        for b in boxes:
            x, y, w, h = b
            det_boxes.append([float(x), float(y), float(x + w), float(y + h)])

        tracks, next_id, frame_results = update_tracks(
            tracks, next_id, det_boxes, IOU_THRESHOLD, MAX_LOST
        )

        for tid, tbox in frame_results:
            x = tbox[0]
            y = tbox[1]
            w = tbox[2] - tbox[0]
            h = tbox[3] - tbox[1]
            predictions.append(f"{frame_idx},{tid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},1,-1,-1,-1")

        # Сохраняем 5 равномерно выбранных кадров сцены для осмотра глазами
        if idx in sample_indices:
            sample_path = output_dir / "samples" / f"{clean_name}_frame_{frame_idx:06d}.jpg"
            save_sample_image(img, frame_results, sample_path)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(images):
            print(f"  кадр {idx + 1} / {len(images)}")

    elapsed = time.time() - start_time
    fps = round(len(images) / elapsed, 2) if elapsed > 0 else 0

    pred_file = output_dir / f"{clean_name}.txt"
    with open(pred_file, "w", encoding="utf-8") as f:
        f.write("\n".join(predictions) + "\n")

    print(f"Сцена {clean_name} завершена за {elapsed:.1f} сек ({fps} FPS).")
    print(f"  Найдено рамок: {len(predictions)}, выдано уникальных ID: {next_id - 1}")
    print(f"  Файл предсказаний: {pred_file}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor.getDefaultPeopleDetector())

    print("Запуск упрощенного baseline (HOG + SVM + IoU-трекер)...")
    for scene in TEST_SCENES:
        process_scene(scene, hog, OUTPUT_DIR)

    print(f"\nГотово. Текстовые предсказания и 10 контрольных картинок лежат в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
