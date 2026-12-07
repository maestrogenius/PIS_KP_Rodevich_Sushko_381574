"""
Проверка лучших весов из экспериментов Kaggle (exp2 и exp3) на тестовых сценах MOT17-09 и MOT17-11.
Прогоняет трекер ByteTrack и сразу считает метрики motmetrics (MOTA, IDF1, Precision, Recall).
"""

import csv
from pathlib import Path
import time
import cv2
import motmetrics as mm
from ultralytics import YOLO


RAW_DIR = Path("data/raw/MOT17")
PRED_BASE = Path("reports/predictions")
OUT_CSV = Path("reports/evaluation/new_weights_test.csv")
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

TRACKER_CONFIG = "configs/bytetrack.yaml"
CONF_THRESHOLD = 0.25

CANDIDATES = [
    ("Exp3 best (640)", Path("reports/experiments/exp3_baseline_100pct/weights/best.pt"), 640, "exp3_640"),
    ("Exp2 best (1280)", Path("reports/experiments/exp2_overfitting/weights/best.pt"), 1280, "exp2_1280"),
]


def run_tracking(weights_path, imgsz, out_folder):
    """Прогоняет выбранные веса и трекер ByteTrack по обеим тестовым сценам."""
    out_dir = PRED_BASE / out_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))

    total_frames = 0
    start_all = time.time()

    for scene in TEST_SCENES:
        img_dir = RAW_DIR / scene / "img1"
        images = sorted(img_dir.glob("*.jpg"))
        total_frames += len(images)
        model.predictor = None
        predictions = []

        for img_path in images:
            frame_idx = int(img_path.stem)
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            results = model.track(
                source=img,
                tracker=TRACKER_CONFIG,
                conf=CONF_THRESHOLD,
                imgsz=imgsz,
                classes=[0],
                persist=True,
                verbose=False,
            )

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
                    predictions.append(f"{frame_idx},{tid},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.2f},-1,-1,-1")

        clean_name = scene.replace("-FRCNN", "")
        with open(out_dir / f"{clean_name}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(predictions) + "\n")

    elapsed = time.time() - start_all
    fps = round(total_frames / elapsed, 1) if elapsed > 0 else 0.0
    return out_dir, fps


def score_candidate(title, pred_dir, fps):
    """Считает метрики CLEAR-MOT для предсказаний кандидата через motmetrics."""
    accs = []
    names = []
    metrics = ["mota", "idf1", "precision", "recall", "num_switches", "num_false_positives", "num_misses"]

    for scene in TEST_SCENES:
        clean_name = scene.replace("-FRCNN", "")
        gt = mm.io.loadtxt(str(RAW_DIR / scene / "gt" / "gt.txt"), is_gt=True)
        gt = gt[(gt["ClassId"] == 1) & (gt["Confidence"] == 1)]
        ts = mm.io.loadtxt(str(pred_dir / f"{clean_name}.txt"), is_gt=False)

        accs.append(mm.utils.compare_to_groundtruth(gt, ts, "iou", distth=0.5))
        names.append(clean_name)

    mh = mm.metrics.create()
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    ov = summary.loc["OVERALL"]

    return {
        "title": title,
        "mota": round(float(ov["mota"]) * 100.0, 2),
        "idf1": round(float(ov["idf1"]) * 100.0, 2),
        "precision": round(float(ov["precision"]) * 100.0, 2),
        "recall": round(float(ov["recall"]) * 100.0, 2),
        "idsw": int(ov["num_switches"]),
        "fp": int(ov["num_false_positives"]),
        "fn": int(ov["num_misses"]),
        "fps": fps,
    }


def save_results_csv(rows, out_path):
    """Сохраняет результаты в CSV с запятой для русского Excel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Модель", "MOTA (%)", "IDF1 (%)", "Precision (%)", "Recall (%)", "IDSW", "FP", "FN", "FPS"])
        for r in rows:
            vals = [r["title"], r["mota"], r["idf1"], r["precision"], r["recall"], r["idsw"], r["fp"], r["fn"], r["fps"]]
            writer.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in vals])


def main():
    rows = []
    print("Проверка новых весов из Kaggle на тестовых сценах MOT17-09 и MOT17-11...")

    for title, weights_path, imgsz, out_folder in CANDIDATES:
        if not weights_path.exists():
            print(f"Файл не найден: {weights_path}")
            continue

        print(f"\nЗапуск {title} (разрешение {imgsz})...")
        pred_dir, fps = run_tracking(weights_path, imgsz, out_folder)
        r = score_candidate(title, pred_dir, fps)
        rows.append(r)
        print(
            f"  MOTA: {r['mota']}% | IDF1: {r['idf1']}% | "
            f"Precision: {r['precision']}% | Recall: {r['recall']}% | "
            f"IDSW: {r['idsw']} | FP: {r['fp']} | FN: {r['fn']} | FPS: {r['fps']}"
        )

    save_results_csv(rows, OUT_CSV)
    print(f"\nГотово. Результаты сохранены в: {OUT_CSV}")


if __name__ == "__main__":
    main()
