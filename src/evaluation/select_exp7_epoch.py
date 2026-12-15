"""
Выбор лучшей эпохи Эксперимента 7 по трекингу (IDF1 и MOTA) на валидационной сцене MOT17-13.
Прогоняет все сохраненные чекпоинты epoch*.pt через ByteTrack, выбирает эпоху с лучшим IDF1,
копирует ее в models/best_exp7.pt и проверяет один раз на тестовых сценах MOT17-09 и MOT17-11.
"""

import csv
from pathlib import Path
import shutil
import cv2
import motmetrics as mm
from ultralytics import YOLO


RAW_DIR = Path("data/raw/MOT17")
VAL_SCENE = "MOT17-13-FRCNN"
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

WEIGHTS_DIR = Path("reports/experiments/exp7_freeze_1280/weights")
BEST_OUT_WEIGHTS = Path("models/best_exp7.pt")
OUT_TEST_DIR = Path("reports/predictions/exp7_best")
OUT_VAL_CSV = Path("reports/evaluation/exp7_val_epochs.csv")

# Поставь то же разрешение, с которым обучался Exp7 (1280 или 640)
IMGSZ = 1280
TRACKER_CONFIG = "configs/bytetrack.yaml"
CONF_THRESHOLD = 0.25


def track_scene(model, scene, out_txt):
    """Прогоняет модель + ByteTrack по одной сцене и сохраняет предсказания в формате MOT."""
    img_dir = RAW_DIR / scene / "img1"
    images = sorted(img_dir.glob("*.jpg"))
    model.predictor = None

    lines = []
    for img_path in images:
        frame_idx = int(img_path.stem)
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        results = model.track(
            source=img,
            tracker=TRACKER_CONFIG,
            conf=CONF_THRESHOLD,
            imgsz=IMGSZ,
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
                lines.append(f"{frame_idx},{tid},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.2f},-1,-1,-1")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def score_scenes(scenes, pred_dir):
    """Считает метрики motmetrics для списка сцен."""
    accs = []
    names = []
    metrics = ["mota", "idf1", "precision", "recall", "num_switches", "num_false_positives", "num_misses"]

    for scene in scenes:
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
        "mota": round(float(ov["mota"]) * 100.0, 2),
        "idf1": round(float(ov["idf1"]) * 100.0, 2),
        "precision": round(float(ov["precision"]) * 100.0, 2),
        "recall": round(float(ov["recall"]) * 100.0, 2),
        "idsw": int(ov["num_switches"]),
        "fp": int(ov["num_false_positives"]),
        "fn": int(ov["num_misses"]),
    }


def save_val_csv(rows, csv_path):
    """Сохраняет метрики по эпохам на валидации в CSV для Excel."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Чекпоинт", "MOTA (%)", "IDF1 (%)", "Precision (%)", "Recall (%)", "IDSW", "FP", "FN"])
        for r in rows:
            vals = [r["ckpt"], r["mota"], r["idf1"], r["precision"], r["recall"], r["idsw"], r["fp"], r["fn"]]
            writer.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in vals])


def main():
    if not WEIGHTS_DIR.exists():
        print(f"Ошибка: папка с весами не найдена: {WEIGHTS_DIR}")
        return

    checkpoints = sorted(
        WEIGHTS_DIR.glob("epoch*.pt"),
        key=lambda p: int(p.stem.replace("epoch", "")),
    )
    if not checkpoints:
        best_fallback = WEIGHTS_DIR / "best.pt"
        if best_fallback.exists():
            checkpoints = [best_fallback]
        else:
            print(f"Чекпоинты не найдены в {WEIGHTS_DIR}")
            return

    print(f"Оценка {len(checkpoints)} чекпоинтов Exp7 на валидации ({VAL_SCENE}) по трекингу...")
    val_tmp_dir = Path("reports/predictions/_tmp_exp7_val")
    val_clean = VAL_SCENE.replace("-FRCNN", "")
    rows = []

    for ckpt in checkpoints:
        print(f"\nПроверка {ckpt.name}...")
        model = YOLO(str(ckpt))
        track_scene(model, VAL_SCENE, val_tmp_dir / f"{val_clean}.txt")
        m = score_scenes([VAL_SCENE], val_tmp_dir)
        rows.append({"ckpt": ckpt.name, "path": ckpt, **m})
        print(
            f"  VAL -> MOTA: {m['mota']}% | IDF1: {m['idf1']}% | "
            f"Prec: {m['precision']}% | Rec: {m['recall']}% | "
            f"IDSW: {m['idsw']} | FP: {m['fp']} | FN: {m['fn']}"
        )

    save_val_csv(rows, OUT_VAL_CSV)

    # Выбираем лучшую эпоху по целевой трекинговой метрике IDF1 (как советовал преподаватель)
    best = max(rows, key=lambda r: r["idf1"])
    BEST_OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best["path"], BEST_OUT_WEIGHTS)
    print(f"\nЛучший чекпоинт по IDF1 на валидации: {best['ckpt']} (IDF1={best['idf1']}%, MOTA={best['mota']}%)")
    print(f"Веса скопированы в: {BEST_OUT_WEIGHTS}")

    # Финальный прогон лучшей эпохи на тестовых сценах MOT17-09 и MOT17-11
    print("\nПроверка лучшей эпохи Exp7 на тестовых сценах MOT17-09 и MOT17-11...")
    best_model = YOLO(str(BEST_OUT_WEIGHTS))
    for scene in TEST_SCENES:
        clean_name = scene.replace("-FRCNN", "")
        track_scene(best_model, scene, OUT_TEST_DIR / f"{clean_name}.txt")

    test_m = score_scenes(TEST_SCENES, OUT_TEST_DIR)
    print(
        f"  TEST -> MOTA: {test_m['mota']}% | IDF1: {test_m['idf1']}% | "
        f"Prec: {test_m['precision']}% | Rec: {test_m['recall']}% | "
        f"IDSW: {test_m['idsw']} | FP: {test_m['fp']} | FN: {test_m['fn']}"
    )
    print(f"\nТаблица по эпохам: {OUT_VAL_CSV}")
    print(f"Предсказания Exp7 на тесте: {OUT_TEST_DIR}")


if __name__ == "__main__":
    main()
