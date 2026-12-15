"""
Простой подбор порогов трекера ByteTrack на валидационной сцене MOT17-13.
Проверяет 4 понятных набора порогов для дообученной модели, сохраняет лучший конфиг
в configs/bytetrack_tuned.yaml и затем проверяет его на тестовых сценах MOT17-09 и MOT17-11.
"""

import csv
from pathlib import Path
import cv2
import motmetrics as mm
import yaml
from ultralytics import YOLO


RAW_DIR = Path("data/raw/MOT17")
VAL_SCENE = "MOT17-13-FRCNN"
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

WEIGHTS_PATH = Path("models/best_1280.pt")
IMGSZ = 1280

TMP_TRACKER_YAML = Path("configs/bytetrack_tmp.yaml")
BEST_TRACKER_YAML = Path("configs/bytetrack_tuned.yaml")
OUT_TEST_DIR = Path("reports/predictions/exp2_1280_tuned")
OUT_VAL_CSV = Path("reports/evaluation/bytetrack_tuning_val.csv")

# 4 понятных варианта порогов: (название, conf, track_high, track_low, new_track, match_thresh)
PRESETS = [
    ("Базовый (0.50 / 0.60)", 0.25, 0.50, 0.10, 0.60, 0.80),
    ("Мягкий (0.35 / 0.45)", 0.20, 0.35, 0.10, 0.45, 0.80),
    ("Низкий (0.25 / 0.35)", 0.15, 0.25, 0.05, 0.35, 0.80),
    ("Низкий + мягкий match", 0.15, 0.25, 0.05, 0.35, 0.85),
]


def save_tracker_yaml(yaml_path, track_high, track_low, new_track, match_thresh):
    """Сохраняет простой конфиг ByteTrack в YAML."""
    cfg = {
        "tracker_type": "bytetrack",
        "track_high_thresh": track_high,
        "track_low_thresh": track_low,
        "new_track_thresh": new_track,
        "track_buffer": 30,
        "match_thresh": match_thresh,
        "fuse_score": True,
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, sort_keys=False)


def track_scene(model, scene, tracker_yaml, conf_thresh, out_txt):
    """Прогоняет модель с выбранным конфигом ByteTrack по одной сцене и пишет MOT-файл."""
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
            tracker=str(tracker_yaml),
            conf=conf_thresh,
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
    """Сохраняет таблицу сравнения порогов на валидации в CSV для Excel."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "Набор порогов", "conf", "track_high", "new_track", "match_thresh",
            "MOTA (%)", "IDF1 (%)", "Precision (%)", "Recall (%)", "IDSW", "FP", "FN",
        ])
        for r in rows:
            vals = [
                r["name"], r["conf"], r["track_high"], r["new_track"], r["match_thresh"],
                r["mota"], r["idf1"], r["precision"], r["recall"], r["idsw"], r["fp"], r["fn"],
            ]
            writer.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in vals])


def main():
    if not WEIGHTS_PATH.exists():
        print(f"Ошибка: веса не найдены: {WEIGHTS_PATH}")
        return

    print(f"Подбор порогов ByteTrack на валидации ({VAL_SCENE}) для {WEIGHTS_PATH}...")
    model = YOLO(str(WEIGHTS_PATH))

    val_tmp_dir = Path("reports/predictions/_tmp_val_tune")
    val_clean = VAL_SCENE.replace("-FRCNN", "")
    results = []

    for name, conf, th, tl, nt, mt in PRESETS:
        print(f"\nПроверка: {name} (conf={conf}, high={th}, new={nt}, match={mt})...")
        save_tracker_yaml(TMP_TRACKER_YAML, th, tl, nt, mt)
        track_scene(model, VAL_SCENE, TMP_TRACKER_YAML, conf, val_tmp_dir / f"{val_clean}.txt")
        m = score_scenes([VAL_SCENE], val_tmp_dir)
        row = {
            "name": name, "conf": conf, "track_high": th, "track_low": tl,
            "new_track": nt, "match_thresh": mt, **m,
        }
        results.append(row)
        print(
            f"  VAL -> MOTA: {m['mota']}% | IDF1: {m['idf1']}% | "
            f"Prec: {m['precision']}% | Rec: {m['recall']}% | "
            f"IDSW: {m['idsw']} | FP: {m['fp']} | FN: {m['fn']}"
        )

    save_val_csv(results, OUT_VAL_CSV)

    # Выбираем лучший набор на валидации по сумме MOTA + IDF1 (баланс точности и удержания ID)
    best = max(results, key=lambda r: r["mota"] + r["idf1"])
    save_tracker_yaml(
        BEST_TRACKER_YAML,
        best["track_high"], best["track_low"], best["new_track"], best["match_thresh"],
    )
    if TMP_TRACKER_YAML.exists():
        TMP_TRACKER_YAML.unlink()

    print(f"\nЛучший набор на валидации: {best['name']}")
    print(f"Конфиг сохранен в: {BEST_TRACKER_YAML}")

    # Проверяем выбранные пороги один раз на тестовых сценах MOT17-09 и MOT17-11
    print("\nПроверка лучшего набора на тестовых сценах MOT17-09 и MOT17-11...")
    for scene in TEST_SCENES:
        clean_name = scene.replace("-FRCNN", "")
        track_scene(model, scene, BEST_TRACKER_YAML, best["conf"], OUT_TEST_DIR / f"{clean_name}.txt")

    test_m = score_scenes(TEST_SCENES, OUT_TEST_DIR)
    print(
        f"  TEST -> MOTA: {test_m['mota']}% | IDF1: {test_m['idf1']}% | "
        f"Prec: {test_m['precision']}% | Rec: {test_m['recall']}% | "
        f"IDSW: {test_m['idsw']} | FP: {test_m['fp']} | FN: {test_m['fn']}"
    )
    print(f"\nТаблица подбора на валидации: {OUT_VAL_CSV}")
    print(f"Предсказания на тесте сохранены в: {OUT_TEST_DIR}")


if __name__ == "__main__":
    main()
