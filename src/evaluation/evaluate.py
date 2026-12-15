"""
Простой расчет итоговых метрик трекинга и детекции (CLEAR-MOT и IDF1).
Использует официальную библиотеку motmetrics.
Сохраняет простую таблицу CSV (для Excel) и отдельные столбчатые графики в reports/evaluation/.
"""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import motmetrics as mm


RAW_DIR = Path("data/raw/MOT17")
PRED_DIR = Path("reports/predictions")
REPORTS_DIR = Path("reports/evaluation")
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

# (полное название для CSV, короткая подпись для графика, папка в reports/predictions/)
MODELS = [
    ("Baseline (HOG+IoU)", "Baseline\nHOG+IoU", "baseline"),
    ("Pretrained (YOLO11s COCO 640)", "Pretrained\n640", "yolo11s_pretrained"),
    ("Pretrained (YOLO11s COCO 1280)", "Pretrained\n1280", "yolo11s_pretrained_1280"),
    ("Fine-tuned v1 (640)", "Fine-tuned\nv1 (640)", "yolo11s_finetuned"),
    ("Exp3 best (Kaggle 640)", "Exp3\n(640)", "exp3_640"),
    ("Exp2 best (Kaggle 1280)", "Exp2\n(1280)", "exp2_1280"),
    ("Exp2 best (1280, tuned ByteTrack)", "Exp2\ntuned", "exp2_1280_tuned"),
    ("Exp7 (freeze, step=3, 1280)", "Exp7\n(freeze)", "exp7_best"),
]

METRICS = [
    "mota",
    "idf1",
    "precision",
    "recall",
    "num_switches",
    "num_false_positives",
    "num_misses",
]


def evaluate_model(model_title, short_label, folder_name):
    """Считает итоговые метрики одной модели по двум тестовым сценам."""
    accs = []
    scene_names = []

    for scene in TEST_SCENES:
        clean_name = scene.replace("-FRCNN", "")
        gt_file = RAW_DIR / scene / "gt" / "gt.txt"
        ts_file = PRED_DIR / folder_name / f"{clean_name}.txt"

        if not gt_file.exists() or not ts_file.exists():
            continue

        # Читаем эталон и оставляем только реальных пешеходов (класс 1, conf 1)
        gt = mm.io.loadtxt(str(gt_file), is_gt=True)
        gt = gt[(gt["ClassId"] == 1) & (gt["Confidence"] == 1)]

        # Читаем предсказания модели
        ts = mm.io.loadtxt(str(ts_file), is_gt=False)

        # Сопоставляем рамки с порогом перекрытия IoU >= 0.5
        acc = mm.utils.compare_to_groundtruth(gt, ts, "iou", distth=0.5)
        accs.append(acc)
        scene_names.append(clean_name)

    if not accs:
        return None

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs,
        names=scene_names,
        metrics=METRICS,
        generate_overall=True
    )
    overall = summary.loc["OVERALL"]

    return {
        "model": model_title,
        "short": short_label,
        "mota": round(float(overall["mota"]) * 100.0, 2),
        "idf1": round(float(overall["idf1"]) * 100.0, 2),
        "precision": round(float(overall["precision"]) * 100.0, 2),
        "recall": round(float(overall["recall"]) * 100.0, 2),
        "idsw": int(overall["num_switches"]),
        "fp": int(overall["num_false_positives"]),
        "fn": int(overall["num_misses"]),
    }


def save_metrics_table(rows, reports_dir):
    """Сохраняет итоговые метрики в простую таблицу CSV (с запятой для русского Excel)."""
    csv_path = reports_dir / "metrics_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "Модель",
            "MOTA (%)",
            "IDF1 (%)",
            "Precision (%)",
            "Recall (%)",
            "ID Switches",
            "False Positives (FP)",
            "Misses (FN)",
        ])
        for r in rows:
            vals = [
                r["model"],
                r["mota"],
                r["idf1"],
                r["precision"],
                r["recall"],
                r["idsw"],
                r["fp"],
                r["fn"],
            ]
            # Заменяем точку на запятую в дробных числах, чтобы русский Excel не превращал их в даты
            writer.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in vals])


def save_charts(rows, reports_dir):
    """Строит три простых отдельных графика для сравнения всех моделей."""
    names = [r["short"] for r in rows]
    mota_vals = [r["mota"] for r in rows]
    idf1_vals = [r["idf1"] for r in rows]
    fp_vals = [r["fp"] for r in rows]
    palette = [
        "indianred", "seagreen", "teal", "steelblue",
        "darkorange", "mediumpurple", "goldenrod", "slateblue",
    ]
    colors = palette[:len(rows)]

    # График 1: точность трекинга MOTA (%)
    plt.figure(figsize=(10, 4.5))
    plt.bar(names, mota_vals, color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Сравнение точности трекинга MOTA (%)")
    plt.ylabel("MOTA (%)")
    plt.tight_layout()
    plt.savefig(reports_dir / "chart_mota.png", dpi=150)
    plt.close()

    # График 2: стабильность удержания ID (IDF1 %)
    plt.figure(figsize=(10, 4.5))
    plt.bar(names, idf1_vals, color=colors)
    plt.title("Стабильность удержания ID (IDF1 %)")
    plt.ylabel("IDF1 (%)")
    plt.tight_layout()
    plt.savefig(reports_dir / "chart_idf1.png", dpi=150)
    plt.close()

    # График 3: число ложных срабатываний (FP)
    plt.figure(figsize=(10, 4.5))
    plt.bar(names, fp_vals, color=colors)
    plt.title("Ложные срабатывания (False Positives)")
    plt.ylabel("Количество лишних рамок")
    plt.tight_layout()
    plt.savefig(reports_dir / "chart_fp.png", dpi=150)
    plt.close()


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Запуск оценки метрик motmetrics...")

    rows = []
    for model_title, short_label, folder_name in MODELS:
        row = evaluate_model(model_title, short_label, folder_name)
        if row is None:
            print(f"\nПропуск {model_title}: нет папки {folder_name}")
            continue
        rows.append(row)
        print(f"\nРасчет для: {model_title}")
        print(
            f"  MOTA: {row['mota']}% | IDF1: {row['idf1']}% | "
            f"Precision: {row['precision']}% | Recall: {row['recall']}% | "
            f"IDSW: {row['idsw']} | FP: {row['fp']} | FN: {row['fn']}"
        )

    save_metrics_table(rows, REPORTS_DIR)
    save_charts(rows, REPORTS_DIR)
    print(f"\nГотово. Таблица CSV и 3 графика сохранены в папке: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
