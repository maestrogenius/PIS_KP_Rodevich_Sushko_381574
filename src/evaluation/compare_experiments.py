"""
Простой сбор сводной таблицы и графиков по всем экспериментам из папки reports/experiments/.
Читает results.csv из каждого прогона, сохраняет таблицу CSV (для Excel)
и строит три простых отдельных графика сравнения.
"""

import csv
from pathlib import Path
import matplotlib.pyplot as plt


EXPERIMENTS_DIR = Path("reports/experiments")

# (папка эксперимента, полное название для CSV, короткое имя для графика)
EXPERIMENTS = [
    ("exp1_underfitting", "Эксп. 1: Недообучение (320, SGD, 10 эп.)", "1: Underfit"),
    ("exp2_overfitting", "Эксп. 2: Переобучение (1280, без аугм., 100 эп.)", "2: Overfit"),
    ("exp3_baseline_100pct", "Эксп. 3 и 6: Базовый 100% (640, 50 эп.)", "3: Base 100%"),
    ("exp4_data_20pct", "Эксп. 4: Доля данных 20% (640, 50 эп.)", "4: Data 20%"),
    ("exp5_data_50pct", "Эксп. 5: Доля данных 50% (640, 50 эп.)", "5: Data 50%"),
]


def read_experiment_stats(exp_dir, title, short_name):
    """Читает results.csv одного эксперимента и достает лучшие и финальные метрики."""
    csv_path = exp_dir / "results.csv"
    if not csv_path.exists():
        print(f"Файл не найден: {csv_path}")
        return None

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean_row = {k.strip(): v.strip() for k, v in row.items()}
            rows.append(clean_row)

    if not rows:
        return None

    # Ищем эпоху с самым высоким mAP50(B)
    best_row = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
    last_row = rows[-1]

    return {
        "folder": exp_dir.name,
        "title": title,
        "short": short_name,
        "epochs": len(rows),
        "best_epoch": int(best_row["epoch"]),
        "best_map50": round(float(best_row["metrics/mAP50(B)"]) * 100.0, 2),
        "final_map50": round(float(last_row["metrics/mAP50(B)"]) * 100.0, 2),
        "final_recall": round(float(last_row["metrics/recall(B)"]) * 100.0, 2),
        "final_train_loss": round(float(last_row["train/box_loss"]), 3),
        "final_val_loss": round(float(last_row["val/box_loss"]), 3),
        "time_min": round(float(last_row["time"]) / 60.0, 1),
    }


def save_summary_csv(stats_list, out_dir):
    """Сохраняет сводку всех экспериментов в простую таблицу CSV для Excel."""
    csv_path = out_dir / "experiments_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "Эксперимент",
            "Эпохи",
            "Лучшая эпоха",
            "Лучший mAP50 (%)",
            "Финальный mAP50 (%)",
            "Финальный Recall (%)",
            "Train box_loss (финал)",
            "Val box_loss (финал)",
            "Время (мин)",
        ])
        for s in stats_list:
            row = [
                s["title"],
                s["epochs"],
                s["best_epoch"],
                s["best_map50"],
                s["final_map50"],
                s["final_recall"],
                s["final_train_loss"],
                s["final_val_loss"],
                s["time_min"],
            ]
            # Заменяем точку на запятую в числах, чтобы русский Excel не превращал их в даты
            writer.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in row])


def save_charts(stats_list, out_dir):
    """Строит три отдельных простых графика сравнения экспериментов."""
    labels = [s["short"] for s in stats_list]
    best_vals = [s["best_map50"] for s in stats_list]
    final_vals = [s["final_map50"] for s in stats_list]

    # График 1: пиковое качество (лучшая эпоха каждого эксперимента)
    plt.figure(figsize=(8, 4))
    plt.bar(labels, best_vals, color="seagreen")
    plt.title("Пиковое качество mAP50 (%) по экспериментам")
    plt.ylabel("mAP50 (%)")
    plt.savefig(out_dir / "chart_best_map50.png", dpi=150)
    plt.close()

    # График 2: итоговое качество на последней эпохе (видно падение при переобучении)
    plt.figure(figsize=(8, 4))
    plt.bar(labels, final_vals, color="indianred")
    plt.title("Итоговое качество mAP50 (%) на последней эпохе")
    plt.ylabel("mAP50 (%)")
    plt.savefig(out_dir / "chart_final_map50.png", dpi=150)
    plt.close()

    # График 3: влияние размера датасета (20%, 50%, 100%) на качество к 50-й эпохе
    by_folder = {s["folder"]: s for s in stats_list}
    frac_folders = ["exp4_data_20pct", "exp5_data_50pct", "exp3_baseline_100pct"]
    if all(f in by_folder for f in frac_folders):
        frac_labels = ["20%", "50%", "100%"]
        frac_vals = [by_folder[f]["final_map50"] for f in frac_folders]

        plt.figure(figsize=(6, 4))
        plt.plot(frac_labels, frac_vals, marker="o", linewidth=2, color="steelblue")
        plt.title("Влияние объема данных на mAP50 к 50-й эпохе")
        plt.xlabel("Доля обучающей выборки")
        plt.ylabel("Финальный mAP50 (%)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(out_dir / "chart_dataset_fraction.png", dpi=150)
        plt.close()


def main():
    stats_list = []
    print("Сбор результатов по всем экспериментам...")

    for folder, title, short_name in EXPERIMENTS:
        s = read_experiment_stats(EXPERIMENTS_DIR / folder, title, short_name)
        if s is not None:
            stats_list.append(s)
            print(
                f"  {s['short']}: лучший mAP50 = {s['best_map50']}% (эп. {s['best_epoch']}), "
                f"финал = {s['final_map50']}%, train_loss = {s['final_train_loss']}, "
                f"val_loss = {s['final_val_loss']}, время = {s['time_min']} мин"
            )

    if not stats_list:
        print("Нет данных для отчета.")
        return

    save_summary_csv(stats_list, EXPERIMENTS_DIR)
    save_charts(stats_list, EXPERIMENTS_DIR)
    print(f"\nГотово. Таблица experiments_summary.csv и 3 графика сохранены в: {EXPERIMENTS_DIR}")


if __name__ == "__main__":
    main()
