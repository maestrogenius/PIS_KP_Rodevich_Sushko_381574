"""
Простой разведочный анализ (EDA) подготовленного датасета YOLO.
Проверяет битые файлы и дубликаты, строит отдельные графики,
сохраняет примеры разметки из разных выборок и сводную таблицу CSV.
"""

import csv
import hashlib
from pathlib import Path
import cv2
import matplotlib.pyplot as plt


SPLITS = ["train", "val", "test"]
DATASET_DIR = Path("data/processed/yolo")
REPORTS_DIR = Path("reports/eda")


def compute_file_hash(file_path):
    """Считает MD5-хеш файла, чтобы находить одинаковые картинки."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def collect_stats(dataset_dir):
    """Проверяет картинки и собирает статистику по рамкам для каждой выборки."""
    stats = {}
    seen_hashes = set()
    corrupted = 0
    duplicates = 0
    aspect_ratios = []

    for split in SPLITS:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_files = sorted(img_dir.glob("*.jpg"))

        total_boxes = 0
        max_boxes = 0

        for img_path in img_files:
            # Пробуем прочитать картинку через OpenCV
            img = cv2.imread(str(img_path))
            if img is None:
                corrupted += 1
                continue

            # Проверяем на дубликаты по хешу файла
            file_hash = compute_file_hash(img_path)
            if file_hash in seen_hashes:
                duplicates += 1
            else:
                seen_hashes.add(file_hash)

            # Читаем файл разметки для этого кадра
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            frame_boxes = 0
            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            w = float(parts[3])
                            h = float(parts[4])
                            if w > 0:
                                aspect_ratios.append(h / w)
                            frame_boxes += 1

            total_boxes += frame_boxes
            if frame_boxes > max_boxes:
                max_boxes = frame_boxes

        num_images = len(img_files)
        avg_boxes = round(total_boxes / num_images, 2) if num_images > 0 else 0

        stats[split] = {
            "images": num_images,
            "boxes": total_boxes,
            "avg_boxes": avg_boxes,
            "max_boxes": max_boxes,
        }

    return stats, aspect_ratios, corrupted, duplicates


def save_charts(stats, aspect_ratios, reports_dir):
    """Строит три простых отдельных графика через matplotlib."""
    img_counts = [stats[s]["images"] for s in SPLITS]
    box_counts = [stats[s]["boxes"] for s in SPLITS]

    # График 1: число кадров по выборкам
    plt.figure(figsize=(6, 4))
    plt.bar(SPLITS, img_counts, color="steelblue")
    plt.title("Число кадров по выборкам")
    plt.ylabel("Кадры")
    plt.savefig(reports_dir / "chart_frames.png", dpi=150)
    plt.close()

    # График 2: число людей (рамок) по выборкам
    plt.figure(figsize=(6, 4))
    plt.bar(SPLITS, box_counts, color="seagreen")
    plt.title("Число размеченных людей по выборкам")
    plt.ylabel("Люди (рамки)")
    plt.savefig(reports_dir / "chart_boxes.png", dpi=150)
    plt.close()

    # График 3: соотношение высоты к ширине человека
    plt.figure(figsize=(6, 4))
    plt.hist(aspect_ratios, bins=30, range=(1.0, 5.0), color="indianred", edgecolor="black")
    plt.title("Соотношение высоты к ширине человека")
    plt.xlabel("Высота / Ширина")
    plt.ylabel("Число рамок")
    plt.savefig(reports_dir / "chart_aspect_ratio.png", dpi=150)
    plt.close()


def save_sample_images(dataset_dir, reports_dir):
    """Сохраняет первый и последний кадр из каждой выборки с зелеными рамками."""
    samples_dir = reports_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        img_files = sorted((dataset_dir / "images" / split).glob("*.jpg"))
        if not img_files:
            continue

        # Берем 2 разных кадра: первый и последний из каждой выборки
        chosen = [img_files[0], img_files[-1]]
        for img_path in chosen:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h_img, w_img = img.shape[:2]
            lbl_path = dataset_dir / "labels" / split / f"{img_path.stem}.txt"

            if lbl_path.exists():
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            xc, yc, w, h = map(float, parts[1:])
                            x1 = int((xc - w / 2) * w_img)
                            y1 = int((yc - h / 2) * h_img)
                            x2 = int((xc + w / 2) * w_img)
                            y2 = int((yc + h / 2) * h_img)
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            out_path = samples_dir / f"{split}_{img_path.name}"
            cv2.imwrite(str(out_path), img)


def save_summary_table(stats, reports_dir):
    """Сохраняет основные цифры в обычную таблицу CSV (открывается в Excel)."""
    csv_path = reports_dir / "dataset_stats.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Выборка", "Кадры", "Люди (рамки)", "Среднее на кадр", "Максимум на кадр"])
        for split in SPLITS:
            s = stats[split]
            writer.writerow([split, s["images"], s["boxes"], s["avg_boxes"], s["max_boxes"]])


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Проверка картинок и подсчет статистики...")
    stats, aspect_ratios, corrupted, duplicates = collect_stats(DATASET_DIR)

    print(f"Битых картинок: {corrupted}")
    print(f"Дубликатов: {duplicates}")
    for split in SPLITS:
        s = stats[split]
        print(f"Выборка {split}: {s['images']} кадров, {s['boxes']} людей (в среднем {s['avg_boxes']}, макс {s['max_boxes']})")

    print("2. Построение простых графиков...")
    save_charts(stats, aspect_ratios, REPORTS_DIR)

    print("3. Сохранение примеров разметки для визуального осмотра...")
    save_sample_images(DATASET_DIR, REPORTS_DIR)

    print("4. Сохранение таблицы dataset_stats.csv...")
    save_summary_table(stats, REPORTS_DIR)

    print(f"Готово. Все результаты сохранены в папке: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
