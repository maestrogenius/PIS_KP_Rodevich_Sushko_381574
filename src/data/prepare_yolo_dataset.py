"""
Конвертация разметки MOT17 в формат YOLO.
Раскладывает картинки и текстовые метки по папкам train, val и test.
Поддерживает прореживание обучающих кадров через TRAIN_FRAME_STEP (например, каждый 3-й кадр).
"""

import os
from pathlib import Path
import cv2
import yaml


# Шаг прореживания кадров в train: 1 - все кадры, 3 - каждый 3-й кадр (убирает дубли при 30 fps)
TRAIN_FRAME_STEP = 3


def load_config(config_path="configs/project.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def mot_to_yolo_bbox(x, y, w, h, img_w, img_h):
    """
    Переводит координаты левого верхнего угла в пикселях
    в центр рамки и размеры от 0 до 1.
    """
    xc = (x + w / 2.0) / img_w
    yc = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h

    # Держим значения в пределах кадра
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))

    return xc, yc, nw, nh


def link_or_copy(src_path, dst_path):
    """
    Делает жесткую ссылку, чтобы не занимать лишнее место на диске.
    Если не получается, просто копирует.
    """
    if dst_path.exists():
        return
    try:
        os.link(src_path, dst_path)
    except Exception:
        import shutil
        shutil.copy2(src_path, dst_path)


def parse_ground_truth(gt_path):
    """
    Читает gt.txt и берет только реальных пешеходов (класс 1 и conf == 1).
    """
    boxes_by_frame = {}
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) < 8:
                continue

            frame_idx = int(parts[0])
            conf = int(float(parts[6]))
            class_id = int(float(parts[7]))

            # Нужны только люди
            if class_id != 1 or conf != 1:
                continue

            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])

            if w <= 0 or h <= 0:
                continue

            boxes_by_frame.setdefault(frame_idx, []).append((x, y, w, h))
    return boxes_by_frame


def process_split(split_name, scenes, raw_dir, output_dir):
    images_dst = output_dir / "images" / split_name
    labels_dst = output_dir / "labels" / split_name
    images_dst.mkdir(parents=True, exist_ok=True)
    labels_dst.mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_boxes = 0

    for scene in scenes:
        scene_dir = raw_dir / scene
        gt_file = scene_dir / "gt" / "gt.txt"
        img_dir = scene_dir / "img1"

        if not scene_dir.exists() or not gt_file.exists():
            print(f"Сцена {scene} не найдена в {raw_dir}")
            continue

        boxes_by_frame = parse_ground_truth(gt_file)
        image_files = sorted(img_dir.glob("*.jpg"))

        # Для обучающей выборки берем каждый N-й кадр, чтобы уменьшить переобучение на соседних кадрах
        if split_name == "train" and TRAIN_FRAME_STEP > 1:
            image_files = image_files[::TRAIN_FRAME_STEP]

        for img_path in image_files:
            frame_idx = int(img_path.stem)
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            img_h, img_w = img.shape[:2]
            file_prefix = scene.replace("-FRCNN", "")
            dst_img_name = f"{file_prefix}_{img_path.name}"
            dst_lbl_name = f"{file_prefix}_{img_path.stem}.txt"

            link_or_copy(img_path, images_dst / dst_img_name)

            lines = []
            for b in boxes_by_frame.get(frame_idx, []):
                xc, yc, nw, nh = mot_to_yolo_bbox(b[0], b[1], b[2], b[3], img_w, img_h)
                lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                total_boxes += 1

            with open(labels_dst / dst_lbl_name, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))

            total_images += 1

    print(f"{split_name}: {total_images} картинок, {total_boxes} боксов")
    return total_images, total_boxes


def create_dataset_yaml(output_yaml_path, yolo_dir):
    config = {
        "path": str(yolo_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "person"
        }
    }
    with open(output_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False)
    print(f"Конфиг сохранен в {output_yaml_path}")


def main():
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_mot17_dir"])

    # При прореживании сохраняем в отдельную папку, чтобы не смешивать со старым полным датасетом
    if TRAIN_FRAME_STEP > 1:
        yolo_dir = Path(f"data/processed/yolo_step{TRAIN_FRAME_STEP}")
        output_yaml = Path(f"data/processed/mot17_step{TRAIN_FRAME_STEP}.yaml")
    else:
        yolo_dir = Path(cfg["paths"]["yolo_dataset_dir"])
        output_yaml = Path(cfg["paths"]["yolo_yaml"])

    splits = cfg["dataset"]["splits"]

    print(f"Конвертация MOT17 в формат YOLO (шаг train: {TRAIN_FRAME_STEP})...")
    for split_name, scenes in splits.items():
        process_split(split_name, scenes, raw_dir, yolo_dir)

    create_dataset_yaml(output_yaml, yolo_dir)
    print("Готово. Датасет собран.")


if __name__ == "__main__":
    main()
