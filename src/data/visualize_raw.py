"""
Простая визуализация сырой разметки MOT17 (1-й и каждый 50-й кадр).
Рисует все классы из файла gt.txt разными цветами для ручного осмотра.
"""

from pathlib import Path
import cv2

# Имя сцены и шаг кадров (можно поменять руками прямо здесь)
SCENE_NAME = "MOT17-06-FRCNN"
FRAME_STEP = 50

RAW_SCENE_DIR = Path("data/raw/MOT17") / SCENE_NAME
OUTPUT_DIR = Path("reports/raw_audit") / SCENE_NAME

# Словарь классов MOT17: номер класса -> (короткая подпись, цвет BGR)
CLASS_INFO = {
    1: ("pedestrian", (0, 255, 0)),
    2: ("veh_person", (0, 0, 255)),
    3: ("car", (0, 0, 255)),
    4: ("bicycle", (255, 0, 0)),
    5: ("motorbike", (255, 0, 0)),
    6: ("non_motor", (255, 0, 0)),
    7: ("static", (0, 165, 255)),
    8: ("distract", (0, 255, 255)),
    9: ("occluder", (180, 105, 255)),
    10: ("occl_ground", (180, 105, 255)),
    11: ("occl_full", (180, 105, 255)),
    12: ("reflection", (255, 0, 255)),
}


def main():
    gt_path = RAW_SCENE_DIR / "gt" / "gt.txt"
    img_dir = RAW_SCENE_DIR / "img1"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Читаем gt.txt и собираем рамки только для нужных кадров
    boxes_by_frame = {}
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            parts = line.strip().split(",")
            frame_id = int(parts[0])

            # Берем только 1-й кадр и каждый 50-й кадр
            if frame_id != 1 and frame_id % FRAME_STEP != 0:
                continue

            x = int(float(parts[2]))
            y = int(float(parts[3]))
            w = int(float(parts[4]))
            h = int(float(parts[5]))
            cls_id = int(float(parts[7]))

            boxes_by_frame.setdefault(frame_id, []).append((x, y, w, h, cls_id))

    # Открываем выбранные кадры и рисуем рамки с подписями классов
    for frame_id, boxes in sorted(boxes_by_frame.items()):
        img_path = img_dir / f"{frame_id:06d}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        for x, y, w, h, cls_id in boxes:
            label, color = CLASS_INFO.get(cls_id, ("other", (200, 200, 200)))
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

            text = f"{cls_id}:{label}"
            text_x = max(5, x)
            text_y = max(15, y - 5)
            cv2.putText(img, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        out_path = OUTPUT_DIR / f"frame_{frame_id:06d}.jpg"
        cv2.imwrite(str(out_path), img)
        print(f"Сохранен кадр {frame_id}: рамок {len(boxes)}")

    print(f"Готово. Картинки лежат в папке: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
