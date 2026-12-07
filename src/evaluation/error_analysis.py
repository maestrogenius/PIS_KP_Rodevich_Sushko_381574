"""
Простой визуальный анализ характерных ошибок трекинга и детекции.
Находит уникальные кадры с ошибками (ID Switch, False Positive, Miss) через motmetrics,
рисует эталон (зеленый) и предсказания модели (красный) через OpenCV
и сохраняет 12 картинок плюс таблицу error_cases.csv в папку reports/errors/.
"""

import csv
from pathlib import Path
import cv2
import motmetrics as mm
import pandas as pd


RAW_DIR = Path("data/raw/MOT17")
PRED_DIR = Path("reports/predictions/exp2_1280")
ERRORS_DIR = Path("reports/errors")
TEST_SCENES = ["MOT17-09-FRCNN", "MOT17-11-FRCNN"]

# (код события motmetrics, тип ошибки, подпись латиницей для фото, пояснение на русском для CSV)
ERROR_TYPES = [
    ("SWITCH", "ID Switch (IDSW)", "ID Switch (occlusion)", "Перекрытие пешеходов в толпе"),
    ("FP", "False Positive (FP)", "False Positive (reflection/bg)", "Ложное срабатывание (витрина или фон)"),
    ("MISS", "False Negative (FN)", "Miss (far or occluded)", "Пропуск человека (дальний план или перекрытие)"),
]


def pick_scene_cases(events, clean_name, start_idx):
    """Выбирает по 2 разных кадра для каждого типа ошибки в одной сцене (с шагом не менее 25 кадров)."""
    cases = []
    used_frames = set()
    case_idx = start_idx

    for event_code, type_label, img_label, cause_ru in ERROR_TYPES:
        subset = events[events["Type"] == event_code]
        picked = 0

        for (frame_id, _), row in subset.iterrows():
            frame_num = int(frame_id)
            # Не берем одинаковые или соседние кадры, чтобы примеры были разными
            if any(abs(frame_num - used) < 25 for used in used_frames):
                continue

            used_frames.add(frame_num)
            cases.append({
                "idx": case_idx,
                "scene": clean_name,
                "frame": frame_num,
                "type": type_label,
                "img_label": img_label,
                "cause_ru": cause_ru,
                "gt_id": int(row["OId"]) if pd.notnull(row["OId"]) else "-",
                "pred_id": int(row["HId"]) if pd.notnull(row["HId"]) else "-",
            })
            case_idx += 1
            picked += 1
            if picked == 2:
                break

    return cases


def draw_boxes(img, df, frame_num, color, prefix):
    """Рисует на кадре все рамки (эталон или предсказание) для выбранного номера кадра."""
    if frame_num not in df.index.get_level_values("FrameId"):
        return

    frame_rows = df.loc[frame_num]
    for obj_id, row in frame_rows.iterrows():
        x = int(row["X"])
        y = int(row["Y"])
        w = int(row["Width"])
        h = int(row["Height"])
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

        text_y = max(15, y - 5) if prefix == "GT" else min(img.shape[0] - 5, y + h + 15)
        cv2.putText(img, f"{prefix}:{obj_id}", (max(5, x), text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def save_error_image(case, img_dir, gt_df, ts_df, errors_dir):
    """Сохраняет кадр с наложенными зелеными (GT) и красными (Pred) рамками."""
    frame_num = case["frame"]
    img_path = img_dir / f"{frame_num:06d}.jpg"
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    draw_boxes(img, gt_df, frame_num, (0, 255, 0), "GT")
    draw_boxes(img, ts_df, frame_num, (0, 0, 255), "Pred")

    # В OpenCV подписи латиницей, чтобы вместо кириллицы не рисовались знаки вопроса
    title = f"Case {case['idx']:02d}: {case['img_label']} | {case['scene']} frame {frame_num}"
    cv2.putText(img, title, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.putText(img, "Legend: GREEN = Ground Truth, RED = Model Prediction", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    out_name = f"error_case_{case['idx']:02d}_{case['scene']}_f{frame_num}.jpg"
    cv2.imwrite(str(errors_dir / out_name), img)
    return out_name


def save_errors_table(rows, errors_dir):
    """Сохраняет сводную таблицу ошибок в CSV (для Excel)."""
    csv_path = errors_dir / "error_cases.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Пример", "Сцена", "Кадр", "Тип ошибки", "Причина", "GT ID", "Pred ID", "Файл"])
        for r in rows:
            writer.writerow([
                f"Пример {r['idx']}",
                r["scene"],
                r["frame"],
                r["type"],
                r["cause_ru"],
                r["gt_id"],
                r["pred_id"],
                r["file"],
            ])


def main():
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    # Удаляем старые картинки прошлых прогонов, чтобы в папке остались только 12 актуальных примеров
    for old_img in ERRORS_DIR.glob("error_case_*.jpg"):
        old_img.unlink()

    print("Поиск характерных ошибок модели Exp2 (1280, best_1280.pt) на тестовых сценах...")

    table_rows = []
    next_idx = 1

    for scene in TEST_SCENES:
        clean_name = scene.replace("-FRCNN", "")
        gt_file = RAW_DIR / scene / "gt" / "gt.txt"
        ts_file = PRED_DIR / f"{clean_name}.txt"
        img_dir = RAW_DIR / scene / "img1"

        if not gt_file.exists() or not ts_file.exists():
            print(f"Пропуск {clean_name}: не найдены файлы разметки или предсказаний")
            continue

        gt = mm.io.loadtxt(str(gt_file), is_gt=True).sort_index()
        gt_pedestrians = gt[(gt["ClassId"] == 1) & (gt["Confidence"] == 1)]
        ts = mm.io.loadtxt(str(ts_file), is_gt=False).sort_index()

        acc = mm.utils.compare_to_groundtruth(gt_pedestrians, ts, "iou", distth=0.5)
        cases = pick_scene_cases(acc.mot_events, clean_name, next_idx)

        for case in cases:
            out_name = save_error_image(case, img_dir, gt_pedestrians, ts, ERRORS_DIR)
            if out_name:
                case["file"] = out_name
                table_rows.append(case)

        next_idx += len(cases)

    save_errors_table(table_rows, ERRORS_DIR)
    print(f"Готово. Сохранено примеров ошибок: {len(table_rows)} в папку {ERRORS_DIR}")


if __name__ == "__main__":
    main()
