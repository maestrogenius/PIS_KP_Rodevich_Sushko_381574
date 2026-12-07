"""
Простое дообучение модели YOLO11s на подготовленном датасете MOT17.
Использует официальный метод model.train() из библиотеки Ultralytics.
Графики сохраняются в reports/training/yolo11s_mot17/, лучшие веса в models/best.pt.
"""

from pathlib import Path
import shutil
from ultralytics import YOLO


DATASET_YAML = Path("data/processed/mot17.yaml").resolve()
BASE_MODEL = "yolo11s.pt"
TRAIN_REPORTS_DIR = Path("reports/training").resolve()
RUN_NAME = "yolo11s_mot17"
TARGET_WEIGHTS = Path("models/best.pt")


def train_model():
    """Запускает дообучение YOLO11s на видеокарте и сохраняет лучшие веса."""
    TARGET_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Запуск дообучения YOLO11s на видеокарте...")
    print(f"Файл датасета: {DATASET_YAML}")
    print(f"Папка отчетов обучения: {TRAIN_REPORTS_DIR / RUN_NAME}")

    model = YOLO(BASE_MODEL)

    # Официальный метод обучения Ultralytics
    # plots=True заставляет библиотеку саму рисовать все графики и матрицы ошибок
    model.train(
        data=str(DATASET_YAML).replace("\\", "/"),
        epochs=10,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        seed=42,
        patience=4,
        plots=True,
        project=str(TRAIN_REPORTS_DIR),
        name=RUN_NAME,
        exist_ok=True
    )

    trained_best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if trained_best.exists():
        shutil.copy2(trained_best, TARGET_WEIGHTS)
        print(f"Лучшие веса скопированы в: {TARGET_WEIGHTS}")
    else:
        print(f"Внимание: файл {trained_best} не найден.")

    print(f"Обучение завершено. Графики и таблицы лежат в: {model.trainer.save_dir}")


if __name__ == "__main__":
    train_model()
