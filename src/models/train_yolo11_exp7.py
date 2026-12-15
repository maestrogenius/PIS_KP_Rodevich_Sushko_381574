"""
Эксперимент 7: мягкое дообучение YOLO11s по рекомендациям преподавателя.
Отличия от прошлых прогонов:
  - прореженный датасет (каждый 3-й кадр в train, файл mot17_step3.yaml);
  - заморозка первых 10 слоев backbone (freeze=10);
  - пониженная скорость обучения lr0=0.0005 (AdamW, чтобы Ultralytics не перезаписал lr0);
  - усиленные аугментации (mosaic, HSV, scale, translate);
  - сохранение весов каждой эпохи (save_period=1) для последующего выбора по трекингу IDF1.
"""

from pathlib import Path
from ultralytics import YOLO


DATASET_YAML = Path("data/processed/mot17_step3.yaml").resolve()
BASE_MODEL = "yolo11s.pt"
OUT_PROJECT = Path("reports/experiments").resolve()
RUN_NAME = "exp7_freeze_1280"

# На GTX 1660 SUPER (6 ГБ VRAM) с freeze=10 и batch=2 разрешение 1280 должно помещаться.
# Если не хватит видеопамяти (CUDA out of memory), поменяй на IMGSZ = 640 и BATCH = 8.
IMGSZ = 1280
BATCH = 2
EPOCHS = 8


def train_exp7():
    """Запускает мягкое дообучение YOLO11s и сохраняет чекпоинты по эпохам."""
    if not DATASET_YAML.exists():
        print(f"Ошибка: не найден файл {DATASET_YAML}. Сначала запусти src/data/prepare_yolo_dataset.py")
        return

    OUT_PROJECT.mkdir(parents=True, exist_ok=True)
    print(f"Запуск Эксперимента 7 (imgsz={IMGSZ}, batch={BATCH}, epochs={EPOCHS}, freeze=10, lr0=0.0005)...")

    model = YOLO(BASE_MODEL)

    model.train(
        data=str(DATASET_YAML).replace("\\", "/"),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        workers=2,
        seed=42,
        optimizer="AdamW",
        lr0=0.0005,
        freeze=10,
        patience=4,
        save_period=1,
        # Усиленные аугментации против запоминания фона 4 сцен
        mosaic=1.0,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        scale=0.5,
        translate=0.15,
        plots=True,
        project=str(OUT_PROJECT),
        name=RUN_NAME,
        exist_ok=True,
    )

    print(f"\nОбучение Exp7 завершено. Чекпоинты эпох лежат в: {model.trainer.save_dir / 'weights'}")


if __name__ == "__main__":
    train_exp7()
