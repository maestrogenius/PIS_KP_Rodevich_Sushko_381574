# Сервис детекции и трекинга людей для систем безопасности и видеонаблюдения

Курсовой проект по дисциплине «Прикладные интеллектуальные системы» (БГУИР, кафедра ИСиТ).

## Распределение ролей в команде

1. Инженер данных и машинного обучения: подготовка и разведочный анализ датасета MOT17, реализация классического baseline (`HOG + SVM + IoU`), обучение и серия экспериментов над `YOLO11s + ByteTrack`, расчет метрик CLEAR-MOT и анализ ошибок, модуль инференса с контролем охранных зон ROI и памятка `HANDOFF.md`.
2. Инженер по интеграции и развёртыванию: REST API на FastAPI, демонстрационный веб-интерфейс на Streamlit, контейнеризация (Docker, Docker Compose), логирование и замеры производительности.

## Структура репозитория

- `configs/` : настройки проекта (`project.yaml`) и параметры трекера (`bytetrack.yaml`).
- `src/data/` : визуальный аудит сырой разметки (`visualize_raw.py`), конвертация MOT17 в формат YOLO (`prepare_yolo_dataset.py`) и разведочный анализ (`eda.py`).
- `src/models/` : базовый алгоритм без нейросетей (`baseline_hog_iou.py`), обучение `YOLO11s` (`train_yolo11.py`), проверка предобученной (`test_pretrained.py`) и дообученной (`test_finetuned.py`) моделей.
- `src/inference/` : модуль детекции, трекинга и охранных зон (`tracker.py` с классом `PeopleDetectorTracker`).
- `src/evaluation/` : оценка метрик (`evaluate.py`), поиск и разбор ошибок (`error_analysis.py`), сводка экспериментов Kaggle (`compare_experiments.py`) и проверка новых весов (`test_best_weights.py`).
- `models/` : сохраненные веса (`best_1280.pt` по умолчанию для `imgsz=1280`, `best_exp3_640.pt` сбалансированный вариант на 640, `best.pt` первая версия).
- `reports/` : графики и статистика EDA, графики обучения, 12 примеров ошибок, эксперименты Kaggle (`exp1` .. `exp5`), наглядное сравнение на ночной улице (`demo_comparison/`) и итоговые таблицы CSV.
- `tests/` : модульные автотесты (`test_project.py`).
- `HANDOFF.md` : простая инструкция по подключению модуля к FastAPI и Streamlit.

## Быстрый старт (Python 3.11)

Установите uv
https://docs.astral.sh/uv/getting-started/installation/

Linux/MacOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows

```powershell
winget install --id=astral-sh.uv  -e
```

Затем

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env
```

Запуск основных скриптов (из корня `PIS_KP`):

```powershell
.venv\Scripts\python.exe src/data/eda.py
.venv\Scripts\python.exe src/models/baseline_hog_iou.py
.venv\Scripts\python.exe src/models/test_pretrained.py
.venv\Scripts\python.exe src/models/test_finetuned.py
.venv\Scripts\python.exe src/evaluation/evaluate.py
.venv\Scripts\python.exe src/evaluation/error_analysis.py
.venv\Scripts\python.exe src/evaluation/compare_experiments.py
.venv\Scripts\python.exe src/evaluation/test_best_weights.py
.venv\Scripts\python.exe -m pytest -v tests/test_project.py
```

## Запуск основного файла

```powershell
.venv\Scripts\python.exe src\inference\tracker.py
```

## Итоговые результаты оценки на тестовых сценах (MOT17-09 и MOT17-11)

| Модель                                 | MOTA (%) | IDF1 (%) | Precision (%) | Recall (%) | IDSW | FP   | FN    |
| :------------------------------------- | :------- | :------- | :------------ | :--------- | :--- | :--- | :---- |
| Baseline (HOG + SVM + IoU)             | -43.57   | 12.58    | 21.19         | 15.63      | 156  | 8582 | 12454 |
| Pretrained (YOLO11s COCO + ByteTrack)  | 54.12    | 57.56    | 88.15         | 62.98      | 58   | 1250 | 5464  |
| Fine-tuned (первая версия, 640)        | 46.50    | 46.27    | 80.12         | 62.68      | 92   | 2296 | 5509  |
| Exp3 best (Kaggle, 640)                | 46.43    | 54.53    | 81.30         | 61.01      | 80   | 2071 | 5756  |
| Exp2 best (Kaggle, 1280, по умолчанию) | 50.46    | 48.96    | 93.69         | 54.56      | 62   | 542  | 6708  |
