# Сервис детекции и трекинга людей для систем безопасности и видеонаблюдения

Курсовой проект по дисциплине «Прикладные интеллектуальные системы» (БГУИР, кафедра ИСиТ).

## Распределение ролей в команде

1. Инженер данных и машинного обучения: подготовка и разведочный анализ датасета MOT17, реализация классического baseline (`HOG + SVM + IoU`), обучение и серия экспериментов над `YOLO11s + ByteTrack`, расчет метрик CLEAR-MOT и анализ ошибок, модуль инференса с контролем охранных зон ROI (`src/inference/tracker.py`) и памятка `HANDOFF.md`.
2. Инженер по интеграции и развёртыванию: REST API на FastAPI (`src/api/app.py`), демонстрационный веб-интерфейс на Streamlit (`src/ui/app.py`), автотесты API (`tests/test_api.py`), замеры производительности (`src/evaluation/benchmark_api.py`), логирование (`logs/api_requests.jsonl`) и контейнеризация (`Dockerfile`, `docker-compose.yml`).

## Структура репозитория

- `configs/` : настройки проекта (`project.yaml`) и параметры трекера (`bytetrack.yaml`).
- `src/data/` : визуальный аудит сырой разметки (`visualize_raw.py`), конвертация MOT17 в формат YOLO (`prepare_yolo_dataset.py`) и разведочный анализ (`eda.py`).
- `src/models/` : базовый алгоритм без нейросетей (`baseline_hog_iou.py`), обучение `YOLO11s` (`train_yolo11.py`, `train_yolo11_exp7.py`), проверка предобученной (`test_pretrained.py`) и дообученной (`test_finetuned.py`) моделей.
- `src/inference/` : модуль детекции, трекинга и охранных зон (`tracker.py` с классом `PeopleDetectorTracker`).
- `src/api/` : сервер REST API на FastAPI (`app.py`, OpenAPI `/docs`, логирование в `logs/api_requests.jsonl`).
- `src/ui/` : демонстрационный веб-интерфейс оператора на Streamlit (`app.py`).
- `src/evaluation/` : оценка метрик (`evaluate.py`), подбор порогов трекера (`tune_bytetrack.py`), выбор эпохи по `IDF1` (`select_exp7_epoch.py`), поиск и разбор ошибок (`error_analysis.py`), сводка экспериментов (`compare_experiments.py`), проверка весов (`test_best_weights.py`) и замер производительности API (`benchmark_api.py`).
- `models/` : сохраненные веса (`best_exp7.pt` по умолчанию для `imgsz=1280`, `best_1280.pt` вариант с минимумом FP, промежуточные `best_exp3_640.pt` и `best.pt`).
- `reports/` : графики и статистика EDA, графики обучения, 12 примеров ошибок, эксперименты Kaggle (`exp1` .. `exp5`), сводки качества и таблица замера производительности API (`reports/performance/api_benchmark.csv`).
- `tests/` : модульные автотесты ядра (`test_project.py`) и REST API (`test_api.py`).
- `Dockerfile`, `docker-compose.yml`, `.dockerignore` : запуск всей системы одной командой.

## Быстрый старт локально (Python 3.11)

Установите `uv` (https://docs.astral.sh/uv/getting-started/installation/):

Linux/MacOS:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows:
```powershell
winget install --id=astral-sh.uv -e
```

Создайте виртуальное окружение и установите зависимости:
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env
```

### Запуск веб-сервиса локально (2 терминала)

Терминал 1 (REST API, Swagger доступен на `http://127.0.0.1:8000/docs`):
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Терминал 2 (Веб-интерфейс Streamlit доступен на `http://localhost:8501`):
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/ui/app.py
```

### Запуск в Docker (одной командой)

Положите веса (`best_exp7.pt`, `best_1280.pt`) в папку `models/` и выполните:
```powershell
docker compose up --build
```
После запуска будут доступны:
- REST API и документация OpenAPI: `http://localhost:8000/docs`
- Веб-интерфейс оператора: `http://localhost:8501`
- Журнал запросов API: `logs/api_requests.jsonl`

### Запуск автотестов и скриптов оценки

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
.\.venv\Scripts\python.exe src/evaluation/benchmark_api.py
.\.venv\Scripts\python.exe src/data/eda.py
.\.venv\Scripts\python.exe src/evaluation/evaluate.py
.\.venv\Scripts\python.exe src/evaluation/error_analysis.py
.\.venv\Scripts\python.exe src/evaluation/compare_experiments.py
```

## Итоговые результаты оценки на тестовых сценах (MOT17-09 и MOT17-11)

| Модель | MOTA (%) | IDF1 (%) | Precision (%) | Recall (%) | IDSW | FP | FN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline (HOG + SVM + IoU) | -43.57 | 12.58 | 21.19 | 15.63 | 156 | 8582 | 12454 |
| Pretrained (YOLO11s COCO 640) | 54.12 | 57.56 | 88.15 | 62.98 | 58 | 1250 | 5464 |
| Pretrained (YOLO11s COCO 1280) | 51.47 | 57.64 | 81.80 | 66.67 | 54 | 2189 | 4920 |
| Fine-tuned (первая версия, 640) | 46.50 | 46.27 | 80.12 | 62.68 | 92 | 2296 | 5509 |
| Exp3 best (Kaggle, 640) | 46.43 | 54.53 | 81.30 | 61.01 | 80 | 2071 | 5756 |
| Exp2 best (Kaggle, 1280) | 50.46 | 48.96 | 93.69 | 54.56 | 62 | 542 | 6708 |
| Exp2 best (1280, tuned ByteTrack) | 49.55 | 48.55 | 86.79 | 59.10 | 82 | 1328 | 6037 |
| **Exp7 (freeze=10, step=3, 1280, по умолчанию)** | **58.65** | **58.19** | **89.04** | **67.29** | **52** | **1222** | **4829** |

## Замеры производительности REST API (NVIDIA GTX 1660 SUPER, 6 ГБ VRAM)

| Эндпоинт | Модель | Объём | Средний отклик (мс) | P95 / на кадр (мс) | Скорость | CPU (%) | RAM (МБ) | GPU VRAM (МБ) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| POST /detect-image | best_exp7 | 20 фото (Full HD) | 62.9 | 71.2 | 15.89 req/s | 6.2 | 1235.2 | 193.7 |
| POST /track-video | best_exp7 | 50 кадров (MP4) | 4474.7 | 89.5 | 11.17 FPS | 7.5 | 1259.2 | 201.5 |
| POST /detect-image | yolo11s_coco | 20 фото (Full HD) | 61.1 | 78.1 | 16.37 req/s | 6.1 | 1322.8 | 165.9 |
| POST /track-video | yolo11s_coco | 50 кадров (MP4) | 4338.2 | 86.8 | 11.53 FPS | 7.7 | 1326.2 | 196.5 |
