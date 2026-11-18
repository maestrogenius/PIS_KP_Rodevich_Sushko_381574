# Сервис детекции и трекинга людей для систем безопасности и видеонаблюдения

Курсовой проект по дисциплине «Прикладные интеллектуальные системы» (БГУИР, кафедра ИСиТ).

## Распределение ролей в команде

1. Инженер данных и машинного обучения: подготовка и разведочный анализ датасета MOT17, реализация baseline (HOG + SVM + базовый IoU-трекер), обучение и оценка основной модели (YOLO11s + ByteTrack), анализ ошибок и передача модуля инференса.
2. Инженер по интеграции и развёртыванию: REST API на FastAPI, демонстрационный веб-интерфейс на Streamlit, контейнеризация (Docker, Docker Compose), логирование и замеры производительности.

## Структура репозитория

- `configs/` : настройки проекта, разбиение сцен MOT17 и конфигурация трекера ByteTrack.
- `src/data/` : загрузка, конвертация MOT17 в формат YOLO и скрипты EDA.
- `src/models/` : реализация baseline (`HOG + SVM + IoU`) и обучение `YOLO11s`.
- `src/inference/` : переиспользуемый модуль детекции, трекинга и контроля охранных зон для подключения к FastAPI.
- `src/evaluation/` : расчет метрик детекции (`mAP@50`, `Precision`, `Recall`) и трекинга (`MOTA`, `IDF1`), генерация разбора ошибок.
- `reports/` : таблицы экспериментов, графики EDA, сводные метрики и примеры ошибок для пояснительной записки.
- `tests/` : модульные тесты (`pytest`).

## Быстрый старт (Python 3.11 + uv)

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Проверка доступности GPU:

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
