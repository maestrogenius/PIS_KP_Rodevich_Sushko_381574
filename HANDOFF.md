# Простая памятка по подключению модуля детекции и трекинга (FastAPI + Streamlit)

Эта инструкция объясняет, как встроить готовый модуль распознавания людей в сервер на FastAPI и интерфейс на Streamlit.

## 1. Какие файлы нужны для работы

Из всего репозитория твоему сервису нужны только три вещи (пути относительно корня проекта `PIS_KP`):
1. `src/inference/tracker.py` (сам программный модуль с классом `PeopleDetectorTracker`).
2. Веса нейросети в папке `models/`:
   - `models/best_1280.pt` (основная дообученная модель по умолчанию, `imgsz=1280`, лучший `MOTA = 50.46%` среди обученных, минимум ложных срабатываний `Precision = 93.69%`, `FP = 542`, отлично видит дальний план CCTV);
   - `models/best_exp3_640.pt` (сбалансированная дообученная модель, `imgsz=640`, более стабильное удержание ID `IDF1 = 54.53%`);
   - `yolo11s.pt` (предобученная универсальная модель на датасете COCO, `imgsz=640`, лучший общий результат на тесте `MOTA = 54.12%`, `IDF1 = 57.56%`, скачивается автоматически библиотекой Ultralytics при первом запуске).
   Старая первая версия `models/best.pt` также лежит рядом для истории экспериментов, но в итоговом интерфейсе оператора достаточно переключаться между тремя рабочими моделями выше.
3. `configs/bytetrack.yaml` (настройки трекера ByteTrack).

Важно про Git и файлы весов: в `.gitignore` включено правило `*.pt`, чтобы не раздувать репозиторий тяжелыми бинарными файлами. Поэтому после `git clone` или `git pull` файлы `best_1280.pt` и `best_exp3_640.pt` нужно отдельно положить в папку `models/` (передаются архивом или через облако), а `yolo11s.pt` при необходимости загрузится сам.

Установленные библиотеки, которые нужны для запуска: `ultralytics`, `opencv-python`, `numpy`. Если запускать из общего окружения `.venv`, все уже установлено.

## 2. Главное правило: загружай модель один раз при старте

Нельзя писать `PeopleDetectorTracker()` внутри функции обработки HTTP-запроса. Иначе при каждом нажатии кнопки нейросеть будет заново считываться с диска, и сервер зависнет.
Создай один объект (или небольшой словарь из трех готовых моделей для переключения в интерфейсе) при старте `app.py`:

```python
from src.inference.tracker import PeopleDetectorTracker

# Основная модель по умолчанию (best_1280.pt, imgsz=1280)
tracker = PeopleDetectorTracker(
    weights_path="models/best_1280.pt",
    tracker_config="configs/bytetrack.yaml",
    conf_threshold=0.25,
    imgsz=1280,
)

# Пример словаря, если в Streamlit нужен выбор одной из трех рабочих моделей:
MODELS_CONFIG = {
    "YOLO11s MOT17 Exp2 (по умолчанию, 1280)": ("models/best_1280.pt", 1280),
    "YOLO11s MOT17 Exp3 (сбалансированная, 640)": ("models/best_exp3_640.pt", 640),
    "YOLO11s COCO (универсальная, 640)": ("yolo11s.pt", 640),
}
```

## 3. Как проверить одну фотографию (пример для FastAPI)

Функция `predict_image()` принимает картинку OpenCV (BGR) и, если нужно, список углов охранной зоны в пикселях. На выходе сразу обычный словарь Python, который FastAPI сам превратит в JSON.

```python
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File

app = FastAPI()

@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):
    # 1. Превращаем загруженный файл в картинку OpenCV
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    # 2. Задаем охранную зону (необязательно; если зона не нужна, передай None)
    zone = [[100, 400], [600, 400], [600, 1000], [100, 1000]]

    # 3. Запускаем детекцию и возвращаем готовый JSON
    result = tracker.predict_image(img, zone_polygon=zone)
    return result
```

Что вернет `predict_image()`:
```json
{
  "total_people": 3,
  "alarm": true,
  "detections": [
    {"bbox": [251.8, 456.8, 355.6, 705.3], "conf": 0.88, "in_zone": true},
    {"bbox": [1291.5, 462.3, 1355.4, 656.0], "conf": 0.71, "in_zone": false}
  ]
}
```
Поле `"alarm"` становится `true`, если хотя бы один человек наступил ногами внутрь указанного многоугольника `zone`. Если просто нужно нарисовать рамки на картинке, есть готовый метод:
```python
annotated_img = tracker.draw_results(img, result["detections"], zone_polygon=zone)
```

## 4. Как обработать видеоролик

Функция `track_video()` сама открывает видеофайл, отслеживает каждого человека (каждый получает постоянный `id`), проверяет охранную зону и, если указать путь `output_video_path`, сохраняет готовое видео с нарисованными рамками.

```python
result = tracker.track_video(
    video_path="temp/input.mp4",
    output_video_path="temp/output.mp4",
    zone_polygon=[[100, 400], [600, 400], [600, 1000], [100, 1000]],
)
```

Что вернет `track_video()`:
```json
{
  "total_frames": 250,
  "fps": 30.0,
  "unique_people": 12,
  "max_people_in_frame": 7,
  "alarm_frames": 45,
  "output_video": "temp/output.mp4",
  "frames": [
    {
      "frame": 1,
      "people_count": 4,
      "alarm": true,
      "tracks": [
        {"id": 1, "bbox": [251.8, 456.8, 355.6, 705.3], "conf": 0.88, "in_zone": true}
      ]
    }
  ]
}
```

## 5. Как показать видео в Streamlit

1. Принимаешь от пользователя картинку или `.mp4` через `st.file_uploader`.
2. Если это видео, сохраняешь на диск во временную папку и отдаешь в FastAPI (или напрямую вызываешь `tracker.track_video(...)`, если на первом этапе тестируете без FastAPI).
3. Показываешь цифры в интерфейсе через `st.metric`:
   - всего уникальных людей: `result["unique_people"]`;
   - максимум людей в кадре одновременно: `result["max_people_in_frame"]`;
   - кадров с нарушением зоны: `result["alarm_frames"]`.
4. Готовое видео открываешь через `st.video(result["output_video"])`.
   Подсказка: если встроенный плеер браузера не воспроизводит кодек `mp4v` от OpenCV (бывает в некоторых браузерах), видео можно перекодировать одной командой через `ffmpeg` в `H.264` перед отправкой в Streamlit.
5. Если ByteTrack еще не присвоил рамке постоянный номер (редкий случай на первом кадре при низкой уверенности), в поле `"id"` возвращается `-1`, и такая рамка не искажает счетчик `unique_people`.
