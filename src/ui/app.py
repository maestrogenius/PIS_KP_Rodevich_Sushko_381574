"""
Простой веб-интерфейс оператора видеонаблюдения на базе Streamlit.
Все вычисления выполняются через REST API (src/api/app.py), без прямого вызова модели.
Используются только стандартные компоненты Streamlit, без кастомного CSS.

Запуск (при работающем сервере FastAPI):
    .venv\\Scripts\\python.exe -m streamlit run src/ui/app.py
"""

import base64
import csv
import io
import os
import sys
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.zone import initial_percents, load_env_file
from src.ui.zone_canvas import render_zone_canvas


# Адрес сервера FastAPI (локально по умолчанию 127.0.0.1:8000, в Docker задается через API_URL)
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")


def check_api_health():
    """Проверяет доступность сервера FastAPI через GET /health."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def load_models_list():
    """Запрашивает список рабочих моделей через GET /models."""
    fallback = [
        {"key": "best_1280", "title": "YOLO11s MOT17 Exp2 (1280, по умолчанию)", "available": True},
        {"key": "best_exp3_640", "title": "YOLO11s MOT17 Exp3 (640, сбалансированная)", "available": True},
        {"key": "yolo11s_coco", "title": "YOLO11s COCO (640, предобученная)", "available": True},
    ]
    try:
        resp = requests.get(f"{API_URL}/models", timeout=5)
        if resp.status_code == 200:
            items = [m for m in resp.json() if m.get("available")]
            if items:
                return items
    except requests.RequestException:
        pass
    return fallback


def init_zone_percents():
    """Ставит стартовый прямоугольник из DEMO_ZONE, пока его не нарисовали заново."""
    if "zone_l_keep" in st.session_state:
        return
    left, top, right, bottom = initial_percents(os.environ.get("DEMO_ZONE"))

    def snap(value):
        return round(float(value), 1)

    st.session_state.zone_l_keep = snap(left)
    st.session_state.zone_t_keep = snap(top)
    st.session_state.zone_r_keep = snap(right)
    st.session_state.zone_b_keep = snap(bottom)


def video_first_frame(data, suffix):
    """Читает первый кадр видео в RGB. None, если файл не открылся."""
    import tempfile

    import cv2

    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(path, "wb") as handle:
            handle.write(data)
        capture = cv2.VideoCapture(path)
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        if os.path.exists(path):
            os.remove(path)


@st.cache_data(show_spinner=False)
def video_preview_png(data, suffix):
    """Кэширует первый кадр видео как PNG."""
    frame = video_first_frame(data, suffix)
    if frame is None:
        return None
    image = Image.fromarray(frame)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def render_sidebar(health):
    """Отрисовывает стандартную боковую панель настроек модели и охранной зоны ROI."""
    st.sidebar.header("Настройки сервиса")

    if health:
        st.sidebar.success(f"API доступен | Устройство: {health['device']}")
    else:
        st.sidebar.error(f"Нет связи с API ({API_URL}). Сначала запустите сервер FastAPI.")

    models = load_models_list()
    model_titles = {m["title"]: m["key"] for m in models}
    selected_title = st.sidebar.selectbox("Рабочая модель", list(model_titles.keys()))
    model_key = model_titles[selected_title]

    conf_threshold = st.sidebar.slider(
        "Порог уверенности детектора",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    use_roi = st.sidebar.checkbox("Включить охранную зону (ROI)", value=True)
    init_zone_percents()
    if use_roi:
        st.sidebar.caption("Зону задают мышью: зажмите кнопку и растяните прямоугольник на кадре.")

    return model_key, conf_threshold, use_roi


def render_markdown_table(rows, max_rows=30):
    """Выводит простую стандартную Markdown-таблицу без зависимости от pyarrow."""
    if not rows:
        return
    headers = list(rows[0].keys())
    shown = rows[:max_rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in shown:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    st.markdown("\n".join(lines))
    if len(rows) > max_rows:
        st.caption(f"Показаны первые {max_rows} строк из {len(rows)}. Полный журнал доступен по кнопке CSV ниже.")


def rows_to_csv_bytes(rows):
    """Преобразует список словарей в CSV-файл для скачивания (UTF-8 с BOM для Excel)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), delimiter=";")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def render_image_tab(model_key, conf_threshold, use_roi):
    """Вкладка анализа одиночного изображения через POST /detect-image."""
    st.subheader("Детекция людей на изображении")
    uploaded = st.file_uploader("Выберите изображение (JPG, PNG)", type=["jpg", "jpeg", "png"])

    zone_polygon = ""
    if uploaded is not None:
        image = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
        if use_roi:
            zone_polygon = render_zone_canvas(
                image,
                key="zone-image",
                hint="Нарисуйте прямоугольник мышью на кадре.",
            )
        else:
            st.image(image, use_container_width=True)

    if st.button("Запустить детекцию", key="btn_detect_img"):
        if uploaded is None:
            st.warning("Сначала загрузите файл изображения.")
            return

        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")}
        data = {
            "model_name": model_key,
            "conf_threshold": str(conf_threshold),
            "zone_polygon": zone_polygon,
        }

        with st.spinner("Выполняется детекция..."):
            try:
                resp = requests.post(f"{API_URL}/detect-image", files=files, data=data, timeout=60)
            except requests.RequestException as err:
                st.error(f"Ошибка подключения к API: {err}")
                return

        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text) if "application/json" in resp.headers.get("content-type", "") else resp.text
            st.error(f"Ошибка API ({resp.status_code}): {detail}")
            return

        result = resp.json()

        col1, col2, col3 = st.columns(3)
        col1.metric("Людей в кадре", result["total_people"])
        col2.metric("Тревога зоны ROI", "ДА" if result["alarm"] else "НЕТ")
        col3.metric("Время ответа (мс)", result["elapsed_ms"])

        if result["alarm"]:
            st.error("Зафиксировано проникновение в охранную зону ROI!")
        else:
            st.success("Нарушений не обнаружено.")

        img_bytes = base64.b64decode(result["annotated_image_base64"])
        st.image(img_bytes, caption=f"Результат обработки ({result['model']})", use_container_width=True)

        if result["detections"]:
            rows = []
            for idx, det in enumerate(result["detections"], start=1):
                rows.append({
                    "№": idx,
                    "Уверенность": det["conf"],
                    "Координаты [x1, y1, x2, y2]": str(det["bbox"]),
                    "В зоне ROI": "Да" if det["in_zone"] else "Нет",
                })
            st.write("Обнаруженные объекты и уверенность модели:")
            render_markdown_table(rows, max_rows=50)
        else:
            st.info("Люди на изображении не обнаружены.")


def render_video_tab(model_key, conf_threshold, use_roi):
    """Вкладка многообъектного трекинга на видео через POST /track-video."""
    st.subheader("Трекинг людей и журнал инцидентов на видео")
    uploaded = st.file_uploader("Выберите видеофайл (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])

    zone_polygon = ""
    if uploaded is not None and use_roi:
        suffix = Path(uploaded.name).suffix or ".mp4"
        png = video_preview_png(uploaded.getvalue(), suffix)
        if png is None:
            st.warning("Не удалось прочитать первый кадр. Зона для этого файла не задана.")
        else:
            zone_polygon = render_zone_canvas(
                Image.open(io.BytesIO(png)).convert("RGB"),
                key="zone-video",
                hint="Первый кадр. Нарисуйте прямоугольник мышью.",
            )

    if st.button("Запустить трекинг видео", key="btn_track_vid"):
        if uploaded is None:
            st.warning("Сначала загрузите видеофайл.")
            return

        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "video/mp4")}
        data = {
            "model_name": model_key,
            "conf_threshold": str(conf_threshold),
            "zone_polygon": zone_polygon,
        }

        with st.spinner("Идёт покадровый трекинг видео, подождите..."):
            try:
                resp = requests.post(f"{API_URL}/track-video", files=files, data=data, timeout=600)
            except requests.RequestException as err:
                st.error(f"Ошибка подключения к API: {err}")
                return

        if resp.status_code != 200:
            detail = resp.json().get("detail", resp.text) if "application/json" in resp.headers.get("content-type", "") else resp.text
            st.error(f"Ошибка API ({resp.status_code}): {detail}")
            return

        result = resp.json()

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Кадров", result["total_frames"])
        col2.metric("Уникальных людей", result["unique_people"])
        col3.metric("Макс. в кадре", result["max_people_in_frame"])
        col4.metric("Тревожных кадров ROI", result["alarm_frames"])
        col5.metric("Обработка (с)", round(result["elapsed_ms"] / 1000.0, 2))

        if result["alarm_frames"] > 0:
            st.error("На видео зафиксированы нарушения охранной зоны ROI (см. журнал ниже).")
        else:
            st.success("Нарушений охранной зоны на видео не зафиксировано.")

        # Загружаем готовое размеченное видео с сервера FastAPI
        video_id = result["output_video_id"]
        try:
            vid_resp = requests.get(f"{API_URL}/videos/{video_id}", timeout=120)
            if vid_resp.status_code == 200:
                st.video(vid_resp.content)
                st.download_button(
                    label="Скачать размеченное видео (MP4)",
                    data=vid_resp.content,
                    file_name=f"tracked_{uploaded.name}",
                    mime="video/mp4",
                )
        except requests.RequestException as err:
            st.warning(f"Не удалось загрузить видео для предпросмотра: {err}")

        # Формируем журнал инцидентов по кадрам с нарушением зоны ROI
        fps = result["fps"] or 25.0
        incidents = []
        for f_item in result["frames"]:
            if f_item["alarm"]:
                confs = [t["conf"] for t in f_item["tracks"]]
                avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
                incidents.append({
                    "Кадр": f_item["frame"],
                    "Время (с)": round(f_item["frame"] / fps, 2),
                    "Людей в кадре": f_item["people_count"],
                    "Средняя уверенность": avg_conf,
                    "Нарушение ROI": "Да",
                })

        st.write(f"Журнал инцидентов (тревожных кадров: {len(incidents)}):")
        if incidents:
            render_markdown_table(incidents, max_rows=30)
            st.download_button(
                label="Скачать журнал инцидентов (CSV)",
                data=rows_to_csv_bytes(incidents),
                file_name="incidents_log.csv",
                mime="text/csv",
            )
        else:
            st.info("Инцидентов не зафиксировано.")


def main():
    st.set_page_config(page_title="Контроль безопасности: детекция и трекинг людей", layout="wide")
    st.title("Сервис детекции и трекинга людей")
    st.caption("Демонстрационный веб-интерфейс оператора видеонаблюдения (Streamlit + FastAPI).")

    load_env_file(ROOT / ".env")
    health = check_api_health()
    model_key, conf_threshold, use_roi = render_sidebar(health)

    tab_img, tab_vid = st.tabs(["Анализ изображения", "Анализ видео и трекинг"])
    with tab_img:
        render_image_tab(model_key, conf_threshold, use_roi)
    with tab_vid:
        render_video_tab(model_key, conf_threshold, use_roi)


if __name__ == "__main__":
    main()
