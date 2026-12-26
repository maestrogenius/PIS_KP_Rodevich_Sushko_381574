"""Пересчёт охранной зоны из положения краёв на кадре в полигон для API."""

import json
from pathlib import Path
import os


# Прямоугольник по умолчанию и кадр MOT17-09, для которого он записан.
DEFAULT_DEMO_ZONE = [[100, 400], [600, 400], [600, 1000], [100, 1000]]
DEFAULT_FRAME = (1920, 1080)


def load_env_file(path):
    """Подхватывает KEY=VALUE из .env и не затирает уже заданные переменные окружения."""
    path = Path(path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def parse_zone(raw):
    """Возвращает список точек [[x, y], ...] или прямоугольник по умолчанию."""
    if raw is None or not str(raw).strip():
        return [point[:] for point in DEFAULT_DEMO_ZONE]
    points = json.loads(raw)
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("DEMO_ZONE должен содержать минимум три точки [[x, y], ...]")
    zone = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Каждая точка DEMO_ZONE задаётся парой чисел [x, y]")
        zone.append([int(point[0]), int(point[1])])
    return zone


def initial_percents(raw=None, frame=DEFAULT_FRAME):
    """Левый, верхний, правый и нижний край в процентах кадра."""
    frame_w, frame_h = frame
    try:
        zone = parse_zone(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        zone = [point[:] for point in DEFAULT_DEMO_ZONE]
    xs = [point[0] for point in zone]
    ys = [point[1] for point in zone]

    def percent(value, size):
        if size <= 0:
            return 0.0
        return max(0.0, min(100.0, 100.0 * float(value) / float(size)))

    return (
        percent(min(xs), frame_w),
        percent(min(ys), frame_h),
        percent(max(xs), frame_w),
        percent(max(ys), frame_h),
    )


def polygon_from_percents(width, height, left, top, right, bottom):
    """Строит прямоугольник в пикселях кадра по четырём краям в процентах."""
    if width < 2 or height < 2:
        raise ValueError("Кадр слишком маленький для охранной зоны")

    def edge(percent, size):
        percent = min(100.0, max(0.0, float(percent)))
        value = int(round(percent / 100.0 * size))
        return min(size - 1, max(0, value))

    x1, x2 = sorted((edge(left, width), edge(right, width)))
    y1, y2 = sorted((edge(top, height), edge(bottom, height)))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def normalize_percents(left, top, right, bottom):
    """Кладёт края в диапазон 0..100 и выстраивает левый-правый, верхний-нижний."""
    left, right = sorted((float(left), float(right)))
    top, bottom = sorted((float(top), float(bottom)))

    def clamp(value):
        return max(0.0, min(100.0, value))

    return clamp(left), clamp(top), clamp(right), clamp(bottom)


def polygon_json(width, height, left, top, right, bottom):
    """JSON полигона в том виде, в котором его ждёт REST API."""
    polygon = polygon_from_percents(width, height, left, top, right, bottom)
    return json.dumps(polygon, separators=(",", ":"))


def zones_json(width, height, rects):
    """JSON списка прямоугольников. Пустой список зон API получает как пустую строку."""
    if not rects:
        return ""
    polygons = []
    for rect in rects:
        polygons.append(
            polygon_from_percents(
                width,
                height,
                rect["left"],
                rect["top"],
                rect["right"],
                rect["bottom"],
            )
        )
    if len(polygons) == 1:
        return json.dumps(polygons[0], separators=(",", ":"))
    return json.dumps(polygons, separators=(",", ":"))
