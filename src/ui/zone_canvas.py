"""Холст, на котором зону рисуют мышью поверх кадра."""

import base64
import io

import streamlit as st
from PIL import Image

from src.ui.zone import normalize_percents, polygon_from_percents, zones_json

_CANVAS = None

_HTML = "<canvas></canvas>"

_CSS = """
canvas {
  display: block;
  max-width: 100%;
  cursor: crosshair;
  touch-action: none;
}
"""

_JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  if (!data || !data.image) {
    return;
  }
  const canvas = parentElement.querySelector("canvas");
  if (!canvas) {
    return;
  }
  const ctx = canvas.getContext("2d");
  const img = new Image();
  let rects = Array.isArray(data.rects) ? data.rects.slice() : [];
  let draft = null;
  let drawing = false;
  let origin = null;

  function clamp(value) {
    return Math.max(0, Math.min(100, value));
  }

  function hostWidth() {
    const host = parentElement.host || parentElement;
    return host.clientWidth || canvas.getBoundingClientRect().width || 640;
  }

  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (img.complete && img.naturalWidth) {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    }
    const shown = draft ? rects.concat([draft]) : rects;
    shown.forEach((rect, index) => {
      const x = rect.left / 100 * canvas.width;
      const y = rect.top / 100 * canvas.height;
      const w = (rect.right - rect.left) / 100 * canvas.width;
      const h = (rect.bottom - rect.top) / 100 * canvas.height;
      ctx.fillStyle = "rgba(220, 38, 38, 0.28)";
      ctx.strokeStyle = "rgb(220, 38, 38)";
      ctx.lineWidth = Math.max(2, canvas.width / 400);
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = "rgb(220, 38, 38)";
      ctx.font = Math.max(14, Math.round(canvas.width / 40)) + "px sans-serif";
      ctx.fillText(String(index + 1), x + 6, y + Math.max(16, canvas.width / 35));
    });
  }

  function layout() {
    const cssWidth = Math.max(hostWidth(), 240);
    const aspect = data.height / data.width;
    const cssHeight = cssWidth * aspect;
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = cssWidth + "px";
    canvas.style.height = cssHeight + "px";
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    paint();
  }

  function percentAt(event) {
    const box = canvas.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * 100;
    const y = (event.clientY - box.top) / box.height * 100;
    return [clamp(x), clamp(y)];
  }

  function rectangle(x, y) {
    return {
      left: Math.min(origin[0], x),
      top: Math.min(origin[1], y),
      right: Math.max(origin[0], x),
      bottom: Math.max(origin[1], y),
    };
  }

  function onDown(event) {
    if (event.button !== undefined && event.button !== 0) {
      return;
    }
    event.preventDefault();
    drawing = true;
    canvas.setPointerCapture(event.pointerId);
    origin = percentAt(event);
    draft = rectangle(origin[0], origin[1]);
    paint();
  }

  function onMove(event) {
    if (!drawing) {
      return;
    }
    const point = percentAt(event);
    draft = rectangle(point[0], point[1]);
    paint();
  }

  function onUp(event) {
    if (!drawing) {
      return;
    }
    drawing = false;
    const point = percentAt(event);
    draft = rectangle(point[0], point[1]);
    if (draft.right - draft.left < 0.8 || draft.bottom - draft.top < 0.8) {
      draft = null;
      paint();
      return;
    }
    rects = rects.concat([{
      left: Math.round(draft.left * 10) / 10,
      top: Math.round(draft.top * 10) / 10,
      right: Math.round(draft.right * 10) / 10,
      bottom: Math.round(draft.bottom * 10) / 10,
    }]);
    draft = null;
    paint();
    setStateValue("zones", rects);
  }

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);

  img.onload = layout;
  img.src = data.image;

  const observer = new ResizeObserver(layout);
  const host = parentElement.host || parentElement;
  observer.observe(host);

  return () => {
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    observer.disconnect();
  };
}
"""


def _canvas():
    global _CANVAS
    if _CANVAS is None:
        _CANVAS = st.components.v2.component(
            "zone_drawer",
            html=_HTML,
            css=_CSS,
            js=_JS,
        )
    return _CANVAS


def _jpeg_data_url(image, max_width=960):
    width, height = image.size
    shown = image
    if width > max_width:
        new_height = max(1, int(round(height * max_width / width)))
        shown = image.resize((max_width, new_height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    shown.convert("RGB").save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _clean_rects(zones):
    cleaned = []
    if not isinstance(zones, list):
        return cleaned
    for zone in zones:
        if not isinstance(zone, dict):
            continue
        try:
            left, top, right, bottom = normalize_percents(
                zone["left"], zone["top"], zone["right"], zone["bottom"]
            )
        except (KeyError, TypeError, ValueError):
            continue
        cleaned.append({"left": left, "top": top, "right": right, "bottom": bottom})
    return cleaned


def _remember_zones(key):
    state = st.session_state.get(key) or {}
    zones = state.get("zones") if isinstance(state, dict) else None
    st.session_state.zone_rects_keep = _clean_rects(zones)


def render_zone_canvas(image, key, hint):
    """Показывает кадр и возвращает JSON всех прямоугольников, нарисованных на нём."""
    width, height = image.size
    rects = list(st.session_state.zone_rects_keep)
    left, right = st.columns(2)
    if left.button("Убрать последнюю зону", key=f"{key}-pop", disabled=not rects):
        st.session_state.zone_rects_keep = rects[:-1]
        st.rerun()
    if right.button("Очистить зоны", key=f"{key}-clear", disabled=not rects):
        st.session_state.zone_rects_keep = []
        st.rerun()

    rects = list(st.session_state.zone_rects_keep)
    _canvas()(
        data={
            "image": _jpeg_data_url(image),
            "width": width,
            "height": height,
            "rects": rects,
        },
        default={"zones": rects},
        key=key,
        on_zones_change=lambda: _remember_zones(key),
    )
    rects = list(st.session_state.zone_rects_keep)
    parts = []
    for index, rect in enumerate(rects, start=1):
        polygon = polygon_from_percents(
            width, height, rect["left"], rect["top"], rect["right"], rect["bottom"]
        )
        x1, y1 = polygon[0]
        x2, y2 = polygon[2]
        parts.append(f"{index}: {x2 - x1}×{y2 - y1} px, от ({x1}, {y1}) до ({x2}, {y2})")
    if parts:
        st.caption(f"{hint} Зон: {len(parts)}. " + "; ".join(parts) + ".")
    else:
        st.caption(f"{hint} Зон пока нет.")
    return zones_json(width, height, rects)
