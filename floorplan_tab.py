"""Floor-plan area estimator for an existing Streamlit app.

Use it from your app in one of two ways:
  A) single-file app / tabs:   from floorplan_tab import render ; render()    (inside a tab or page)
  B) multipage app:            make pages/Floor_Plan_Area.py containing the two lines above
Needs best.pt next to this file (or set FLOORPLAN_WEIGHTS) and Tesseract installed.
"""
import os, platform
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import fp_pipeline as fp

WEIGHTS = Path(os.environ.get("FLOORPLAN_WEIGHTS", Path(__file__).with_name("best.pt")))
CALIBRATION = 1.5        # multiplier applied to sum of all detected areas (accounts for wall thickness & loading)
CONF = 0.16

if platform.system() == "Windows":
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@st.cache_resource(show_spinner="Loading the label detector...")
def load_model():
    from ultralytics import YOLO
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"best.pt not found at {WEIGHTS}")
    return YOLO(str(WEIGHTS))


@st.cache_resource(show_spinner="Loading OCR engine...")
def load_ocr():
    return fp.rapid()


def _draw(img, items):
    out = img.copy()
    for it in items:
        x1, y1, x2, y2 = map(int, it["box"])
        r = it["reading"]
        col = (0, 160, 0) if (r and it["class"] == "room") else ((0, 0, 255) if not r else (160, 100, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _merge_scored_boxes(scored_boxes, iou_thr=0.45):
    """Merge detections across full image and overlapping tiles without double-counting."""
    ordered = sorted(scored_boxes, key=lambda item: item[1], reverse=True)
    kept = []
    for box, _score in ordered:
        if any(fp.iou(box, kb) >= iou_thr for kb in kept):
            continue
        kept.append(box)
    return fp.dedupe(kept)


def _extract_scored(res, dx=0, dy=0):
    xyxy = res.boxes.xyxy.cpu().numpy().tolist()
    confs = getattr(res.boxes, "conf", None)
    scores = confs.cpu().numpy().tolist() if confs is not None else [1.0] * len(xyxy)
    return [([b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], float(s)) for b, s in zip(xyxy, scores)]


def _predict_boxes(model, img_bgr, conf=CONF):
    """Detect dimension boxes using full-image + tiled YOLO for huge or unclear floor plans."""
    H, W = img_bgr.shape[:2]
    scored = _extract_scored(model.predict(img_bgr, conf=conf, imgsz=1280, verbose=False)[0])

    # Huge floor plans shrink tiny labels at 1280px; scan overlapping tiles for full recall
    grid = 3 if max(H, W) > 3000 else (2 if max(H, W) > 1500 else 1)
    if grid > 1:
        overlap = 0.15
        tile_w = int(np.ceil(W / (grid - (grid - 1) * overlap)))
        tile_h = int(np.ceil(H / (grid - (grid - 1) * overlap)))
        step_x = max(1, int(tile_w * (1.0 - overlap)))
        step_y = max(1, int(tile_h * (1.0 - overlap)))
        for gy in range(grid):
            y0 = min(gy * step_y, max(0, H - tile_h))
            y1 = min(H, y0 + tile_h)
            for gx in range(grid):
                x0 = min(gx * step_x, max(0, W - tile_w))
                x1 = min(W, x0 + tile_w)
                tile = img_bgr[y0:y1, x0:x1]
                res_t = model.predict(tile, conf=conf, imgsz=1280, verbose=False)[0]
                scored.extend(_extract_scored(res_t, dx=x0, dy=y0))

    boxes = _merge_scored_boxes(scored)

    # Low-contrast / unclear image fallback: sharpen + CLAHE pass if very few labels were found
    if len(boxes) < 4:
        enh = fp._enhance_crop(img_bgr)
        res_e = model.predict(enh, conf=max(0.12, conf - 0.04), imgsz=1280, verbose=False)[0]
        scored.extend(_extract_scored(res_e))
        boxes = _merge_scored_boxes(scored)

    return boxes


def analyze(img_bgr, model=None, conf=CONF):
    """Run the whole pipeline on one plan image. Returns a dict the UI can show."""
    model = model or load_model()
    load_ocr()
    boxes = _predict_boxes(model, img_bgr, conf=conf)
    items = fp.run_plan(img_bgr, boxes, mode="pipeline")
    rooms = fp.summarise(items)
    room_sum = float(sum(r["area_sqft"] for r in rooms))
    estimated_sqft = room_sum * CALIBRATION
    return {
        "rooms": rooms,
        "room_sum_sqft": room_sum,
        "estimated_sqft": estimated_sqft,
        "estimated_sqm": estimated_sqft * fp.SQM_PER_SQFT,
        "n_boxes": len(boxes),
        "unparsed": sum(1 for i in items if not i["reading"]),
        "excluded": [],
        "annotated_rgb": _draw(img_bgr, items),
    }


def render():
    st.subheader("Floor plan area estimator")
    st.caption("Upload ONE flat's floor plan with printed dimensions (feet-inches, with or without metres).")
    up = st.file_uploader("Floor plan image", type=["png", "jpg", "jpeg"])
    if up is None:
        return
    img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that image.")
        return
    try:
        with st.spinner("Detecting and reading the dimensions..."):
            r = analyze(img)
    except Exception as e:                       # show the real reason in the UI instead of a blank page
        st.error(f"Analysis failed: {e}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Areas found", len(r["rooms"]))
    c2.metric("Sum of detected dimensions", f'{r["room_sum_sqft"]:,.0f} sq ft')
    c3.metric("Estimated total area", f'{r["estimated_sqft"]:,.0f} sq ft',
              help=f'{r["estimated_sqm"]:,.1f} sq m')
    st.image(r["annotated_rgb"], caption="Green = room dimension counted, Blue = other/unnamed dimension counted, Red = box that could not be read", use_container_width=True)
    if r["rooms"]:
        df = pd.DataFrame(r["rooms"])[["name", "L_ft", "W_ft", "area_sqft", "check"]]
        df.columns = ["Room / Area", "Length (ft)", "Width (ft)", "Area (sq ft)", "Feet/metre check"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    if r["unparsed"]:
        with st.expander("Boxes that could not be read"):
            st.write(f'{r["unparsed"]} box(es) could not be read.')
    st.info(f"The estimate is the sum of all detected dimensions x {CALIBRATION}. Always check the area table.")
