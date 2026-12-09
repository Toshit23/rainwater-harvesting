#!/usr/bin/env python3
"""
Floor-plan area pipeline
  YOLO (dimension_label boxes) -> crop -> enlarge -> OCR (several engines/scales, voted)
  -> parser (feet vs metres cross-check) -> room names -> sum of room areas

Usage
  python pipeline.py --images test_images --weights best.pt --out results [--gt ground_truth.json]
  python pipeline.py --images test_images --mode baseline ...   # no YOLO: full-page OCR only
"""
import argparse, collections, concurrent.futures, difflib, glob, json, os, re, sys, threading
import cv2
import numpy as np

M2FT = 3.280839895
SQM_PER_SQFT = 0.09290304

# ---------------------------------------------------------------- OCR engines
_rapid = None
_rapid_lock = threading.Lock()

def rapid():
    global _rapid
    with _rapid_lock:
        if _rapid is None:
            from rapidocr_onnxruntime import RapidOCR
            _rapid = RapidOCR()
    return _rapid

def ocr_rapid(img_bgr):
    engine = rapid()
    with _rapid_lock:
        res, _ = engine(img_bgr)
    return res or []          # [(poly, text, score), ...]

def ocr_tess(gray, psm):
    import pytesseract
    return pytesseract.image_to_string(gray, config=f"--psm {psm}").strip()

# ---------------------------------------------------------------- parsing
QUOTES = "'’′`\"”″°"
NUM = r"\d[\d'’′`\"”″°.,\-]*"
SEP = r"[\s|]*[xX×*✕✖⨯+][\s|]*"
DIM_RX = re.compile(rf"({NUM}){SEP}({NUM})")

def split_ft_in(digits):
    """'311' -> (3,11); '116' -> (11,6); '73' -> (7,3). Quote marks were lost by OCR."""
    out = []
    for i in range(1, len(digits)):
        f, inch = digits[:i], digits[i:]
        if len(inch) > 2 or (len(inch) == 2 and inch[0] == "0"):
            continue
        f, inch = int(f), int(inch)
        if 0 <= inch <= 11 and 1 <= f <= 80:
            out.append((3 <= f <= 24, f, inch))
    out.sort(key=lambda t: (not t[0], -t[1]))
    return [(f, i) for _, f, i in out]

def tok_to_feet(tok):
    """one side of 'A X B' -> list of (kind, feet_value) alternatives, best first.
       kind 'ft' = feet+inches, 'm' = metres (decimal, no quote)"""
    t = tok.strip()
    mf = re.fullmatch(r"(\d{1,2})\s*['’′`\"”″°]\s*(?:-\s*)?(\d{1,2})?\s*[\"”″'’′]*", t)
    if mf:
        a, b = int(mf.group(1)), int(mf.group(2) or 0)
        if 1 <= a <= 80 and b <= 11:
            return [("ft", a + b / 12)]
    core = t.strip(QUOTES + ".,")
    if re.fullmatch(r"\d[.,]\d{2}", core) and not any(q in t for q in "'’′`\"”″°"):
        m = float(core.replace(",", "."))
        return [("m", m)]
    marker = re.search(r"['’′`°\"”″]", core)
    if marker:
        a, b = core[:marker.start()], core[marker.end():]
        b = re.sub(r"[^\d]", "", b)
        a = re.sub(r"[^\d]", "", a)
        if a and 1 <= int(a) <= 80:
            inch = int(b) if b else 0
            if inch <= 11:
                return [("ft", int(a) + inch / 12)]
            # 'x'xx where inch part collapsed e.g. 3'11 fine; 3'111 -> garbage
        return []
    digits = re.sub(r"[^\d]", "", core)
    if not digits:
        return []
    return [("ft", f + i / 12) for f, i in split_ft_in(digits)]

def _as_metres(tok):
    """'285' -> 2.85 (OCR dropped the decimal point of a metre value)"""
    d = tok.strip().strip(QUOTES + ".,")
    return [("m", int(d) / 100)] if re.fullmatch(r"\d{3}", d) else []

def parse_dim(text):
    """Return list of candidate readings [{'kind','L','W'}] (L,W in feet or metres)."""
    s = text.replace("\n", " ")
    cands = []
    for m in DIM_RX.finditer(s):
        la, lb = tok_to_feet(m.group(1)), tok_to_feet(m.group(2))
        if la and la[0][0] == "m" and not lb:
            lb = _as_metres(m.group(2))
        if lb and lb[0][0] == "m" and not la:
            la = _as_metres(m.group(1))
        for ka, va in la[:2]:
            for kb, vb in lb[:2]:
                if ka != kb:
                    continue
                cands.append({"kind": ka, "L": va, "W": vb, "raw": m.group(0)})
        if cands:
            break
    return cands

def plausible(c):
    f = 1.0 if c["kind"] == "ft" else M2FT
    L, W = c["L"] * f, c["W"] * f
    return 1.5 <= L <= 80 and 1.5 <= W <= 80

# ---------------------------------------------------------------- room names
VOCAB = {
    "BEDROOM": "room", "BED": "room", "TOILET": "room", "KITCHEN": "room", "UTILITY": "room",
    "LIVING": "room", "DINING": "room", "BALCONY": "room", "STUDY": "room", "STORE": "room",
    "DRESS": "room", "POWDER": "room", "HALL": "room", "TERRACE": "room", "BATH": "room",
    "BATHROOM": "room", "POOJA": "room", "WC": "room", "FOYER": "room",
    "LOBBY": "other", "PASSAGE": "other", "LIFT": "other", "STAIRCASE": "other", "CORRIDOR": "other",
}

def name_kind(text):
    words = [w for w in re.split(r"[^A-Za-z]+", text.upper()) if len(w) >= 3 or w in ("WC",)]
    best = None
    for w in words:
        mt = difflib.get_close_matches(w, VOCAB.keys(), n=1, cutoff=0.72)
        if mt:
            best = mt[0]
            break
    return best

def page_names(img, scale=None):
    if scale is None:
        h, w = img.shape[:2]
        scale = 1.0 if max(h, w) >= 2200 else 1.5
    big = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    toks = []
    for poly, text, sc in ocr_rapid(big):
        kw = name_kind(text)
        if kw:
            p = np.array(poly) / scale
            x1, y1 = p.min(0); x2, y2 = p.max(0)
            toks.append({"kw": kw, "text": text, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2, "w": x2 - x1})
    return toks

def assoc_name(box, toks, line_h):
    x1, y1, x2, y2 = box
    cx, h, w = (x1 + x2) / 2, line_h, max(x2 - x1, 20)
    best, bs = None, 1e9
    for t in toks:
        dy = y1 - t["cy"]
        if not (-0.6 * h <= dy <= 2.4 * h):
            continue
        dx = abs(t["cx"] - cx)
        if dx > max(0.8 * w, 0.6 * t["w"]) + 6:
            continue
        s = max(dy, 0) / h + 1.2 * dx / w
        if s < bs:
            best, bs = t, s
    return best

# ---------------------------------------------------------------- crop OCR
def isolate_text(crop):
    """YOLO boxes often include slivers of the neighbouring text line (or the room name above).
       Keep only full-height text bands; drop partial bands that touch the crop edge."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (g < t * 0.85).sum(1).astype(float)
    if ink.max() == 0:
        return crop
    on = ink > 0.12 * ink.max()
    bands, start = [], None
    for i, v in enumerate(on):
        if v and start is None: start = i
        if not v and start is not None: bands.append([start, i]); start = None
    if start is not None: bands.append([start, len(on)])
    merged = []
    for b in bands:
        if merged and b[0] - merged[-1][1] <= 2: merged[-1][1] = b[1]
        else: merged.append(b)
    if not merged:
        return crop
    tallest = max(b[1] - b[0] for b in merged)
    keep = [b for b in merged
            if (b[1] - b[0]) >= 0.7 * tallest or (b[0] > 0 and b[1] < len(on))]
    keep = [b for b in keep if (b[1] - b[0]) >= 0.5 * tallest] or [max(merged, key=lambda b: b[1] - b[0])]
    y0, y1 = max(0, keep[0][0] - 3), min(len(on), keep[-1][1] + 3)
    return crop[y0:y1]

def _prep_crop_scale(crop, s):
    c = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(c, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _enhance_crop(crop):
    """Boost local contrast and sharpen blurry/low-res floor-plan text crops."""
    if crop is None or crop.size == 0:
        return crop
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(merged, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(merged, 1.5, blur, -0.5, 0)


def _neighbor_safe_vertical_bounds(idx, boxes_src, H, W):
    """Return max safe (y_top_limit, y_bottom_limit) around box idx without intruding into other boxes."""
    x1, y1, x2, y2 = [int(round(v)) for v in boxes_src[idx]]
    bh = max(y2 - y1, 12)
    pad_y = max(16, int(1.35 * bh))
    y_top = max(0, y1 - pad_y)
    y_bot = min(H, y2 + pad_y)
    for j, ob in enumerate(boxes_src):
        if j == idx:
            continue
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in ob]
        # Only constrain if horizontally overlapping
        if min(x2, ox2) - max(x1, ox1) <= 0:
            continue
        if oy2 <= y1 and oy2 > y_top:
            y_top = oy2
        if oy1 >= y2 and oy1 < y_bot:
            y_bot = oy1
    return y_top, y_bot


def _ocr_crop_variants(crop):
    """Try enhanced, raw, and 90-degree rotated views on a stubborn/red crop."""
    if crop is None or crop.size == 0:
        return []
    readings = []
    variants = [
        ("enh", _enhance_crop(crop)),
        ("raw", crop),
        ("rot90cw", cv2.rotate(_enhance_crop(crop), cv2.ROTATE_90_CLOCKWISE)),
        ("rot90ccw", cv2.rotate(_enhance_crop(crop), cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    for tag, var in variants:
        c = _prep_crop_scale(var, 4)
        txt_r = " | ".join(t for _, t, _ in ocr_rapid(c))
        readings.append((f"rec_{tag}_rapid@4", txt_r))
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        readings.append((f"rec_{tag}_tess@4", ocr_tess(g, 6)))
        readings.append((f"rec_{tag}_otsu@4", ocr_tess(otsu, 6)))
        if vote(readings) is not None:
            break
    return readings


def _recover_unparsed_box(img, idx, boxes_src):
    """Attempt recovery on a red/unparsed box: wider crop, sharpening, rotation, and 2-line expansion."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in boxes_src[idx]]
    pad_x, pad_y = 6, 6
    wide = img[max(0, y1 - pad_y):min(H, y2 + pad_y), max(0, x1 - pad_x):min(W, x2 + pad_x)]
    rd = _ocr_crop_variants(wide)
    voted = vote(rd)
    if voted is not None:
        return voted, rd[0][1] if rd else ""

    # Two-line stacked label recovery (e.g., 3'0"X above 5'11"), clamped so it never steals a neighbor box
    y_top, y_bot = _neighbor_safe_vertical_bounds(idx, boxes_src, H, W)
    wx1, wx2 = max(0, x1 - 8), min(W, x2 + 8)
    for crop_2l in (
        img[y_top:min(H, y2 + 4), wx1:wx2],
        img[max(0, y1 - 4):y_bot, wx1:wx2],
    ):
        if crop_2l.shape[0] <= (y2 - y1) + 4:
            continue
        c = _prep_crop_scale(_enhance_crop(crop_2l), 4)
        txt_r = " | ".join(t for _, t, _ in ocr_rapid(c))
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        txt_t = ocr_tess(g, 6)
        rd2 = [("2line_rapid", txt_r), ("2line_tess", txt_t)]
        voted2 = vote(rd2)
        if voted2 is not None:
            return voted2, txt_r or txt_t
    return None, rd[0][1] if rd else ""


def _dim_key(c):
    return (
        c["kind"],
        round(c["L"] * (12 if c["kind"] == "ft" else 100)),
        round(c["W"] * (12 if c["kind"] == "ft" else 100)),
    )


def _has_explicit_unit_marker(txt):
    return any(ch in txt for ch in ("'", "’", "′", "`", "°", "."))


def _batch_rapid_crops(crops, scale):
    """Run RapidOCR once over a vertical montage of cropped boxes for fast batch reading."""
    if not crops:
        return [""] * len(crops)
    prepared = [_prep_crop_scale(c, scale) for c in crops]
    max_w = max(p.shape[1] for p in prepared)
    gap = 40
    total_h = sum(p.shape[0] for p in prepared) + gap * (len(prepared) - 1)
    canvas = np.full((total_h, max_w, 3), 255, dtype=np.uint8)
    bands = []
    y = 0
    for p in prepared:
        h, w = p.shape[:2]
        canvas[y:y + h, :w] = p
        bands.append((y, y + h))
        y += h + gap

    # Group OCR detections back to each crop row by vertical center
    row_tokens = [[] for _ in prepared]
    for poly, text, _ in ocr_rapid(canvas):
        pts = np.array(poly)
        cy = float(pts[:, 1].mean())
        cx = float(pts[:, 0].mean())
        for idx, (y0, y1) in enumerate(bands):
            if y0 <= cy <= y1:
                row_tokens[idx].append((cx, text))
                break

    out = []
    for toks in row_tokens:
        toks.sort(key=lambda t: t[0])
        out.append(" | ".join(t[1] for t in toks))
    return out


def _has_fast_consensus(readings):
    """True when at least 2 readings parse to the same plausible dimension with no conflict."""
    keys = []
    for _, txt in readings:
        cs = [c for c in parse_dim(txt) if plausible(c)]
        if cs:
            keys.append(_dim_key(cs[0]))
    return len(keys) >= 2 and len(set(keys)) == 1


def read_box(img, box, scales=(3, 4), pad=2, fast=False):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
    crop = isolate_text(crop)
    scaled = {s: _prep_crop_scale(crop, s) for s in scales}
    readings = []   # (engine, text)

    if fast:
        # Fast path: run RapidOCR across scales + one Tesseract check; skip extra subprocesses on unanimous consensus
        for s in scales:
            txt = " | ".join(t for _, t, _ in ocr_rapid(scaled[s]))
            readings.append((f"rapid@{s}", txt))
        first_s = scales[0]
        g0 = cv2.cvtColor(scaled[first_s], cv2.COLOR_BGR2GRAY)
        readings.append((f"tess@{first_s}/psm6", ocr_tess(g0, 6)))
        if _has_fast_consensus(readings):
            return readings

        # Fallback: run remaining Tesseract passes when engines disagree or fail to parse
        for s in scales:
            g = g0 if s == first_s else cv2.cvtColor(scaled[s], cv2.COLOR_BGR2GRAY)
            _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            psms = (7,) if s == first_s else (6, 7)
            for psm in psms:
                readings.append((f"tess@{s}/psm{psm}", ocr_tess(g, psm)))
            readings.append((f"tessbin@{s}", ocr_tess(otsu, 6)))
        return readings

    for s in scales:
        c = scaled[s]
        txt = " | ".join(t for _, t, _ in ocr_rapid(c))
        readings.append((f"rapid@{s}", txt))
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for psm in (6, 7):
            readings.append((f"tess@{s}/psm{psm}", ocr_tess(g, psm)))
        readings.append((f"tessbin@{s}", ocr_tess(otsu, 6)))
    return readings

def vote(readings):
    """Parse every OCR reading, vote on the result. Returns dict or None."""
    votes = collections.Counter()
    first = {}
    for eng, txt in readings:
        cs = [c for c in parse_dim(txt) if plausible(c)]
        for rank, c in enumerate(cs):
            key = (c["kind"], round(c["L"] * (12 if c["kind"] == "ft" else 100)),
                   round(c["W"] * (12 if c["kind"] == "ft" else 100)))
            votes[key] += 1.0 if rank == 0 else 0.4
            first.setdefault(key, c)
    if not votes:
        return None
    ranked = votes.most_common()
    top = ranked[0][0]
    c = dict(first[top])
    c["votes"] = ranked[0][1]
    c["n_readings"] = len(readings)
    c["alts"] = [(k, v) for k, v in ranked[1:4]]
    return c

# ---------------------------------------------------------------- geometry helpers
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0

def dedupe(boxes):
    keep = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        ab = (b[2] - b[0]) * (b[3] - b[1])
        dup = False
        for k in keep:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0])); iy = max(0, min(b[3], k[3]) - max(b[1], k[1]))
            if ix * iy / ab > 0.6:
                dup = True; break
        if not dup:
            keep.append(b)
    return keep

# ---------------------------------------------------------------- feet vs metres check
def to_ft(c):
    f = 1.0 if c["kind"] == "ft" else M2FT
    return c["L"] * f, c["W"] * f

def key_to_reading(k):
    kind, l, w = k
    d = 12 if kind == "ft" else 100
    return {"kind": kind, "L": l / d, "W": w / d}

def agree(ft_pair, m_pair, tol=0.35):
    (a, b), (c, d) = ft_pair, m_pair
    c, d = c * M2FT, d * M2FT
    return (abs(a - c) <= tol and abs(b - d) <= tol) or (abs(a - d) <= tol and abs(b - c) <= tol)

def pair_and_check(items):
    """items: list of dicts with box, reading. Pair metre boxes with the feet box under/next to them,
       cross-check, and repair the feet reading from alternatives when they disagree."""
    ms = [i for i in items if i["reading"] and i["reading"]["kind"] == "m"]
    fs = [i for i in items if i["reading"] and i["reading"]["kind"] == "ft"]
    for m in ms:
        mb = m["box"]; mh = mb[3] - mb[1]; mcx = (mb[0] + mb[2]) / 2
        best, bd = None, 1e9
        for f in fs:
            if f.get("paired"):
                continue
            fb = f["box"]; dy = fb[1] - mb[3]
            if -0.5 * mh <= dy <= 2.2 * mh and abs((fb[0] + fb[2]) / 2 - mcx) <= max(mb[2] - mb[0], fb[2] - fb[0]) * 0.7:
                if dy < bd:
                    best, bd = f, dy
        if best is None:
            continue
        best["paired"] = m["paired"] = True
        m["pair"], best["pair"] = best, m
        mpair = (m["reading"]["L"], m["reading"]["W"])
        fpair = to_ft(best["reading"])
        if agree(fpair, mpair):
            best["check"] = m["check"] = "feet=metres OK"
            continue
        # disagreement: look for a feet alternative that matches the metres reading
        fixed = None
        for k, v in best["reading"].get("alts", []):
            if k[0] == "ft":
                r = key_to_reading(k)
                if agree((r["L"], r["W"]), mpair):
                    fixed = r; break
        if fixed:
            best["reading"].update(fixed); best["check"] = m["check"] = "feet repaired from metres"
        else:
            # keep the metres value (cleaner digits), flag it
            best["reading"] = dict(m["reading"], alts=[]); best["check"] = m["check"] = "feet!=metres -> metres used"
    return items

# ---------------------------------------------------------------- area
def area_sqft(c):
    L, W = to_ft(c)
    return L * W

def run_plan(img, boxes_src, weights=None, mode="pipeline"):
    names = page_names(img)
    items = []
    if mode == "pipeline":
        if boxes_src:
            H, W = img.shape[:2]
            pad = 2
            crops = []
            for b in boxes_src:
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                crop = img[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)]
                crops.append(isolate_text(crop))

            # Batch RapidOCR at 3x and 4x in just 2 inference calls instead of 2*N calls
            rapid3 = _batch_rapid_crops(crops, 3)
            rapid4 = _batch_rapid_crops(crops, 4)

            items = [None] * len(boxes_src)
            fallback_indices = []
            for i, b in enumerate(boxes_src):
                r3, r4 = rapid3[i], rapid4[i]
                rd = [("rapid@3", r3), ("rapid@4", r4)]
                if _has_fast_consensus(rd) and (_has_explicit_unit_marker(r3) or _has_explicit_unit_marker(r4)):
                    items[i] = {"box": list(map(float, b)), "reading": vote(rd), "raw": r3}
                else:
                    fallback_indices.append((i, b, rd))

            if fallback_indices:
                max_workers = min(6, len(fallback_indices))
                def _process_fallback(entry):
                    idx, b, rd_rapid = entry
                    rd_tess = []
                    crop = crops[idx]
                    for s in (3, 4):
                        c = _prep_crop_scale(crop, s)
                        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
                        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        for psm in (6, 7):
                            rd_tess.append((f"tess@{s}/psm{psm}", ocr_tess(g, psm)))
                        rd_tess.append((f"tessbin@{s}", ocr_tess(otsu, 6)))
                    rd = rd_rapid + rd_tess
                    return idx, {"box": list(map(float, b)), "reading": vote(rd), "raw": rd_rapid[0][1]}

                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for idx, item in pool.map(_process_fallback, fallback_indices):
                        items[idx] = item

            # Final recovery pass for any still-unparsed (red) boxes: contrast, rotation, and 2-line expansion
            still_red = [i for i, it in enumerate(items) if it and not it["reading"]]
            if still_red:
                def _recover(idx):
                    return idx, _recover_unparsed_box(img, idx, boxes_src)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(still_red))) as pool:
                    for idx, (rec_reading, rec_raw) in pool.map(_recover, still_red):
                        if rec_reading is not None:
                            items[idx]["reading"] = rec_reading
                            if rec_raw:
                                items[idx]["raw"] = rec_raw
    else:   # baseline: full-page OCR lines that contain a dimension
        for poly, text, sc in ocr_rapid(img):
            cs = [c for c in parse_dim(text) if plausible(c)]
            if cs:
                p = np.array(poly); x1, y1 = p.min(0); x2, y2 = p.max(0)
                c = dict(cs[0]); c["alts"] = []; c["votes"] = 1
                items.append({"box": [float(x1), float(y1), float(x2), float(y2)], "reading": c, "raw": text})
    pair_and_check(items)
    line_h = float(np.median([i["box"][3] - i["box"][1] for i in items])) if items else 20.0
    for it in items:
        it.setdefault("check", "")
        tgt = it["pair"] if it.get("pair") and it["pair"]["box"][1] < it["box"][1] else it
        nm = assoc_name(tgt["box"], names, line_h)
        it["name"] = nm["text"] if nm else None
        it["kw"] = nm["kw"] if nm else None
        it["class"] = VOCAB[nm["kw"]] if nm else "unnamed"
    return items

def summarise(items):
    rooms = []
    for it in items:
        r = it["reading"]
        if not r:
            continue
        if r["kind"] == "m" and it.get("pair"):
            continue      # metres box already represented by its feet partner
        if r["kind"] == "ft" and it.get("pair") and it["pair"]["box"][1] < it["box"][1]:
            pass          # feet box: name was taken from the metres box above
        rooms.append(it)
    # a paired feet box inherits the name of the metres box; metres boxes carry the same name -> count once
    out = []
    for it in rooms:
        L, W = to_ft(it["reading"])
        raw = it["reading"].get("raw") or it.get("raw") or ""
        label = it["name"] or it["kw"] or (f"Area ({raw})" if raw else "Area")
        out.append({"name": label, "L_ft": round(L, 3), "W_ft": round(W, 3), "area_sqft": round(L * W, 2),
                    "check": it["check"], "votes": it["reading"].get("votes")})
    return out


# ---------------------------------------------------------------- ground truth / evaluation
def ft(s):
    m = re.fullmatch(r"(\d+)'(\d+)", s)
    return int(m.group(1)) + int(m.group(2)) / 12

def gt_total(rooms):
    return sum(ft(r[1]) * ft(r[2]) for r in rooms)

def key(L, W):
    return tuple(sorted((round(L * 12), round(W * 12))))

def exact_matches(est_rooms, gt_rooms):
    g = collections.Counter(key(ft(r[1]), ft(r[2])) for r in gt_rooms)
    e = collections.Counter(key(r["L_ft"], r["W_ft"]) for r in est_rooms)
    return sum((g & e).values())

def label_pr(pred_boxes, gt_label_file, W, H, thr=0.5):
    gts = []
    for line in open(gt_label_file):
        _, cx, cy, w, h = map(float, line.split())
        gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    used, tp = set(), 0
    for p in pred_boxes:
        best, bi = 0, None
        for i, g in enumerate(gts):
            if i in used: continue
            v = iou(p, g)
            if v > best: best, bi = v, i
        if bi is not None and best >= thr:
            used.add(bi); tp += 1
    return tp, len(pred_boxes), len(gts)

def annotate(img, items, path):
    out = img.copy()
    for it in items:
        x1, y1, x2, y2 = map(int, it["box"])
        r = it["reading"]
        col = (0, 160, 0) if (r and it["class"] == "room") else ((0, 0, 255) if not r else (160, 100, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
    cv2.imwrite(path, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="test_images")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--gt", default=None)
    ap.add_argument("--labels", default=None, help="dir of YOLO txt labels (optional, for detection recall)")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--mode", choices=["pipeline", "baseline", "both"], default="both")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(a.weights)
    gt = json.load(open(a.gt)) if a.gt else {}
    report = {}
    for path in sorted(glob.glob(os.path.join(a.images, "*.jpg")) + glob.glob(os.path.join(a.images, "*.png"))):
        plan = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        H, W = img.shape[:2]
        res = model.predict(img, conf=a.conf, imgsz=1280, verbose=False)[0]
        boxes = dedupe(res.boxes.xyxy.cpu().numpy().tolist())
        report[plan] = {"n_boxes": len(boxes)}
        if a.labels and os.path.exists(os.path.join(a.labels, plan + ".txt")):
            tp, npred, ngt = label_pr(boxes, os.path.join(a.labels, plan + ".txt"), W, H)
            report[plan]["detection"] = {"tp": tp, "pred": npred, "gt": ngt}
        modes = ["baseline", "pipeline"] if a.mode == "both" else [a.mode]
        for mode in modes:
            items = run_plan(img, boxes, mode=mode)
            rooms = summarise(items)
            total = sum(r["area_sqft"] for r in rooms)
            entry = {"rooms_found": len(rooms), "total_sqft": round(total, 1), "total_sqm": round(total * SQM_PER_SQFT, 1),
                     "rooms": rooms,
                     "unparsed_boxes": sum(1 for i in items if not i["reading"]),
                     "excluded_non_rooms": [(i["name"] or "unnamed", i["reading"]["raw"] if i["reading"] else i["raw"])
                                            for i in items if i["reading"] and i["class"] != "room"]}
            if plan in gt:
                g = gt[plan]["rooms"]
                gtot = gt_total(g)
                entry.update({"gt_total_sqft": round(gtot, 1), "gt_rooms": len(g),
                              "error_sqft": round(total - gtot, 1), "error_pct": round(100 * (total - gtot) / gtot, 1),
                              "exact_room_dims": exact_matches(rooms, g)})
            report[plan][mode] = entry
            annotate(img, items, os.path.join(a.out, f"{plan}_{mode}.jpg"))
    json.dump(report, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    print(json.dumps({p: {m: {k: v for k, v in d.items() if k not in ("rooms",)} if isinstance(d, dict) else d
                           for m, d in r.items()} for p, r in report.items()}, indent=1))

if __name__ == "__main__":
    main()
