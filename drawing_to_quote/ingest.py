"""Turn a drawing file into positioned text phrases.

Two routes:
  * Vector PDF (CAD export): read the embedded text layer directly. Exact, fast.
  * Scanned PDF or image: OCR with Tesseract. Drawings contain vertical
    dimension text, so the page is read twice (0° and rotated 90°) and the two
    passes are merged, keeping the more confident reading where they overlap.

All coordinates are returned in PDF points (1/72 in), origin top-left, so the
rest of the pipeline does not care which route produced the text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import cv2
import numpy as np
import pymupdf
import pytesseract

OCR_DPI = 300
PSM = 11  # sparse text, no orientation guessing: the 0°/90° passes handle rotation


@dataclass
class Phrase:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 100.0          # 0-100; 100 for vector text
    vertical: bool = False
    source: str = "vector"       # "vector" or "ocr"
    words: list = field(default_factory=list, repr=False)

    @property
    def h(self) -> float:
        return (self.x1 - self.x0) if self.vertical else (self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Page:
    width: float
    height: float
    phrases: list[Phrase]
    route: str                     # "vector" or "ocr"
    image: np.ndarray | None = None


# ---------------------------------------------------------------- vector route

def _vector_phrases(page: pymupdf.Page) -> list[Phrase]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            if not text:
                continue
            x0, y0, x1, y1 = line["bbox"]
            dx, dy = line["dir"]
            out.append(Phrase(text, x0, y0, x1, y1, 100.0, vertical=abs(dy) > abs(dx)))
    return out


# ------------------------------------------------------------------- OCR route

def _preprocess(gray: np.ndarray) -> np.ndarray:
    """Denoise only. Binarising or stripping lines was tested and lowered accuracy
    on noisy scans (it erodes thin characters), so Tesseract gets the grey image."""
    return cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)


def _ocr_words(img: np.ndarray) -> list[dict]:
    # Orientation is handled by our two passes, so Tesseract must not rotate text itself.
    d = pytesseract.image_to_data(img, config=f"--psm {PSM} --oem 1", output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        c = float(d["conf"][i])
        if t and c > 0:
            words.append(dict(text=t, x=d["left"][i], y=d["top"][i], w=d["width"][i], h=d["height"][i], conf=c))
    return words


def _group_words(words: list[dict], vertical: bool) -> list[Phrase]:
    """Join words that share a baseline and sit close together into phrases."""
    order = sorted(range(len(words)), key=lambda i: words[i]["x"])
    used = [False] * len(words)
    phrases = []
    for i in order:
        if used[i]:
            continue
        group = [words[i]]; used[i] = True
        while True:
            last = group[-1]
            cy = last["y"] + last["h"] / 2
            best = None
            for j in order:
                if used[j]:
                    continue
                w = words[j]
                gap = w["x"] - (last["x"] + last["w"])
                hmax = max(last["h"], w["h"])
                if -0.3 * hmax <= gap <= 1.3 * hmax and abs((w["y"] + w["h"] / 2) - cy) < 0.45 * hmax:
                    best = j
                    break
            if best is None:
                break
            used[best] = True; group.append(words[best])
        x0 = min(w["x"] for w in group); y0 = min(w["y"] for w in group)
        x1 = max(w["x"] + w["w"] for w in group); y1 = max(w["y"] + w["h"] for w in group)
        conf = float(np.mean([w["conf"] for w in group]))
        phrases.append(Phrase(" ".join(w["text"] for w in group), x0, y0, x1, y1, conf,
                              vertical=vertical, source="ocr"))
    return phrases


def _overlap(a: Phrase, b: Phrase) -> float:
    ix = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    area = min((a.x1 - a.x0) * (a.y1 - a.y0), (b.x1 - b.x0) * (b.y1 - b.y0)) or 1
    return ix * iy / area


def _ocr_phrases(gray: np.ndarray, dpi: float) -> list[Phrase]:
    clean = _preprocess(gray)
    H, W = clean.shape
    horiz = _group_words(_ocr_words(clean), vertical=False)

    # Vertical dimension text reads bottom-to-top: rotate clockwise so it lies flat.
    rot = cv2.rotate(clean, cv2.ROTATE_90_CLOCKWISE)
    vert = _group_words(_ocr_words(rot), vertical=True)
    for p in vert:  # rotated (x, y) -> page (y', H - x')
        x0, y0, x1, y1 = p.x0, p.y0, p.x1, p.y1
        p.x0, p.x1 = y0, y1
        p.y0, p.y1 = H - x1, H - x0

    # A real reading has the box shape of its pass: flat for horizontal text, tall for
    # vertical. Anything else is a misread of text running the other way.
    def flat(p):
        return (p.x1 - p.x0) >= 0.8 * (p.y1 - p.y0)
    horiz = [p for p in horiz if flat(p) or len(p.text) <= 2]
    vert = [p for p in vert if not flat(p) and len(p.text) >= 2]

    # Where both passes still overlap, keep the stronger reading.
    def score(p):
        return p.conf * len(p.text.replace(" ", ""))
    merged = []
    for p in sorted(horiz + vert, key=lambda p: -score(p)):
        if p.conf < 40 or not p.text.replace(" ", ""):
            continue
        if any(_overlap(p, q) > 0.3 for q in merged):
            continue
        merged.append(p)

    merged += _gap_fill(clean, merged, dpi)

    s = 72.0 / dpi  # pixels -> points
    for p in merged:
        p.x0, p.y0, p.x1, p.y1 = p.x0 * s, p.y0 * s, p.x1 * s, p.y1 * s
    return merged


def _gap_fill(den: np.ndarray, found: list[Phrase], dpi: float) -> list[Phrase]:
    """Second look at character-sized ink that no phrase covers.

    Full-page OCR tends to skip short isolated labels (a radius "R2", a single rev
    letter, a callout touching its leader line). Locate text-like blobs, group them
    into small regions, and read each region on its own as a single line.
    """
    _, bw = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    run = int(dpi * 0.25)
    lines = (cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1)))
             | cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run))))
    locate = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.dilate(lines, np.ones((5, 5), np.uint8))))

    n, lab, st, _ = cv2.connectedComponentsWithStats(locate, connectivity=8)
    lo, hi = dpi * 0.03, dpi * 0.2           # character heights between ~0.8 mm and ~5 mm
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        size = max(w, h)
        if lo <= size <= hi and a >= 15 and a / (w * h) >= 0.12:
            keep[i] = True
    chars = (keep[lab] * 255).astype(np.uint8)
    H, W = chars.shape
    for p in found:                           # ignore ink already read
        chars[max(0, int(p.y0) - 4):int(p.y1) + 4, max(0, int(p.x0) - 4):int(p.x1) + 4] = 0

    out = []
    k = int(dpi * 0.06)
    for vert in (False, True):
        kernel = (1, k) if vert else (k, 1)
        m = cv2.dilate(chars, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        cnt, _, bs, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, cnt):
            x, y, w, h, a = bs[i]
            tall = h > 1.6 * w
            if tall != vert or max(w, h) < dpi * 0.05:
                continue
            pad = int(dpi * 0.02)
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
            crop = den[y0:y1, x0:x1]
            if vert:
                crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
            crop = cv2.copyMakeBorder(crop, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
            d = pytesseract.image_to_data(crop, config="--psm 7 --oem 1", output_type=pytesseract.Output.DICT)
            words = [(t.strip(), float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip() and float(c) >= 0]
            if not words:
                continue
            text = " ".join(t for t, _ in words)
            conf = float(np.mean([c for _, c in words]))
            if conf < 55 or not any(ch.isalnum() for ch in text):
                continue
            core = text.strip("|'\" .")
            if len(core) <= 1 and not core.isupper():   # arrowheads and ticks read as 4, r, 1
                continue
            if re.fullmatch(r"[OoQ0 ]+", core):           # circles (holes) read as O
                continue
            out.append(Phrase(text, x0, y0, x1, y1, conf, vertical=vert, source="ocr-gap"))
            chars[y0:y1, x0:x1] = 0
    return out


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate small scan rotation from the long straight lines (frame, title block)."""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=300, minLineLength=gray.shape[1] // 4, maxLineGap=10)
    if lines is None:
        return gray
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 5:
            angles.append(a)
    if not angles:
        return gray
    angle = float(np.median(angles))
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), borderValue=255)


# --------------------------------------------------------------------- public

def load(path: str | Path, force_ocr: bool = False) -> Page:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        doc = pymupdf.open(path)
        page = doc[0]
        w, h = page.rect.width, page.rect.height
        phrases = [] if force_ocr else _vector_phrases(page)
        if len(phrases) >= 5:
            return Page(w, h, phrases, "vector")
        pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
        gray = _deskew(gray)
        return Page(w, h, _ocr_phrases(gray, OCR_DPI), "ocr", gray)

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read {path}")
    # Assume an A3 sheet scanned at an unknown resolution: upscale towards OCR_DPI.
    sheet_w_mm = 420 if gray.shape[1] > gray.shape[0] else 297
    scale = OCR_DPI / (gray.shape[1] / (sheet_w_mm / 25.4))
    if scale > 1.1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = _deskew(gray)
    dpi = gray.shape[1] / (sheet_w_mm / 25.4)
    ph = _ocr_phrases(gray, dpi)
    return Page(gray.shape[1] * 72 / dpi, gray.shape[0] * 72 / dpi, ph, "ocr", gray)
