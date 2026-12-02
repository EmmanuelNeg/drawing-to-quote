"""Generate synthetic engineering drawings with known ground truth.

Each drawing is written as:
  <id>.pdf          vector PDF (text layer present, like a CAD export)
  <id>_scan.png     the same sheet rasterised with scan-like noise, skew and blur
  <id>.json         ground truth: title block, dimensions, finishes, notes

Real customer drawings are confidential, so a labelled synthetic set is the
only way to measure extraction accuracy reproducibly. Run:

    python synth/generate.py --n 40 --out data/synthetic --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import cv2
import pymupdf
from reportlab.lib.pagesizes import A3, landscape
from reportlab.pdfgen import canvas

PAGE_W, PAGE_H = landscape(A3)  # 1190.55 x 841.89 pt

MATERIALS = [
    "AL 7075-T6", "AL 6082-T6", "AL 2024-T351", "Ti-6Al-4V", "INCONEL 718",
    "17-4PH H1150", "15-5PH H1025", "AISI 316L", "AISI 4340",
]
FINISHES = [
    "ANODISE MIL-A-8625 TYPE II", "PASSIVATE AMS 2700", "CADMIUM PLATE AMS-QQ-P-416",
    "CHROMATE CONVERSION MIL-DTL-5541", "NONE",
]
CUSTOMERS = ["NORTHWIND AERO", "BLUESKY SYSTEMS", "KESTREL DEFENCE", "ORBITA SPACE"]
TITLES = ["MOUNTING BRACKET", "ACTUATOR LUG", "SPACER PLATE", "HINGE FITTING",
          "SENSOR HOUSING", "CLAMP BLOCK", "SUPPORT RIB", "COVER PLATE"]
NOTE_POOL = [
    "BREAK ALL SHARP EDGES 0.2 MAX",
    "HEAT TREAT TO AMS 2770",
    "PENETRANT INSPECT TO ASTM E1417",
    "FIRST ARTICLE INSPECTION TO AS9102 REQUIRED",
    "MATERIAL CERTIFICATES REQUIRED WITH DELIVERY",
    "SHOT PEEN TO AMS 2430",
    "PART MARK WITH PART NO AND REV",
    "REMOVE ALL BURRS",
    "CERTIFICATE OF CONFORMITY REQUIRED",
]


COMPATIBLE_FINISH = {
    "AL": ["ANODISE MIL-A-8625 TYPE II", "CHROMATE CONVERSION MIL-DTL-5541", "NONE"],
    "STAINLESS": ["PASSIVATE AMS 2700", "NONE"],
    "STEEL": ["CADMIUM PLATE AMS-QQ-P-416", "NONE"],
    "OTHER": ["NONE", "PASSIVATE AMS 2700"],
}


def pick_finish(material: str, rng: random.Random) -> str:
    """Mostly sensible finish/material pairs, with ~10% deliberately wrong so the
    validation rule that catches mismatches has something to find."""
    if rng.random() < 0.1:
        return rng.choice(FINISHES)
    fam = ("AL" if material.startswith("AL") else "STAINLESS" if "PH" in material or "316" in material
           else "STEEL" if "4340" in material else "OTHER")
    return rng.choice(COMPATIBLE_FINISH[fam])


def fmt(v: float, dp: int) -> str:
    return f"{v:.{dp}f}"


def random_dimensions(rng: random.Random) -> list[dict]:
    """Return a list of dimension specs: ground truth plus the text as printed."""
    dims = []

    def add(kind, nominal, text, tol_plus=None, tol_minus=None, count=1, pitch=None, orient="h"):
        dims.append(dict(kind=kind, nominal=nominal, tol_plus=tol_plus, tol_minus=tol_minus,
                         count=count, pitch=pitch, text=text, orient=orient))

    # overall linear sizes, some with explicit tolerances
    for orient in ("h", "h", "v", "v"):
        dp = rng.choice([1, 2])
        nom = round(rng.uniform(12, 220), dp)
        style = rng.random()
        if style < 0.35:
            add("linear", nom, fmt(nom, dp), orient=orient)
        elif style < 0.75:
            t = rng.choice([0.01, 0.02, 0.05, 0.1, 0.2])
            add("linear", nom, f"{fmt(nom, dp)} ±{t:g}", t, -t, orient=orient)
        else:
            tp, tm = rng.choice([(0.1, 0.0), (0.05, 0.0), (0.0, 0.1), (0.2, 0.1)])
            add("linear", nom, f"{fmt(nom, dp)} +{tp:g}/-{tm:g}", tp, -tm, orient=orient)

    # hole callouts
    for _ in range(rng.randint(1, 3)):
        n = rng.choice([1, 2, 4, 6])
        d = round(rng.choice([3.3, 4.2, 5.5, 6.6, 8.0, 10.0, 12.0, 16.0, 20.0]), 1)
        prefix = f"{n}X " if n > 1 else ""
        if rng.random() < 0.5:
            t = rng.choice([0.012, 0.018, 0.025, 0.05])
            add("diameter", d, f"{prefix}Ø{fmt(d, 3 if t < 0.02 else 2)} +{t:g}/-0", t, 0.0, count=n)
        else:
            add("diameter", d, f"{prefix}Ø{fmt(d, 1)} THRU", count=n)

    # threads
    if rng.random() < 0.7:
        size, pitch = rng.choice([(4, 0.7), (5, 0.8), (6, 1.0), (8, 1.25), (10, 1.5), (12, 1.75)])
        n = rng.choice([1, 2, 4])
        prefix = f"{n}X " if n > 1 else ""
        add("thread", float(size), f"{prefix}M{size}x{pitch:g}-6H", count=n, pitch=pitch)

    # radii
    for _ in range(rng.randint(0, 2)):
        r = rng.choice([0.5, 1.0, 2.0, 3.0, 5.0, 8.0])
        add("radius", r, f"R{r:g}" + (" TYP" if rng.random() < 0.4 else ""))

    # angle
    if rng.random() < 0.5:
        a = rng.choice([15, 30, 45, 60])
        add("angle", float(a), f"{a}° ±0.5°", 0.5, -0.5)
    return dims


def draw_title_block(c: canvas.Canvas, tb: dict, gen_tol: list[str]):
    x0, y0, w, h = PAGE_W - 470, 30, 440, 150
    c.setLineWidth(1.2)
    c.rect(x0, y0, w, h)
    rows = [
        [("TITLE", tb["title"], 290), ("CUSTOMER", tb["customer"], 150)],
        [("PART NO", tb["part_no"], 150), ("DWG NO", tb["dwg_no"], 140), ("REV", tb["rev"], 60), ("SHEET", "1 OF 1", 90)],
        [("MATERIAL", tb["material"], 220), ("FINISH", tb["finish"], 220)],
        [("SCALE", tb["scale"], 80), ("UNITS", tb["units"], 80), ("DRAWN", tb["drawn"], 140), ("DATE", tb["date"], 140)],
    ]
    rh = h / len(rows)
    for i, row in enumerate(rows):
        y = y0 + h - (i + 1) * rh
        x = x0
        for label, value, cw in row:
            c.rect(x, y, cw, rh)
            c.setFont("Helvetica", 6)
            c.drawString(x + 3, y + rh - 8, label)
            c.setFont("Helvetica-Bold", 9 if len(value) < 26 else 8)
            c.drawString(x + 6, y + 9, value)
            x += cw
    # general tolerance box to the left of the title block
    gx, gw = x0 - 150, 150
    c.rect(gx, y0, gw, h)
    c.setFont("Helvetica", 6)
    c.drawString(gx + 3, y0 + h - 8, "GENERAL TOLERANCES")
    c.setFont("Helvetica", 9)
    for i, line in enumerate(gen_tol):
        c.drawString(gx + 8, y0 + h - 28 - i * 16, line)


def draw_part_and_dims(c: canvas.Canvas, dims: list[dict], rng: random.Random):
    # part outline: plate with holes
    px, py, pw, ph = 230, 330, 420, 260
    c.setLineWidth(1.6)
    c.rect(px, py, pw, ph)
    for _ in range(4):
        r = rng.uniform(10, 22)
        c.circle(px + rng.uniform(60, pw - 60), py + rng.uniform(60, ph - 60), r)
    c.setLineWidth(0.6)

    h_slots = [py - 30 - 32 * i for i in range(6)]          # below the part
    v_slots = [px - 35 - 40 * i for i in range(4)]          # left of the part
    call_slots = [(px + pw + 40, py + ph - 20 - 42 * i) for i in range(7)]  # right side callouts
    hi = vi = ci = 0
    for d in dims:
        c.setFont("Helvetica", 11)
        if d["kind"] == "linear" and d["orient"] == "h" and hi < len(h_slots):
            y = h_slots[hi]; hi += 1
            x1, x2 = px, px + rng.uniform(0.5, 1.0) * pw
            c.line(x1, y, x2, y); c.line(x1, y - 4, x1, y + 4); c.line(x2, y - 4, x2, y + 4)
            c.drawCentredString((x1 + x2) / 2, y + 3, d["text"])
        elif d["kind"] == "linear" and d["orient"] == "v" and vi < len(v_slots):
            x = v_slots[vi]; vi += 1
            y1, y2 = py, py + rng.uniform(0.6, 1.0) * ph
            c.line(x, y1, x, y2); c.line(x - 4, y1, x + 4, y1); c.line(x - 4, y2, x + 4, y2)
            c.saveState(); c.translate(x - 3, (y1 + y2) / 2); c.rotate(90)
            c.drawCentredString(0, 0, d["text"]); c.restoreState()
        else:
            if ci >= len(call_slots):
                d["skipped"] = True
                continue
            tx, ty = call_slots[ci]; ci += 1
            c.line(tx - 30, ty - 10, tx - 3, ty + 3)          # leader
            c.drawString(tx, ty, d["text"])
            d["orient"] = "h"


def draw_notes(c: canvas.Canvas, notes: list[str]):
    x, y = 40, 200
    c.setFont("Helvetica-Bold", 10)
    c.drawString(x, y, "NOTES:")
    c.setFont("Helvetica", 9)
    for i, n in enumerate(notes):
        c.drawString(x + 4, y - 16 * (i + 1), f"{i + 1}. {n}")


def make_drawing(idx: int, rng: random.Random, out: Path) -> dict:
    dp = rng.choice([1, 2])
    gen_tol = ["X.X ±0.1", "X.XX ±0.05", "ANGLES ±0.5°"] if rng.random() < 0.7 else ["ISO 2768-m"]
    units = "MM"
    tb = dict(
        title=rng.choice(TITLES),
        customer=rng.choice(CUSTOMERS),
        part_no=f"{rng.choice(['MA', 'NA', 'KD', 'OS'])}-{rng.randint(1000, 9999)}-{rng.randint(1, 99):02d}",
        dwg_no=f"D{rng.randint(10000, 99999)}",
        rev=rng.choice(["A", "B", "C", "D", "E"]),
        material=rng.choice(MATERIALS),
        finish=None,
        scale=rng.choice(["1:1", "1:2", "2:1"]),
        units=units,
        drawn=rng.choice(["J SMITH", "A PATEL", "K OKAFOR", "L CHEN"]),
        date=f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
    )
    tb["finish"] = pick_finish(tb["material"], rng)
    dims = random_dimensions(rng)
    finishes = [rng.choice([3.2, 1.6, 0.8, 0.4])] if rng.random() < 0.7 else []
    notes = rng.sample(NOTE_POOL, rng.randint(3, 6))

    did = f"drawing_{idx:03d}"
    pdf_path = out / f"{did}.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=(PAGE_W, PAGE_H))
    c.setTitle(did)
    c.setLineWidth(2); c.rect(20, 20, PAGE_W - 40, PAGE_H - 40)
    draw_part_and_dims(c, dims, rng)
    for i, ra in enumerate(finishes):
        c.setFont("Helvetica", 11)
        c.drawString(700, 640 - 30 * i, f"Ra {ra:g}")
    draw_notes(c, notes)
    draw_title_block(c, tb, gen_tol)
    c.showPage(); c.save()

    render_scan(pdf_path, out / f"{did}_scan.png", rng)

    truth = dict(
        id=did, title_block=tb, general_tolerance=gen_tol,
        dimensions=[{k: d[k] for k in ("kind", "nominal", "tol_plus", "tol_minus", "count", "pitch", "text")} for d in dims if not d.get("skipped")],
        surface_finish_ra=finishes, notes=notes,
    )
    (out / f"{did}.json").write_text(json.dumps(truth, indent=2))
    return truth


def render_scan(pdf_path: Path, png_path: Path, rng: random.Random, dpi: int = 200):
    """Rasterise and degrade the sheet so it looks like a scanned print."""
    doc = pymupdf.open(pdf_path)
    pix = doc[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    h, w = img.shape
    angle = rng.uniform(-0.8, 0.8)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(4, 10), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 80)])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(str(png_path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    for i in range(a.n):
        make_drawing(i, rng, out)
    print(f"wrote {a.n} drawings to {out}")


if __name__ == "__main__":
    main()
