"""Streamlit front end: upload a drawing, see what was read and the quote checklist.

    streamlit run app.py
"""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import streamlit as st

from drawing_to_quote import ingest, parse, quote, report

st.set_page_config(page_title="Drawing to Quote", layout="wide")
st.title("Drawing to Quote")
st.caption("Reads an engineering drawing (vector PDF, scanned PDF or image) and builds a technical quote checklist. "
           "Every value keeps its source text and confidence so it can be checked.")

up = st.file_uploader("Drawing", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
force_ocr = st.checkbox("Force OCR (ignore any PDF text layer)")
if not up:
    st.info("Upload a drawing to start. Sample drawings are in data/synthetic.")
    st.stop()

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / up.name
    path.write_bytes(up.getvalue())
    with st.spinner("Reading drawing..."):
        page = ingest.load(path, force_ocr=force_ocr)
        ex = parse.extract(page)
        q = quote.build(ex)
    if path.suffix.lower() == ".pdf":
        pix = pymupdf.open(path)[0].get_pixmap(dpi=100)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
    else:
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

# Overlay: green = parsed dimension, blue = other text that was read, orange = needs review
sx, sy = img.shape[1] / page.width, img.shape[0] / page.height
raws = {d.raw: d for d in ex.dimensions}
for p in page.phrases:
    d = raws.get(p.text)
    colour = (0, 160, 0) if d else (40, 90, 220)
    if d and (d.corrections or d.conf < 80):
        colour = (255, 140, 0)
    cv2.rectangle(img, (int(p.x0 * sx), int(p.y0 * sy)), (int(p.x1 * sx), int(p.y1 * sy)), colour, 2)

left, right = st.columns([3, 2])
with left:
    st.image(img, caption="Green: dimension  ·  Orange: check this  ·  Blue: other text", width="stretch")
with right:
    c = st.columns(3)
    c[0].metric("Dimensions", q["features"]["dimensions"])
    c[1].metric("Tightest band (mm)", q["tolerances"]["tightest_band_mm"] or "-")
    c[2].metric("Complexity", q["complexity"]["level"])
    st.markdown(report.markdown(ex, q, up.name))

st.download_button("Download JSON", json.dumps({"extraction": ex.to_dict(), "checklist": q}, indent=2, ensure_ascii=False),
                   file_name=Path(up.name).stem + "_quote.json")
st.download_button("Download checklist (Markdown)", report.markdown(ex, q, up.name), file_name=Path(up.name).stem + "_quote.md")
