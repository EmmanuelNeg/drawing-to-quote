"""Command line: read a drawing and write a quote checklist.

    python -m drawing_to_quote path/to/drawing.pdf --json out.json --md out.md
"""
import argparse
import json
from pathlib import Path

from . import ingest, parse, quote, report


def analyse(path: str, force_ocr: bool = False) -> tuple[parse.Extraction, dict]:
    ex = parse.extract(ingest.load(path, force_ocr=force_ocr))
    return ex, quote.build(ex)


def main():
    ap = argparse.ArgumentParser(description="Read an engineering drawing and produce a technical quote checklist.")
    ap.add_argument("drawing", help="PDF (vector or scanned) or image file")
    ap.add_argument("--json", help="write extraction + checklist as JSON")
    ap.add_argument("--md", help="write the checklist as Markdown")
    ap.add_argument("--ocr", action="store_true", help="force OCR even if the PDF has a text layer")
    a = ap.parse_args()

    ex, q = analyse(a.drawing, a.ocr)
    md = report.markdown(ex, q, Path(a.drawing).name)
    if a.json:
        Path(a.json).write_text(json.dumps({"extraction": ex.to_dict(), "checklist": q}, indent=2, ensure_ascii=False))
    if a.md:
        Path(a.md).write_text(md)
    if not a.json and not a.md:
        print(md)


if __name__ == "__main__":
    main()
