# Drawing to Quote

Reads a 2D engineering drawing and produces a technical quote checklist: what the
part is, what it is made of, every dimension and tolerance, the processes and
inspection it will need, and the questions to put to the customer before quoting.

It works on vector PDFs exported from CAD and on scanned drawings, and every value
it reports keeps the raw text it came from and a confidence score, so an estimator
can check it rather than trust it blindly.

## Why

In precision manufacturing, quoting starts with an engineer reading the customer's
drawing line by line: material, finish, tolerances, threads, special processes,
inspection requirements. It is slow, it depends on experience, and a missed
tolerance or process call-up can turn a profitable job into a loss. This project
automates the reading and the first pass of technical validation, and leaves the
engineering judgement to a person.

## How it works

```
drawing (PDF / image)
   │
   ├─ vector PDF ──► text layer with positions (PyMuPDF)                    exact
   └─ scan/image ──► deskew ─► denoise ─► Tesseract OCR, two passes         ~10 s/page
                      (0° for horizontal text, 90° for vertical dimension text)
                      ─► keep the reading whose box shape fits its pass
                      ─► gap-fill: find text-sized ink nothing has read yet and
                         OCR each patch on its own (catches "R2", rev letters, callouts)
   │
   ▼
layout ─► title block (label → value below it), general tolerance box, notes,
          drawing field (everything else)
   │
   ▼
parse ──► dimensions: linear, Ø, R, M threads, angles, counts (4X), THRU/TYP,
          ±t, +a/-b, general tolerance by decimal places or ISO 2768
          OCR repairs, each one recorded: @/©→Ø, £/+→±, "2 13.3"→"213.3",
          leader-line noise, lost Ø on hole callouts (only if the literal value is
          implausible for the part), split fragments re-joined
   │
   ▼
quote rules ─► material family and machinability, tightest tolerance and what it
               implies (grinding / CMM), surface finish route, threads → gauges,
               special processes (heat treat, anodise, NDT, shot peen...), quality
               requirements (AS9102 FAI, certs, CofC), finish/material mismatch
               check, questions for the customer, list of items to check
```

Everything after OCR is deterministic and rule-based. That is deliberate: in a
quality-critical setting every number has to be traceable to the drawing, and
every rule has to be readable by the estimator who relies on it.

## Results

Evaluated on 40 synthetic drawings the code was not tuned on (generated with a
different seed from the development set). A dimension only counts as correct if
its type, nominal value, explicit tolerance, count and thread pitch are all right.

| Metric | vector | scan |
|---|---|---|
| Drawings | 40 | 40 |
| Dimension precision (exact incl. tolerance) | 100.0% | 88.8% |
| Dimension recall (exact incl. tolerance) | 100.0% | 76.0% |
| Dimension F1 | 100.0% | 81.9% |
| Dimension recall (kind + nominal only) | 100.0% | 78.5% |
| Title-block fields correct (mean of 10) | 100.0% | 92.5% |
| Notes recovered | 100.0% | 100.0% |
| Surface finish correct | 100.0% | 100.0% |
| Seconds per drawing | 0.1 | 13.4 |

The vector route reads the CAD text layer, so it is exact on these drawings. The
scan route is the hard case. On scans, 89% of the dimensions it reports are exactly
right, and anything it repaired or read with low confidence is listed for review.

How the scan numbers got here:

| Version | Test set | Dimension F1 (scans) |
|---|---|---|
| v1: two-pass OCR, gap-fill, parser repairs | 40 drawings, seed 7 | 73.5% |
| v2: fixes from error analysis of v1 (below) | 40 fresh drawings, seed 99 | **81.9%** |

Error analysis of v1 on 8 drawings found that most misses were hole callouts. Their
tolerances were read as a separate phrase, or Ø was misread as G, %, 2 or 9. Angle
± symbols were also misread as 4 or 2, and "R0.5" came out as "ROS". v2 attaches
tolerance fragments to the callout on their left, widens the Ø repair set, repairs
angle tolerances and repairs letters inside numbers. The final figures come from a
newly generated set so the fixes are not graded on the drawings that suggested them.

![Annotated scan](docs/example_overlay.png)

*Green: dimension read cleanly. Orange: dimension read with a repair or low confidence, listed for review. Blue: other text.*

Real customer drawings are confidential, so the evaluation set is generated:
`synth/generate.py` draws A3 sheets with a part outline, horizontal and vertical
dimensions, hole and thread callouts, radii, angles, surface finish, notes, a
general tolerance box and a title block, writes the ground truth alongside, and
produces a degraded "scan" of each sheet (blur, noise, JPEG artefacts, skew).

## Usage

```bash
pip install -r requirements.txt          # also needs the tesseract binary
python -m drawing_to_quote samples/drawing_001_scan.png            # checklist to stdout
python -m drawing_to_quote drawing.pdf --json out.json --md out.md
streamlit run app.py                     # upload a drawing, see boxes + checklist

python synth/generate.py --n 40 --out data/synthetic --seed 7
python -m drawing_to_quote.evaluate data/synthetic --route both -v
pytest
```

`samples/` has two drawings with their ground truth and the checklists produced
from them.

## Limitations

- Synthetic drawings are cleaner and more regular than real ones. Expect lower
  accuracy on real scans until it is tested on a labelled set of real drawings.
- GD&T feature control frames, datum symbols and surface texture symbols are not
  read yet; only text call-ups are.
- It reads text, not geometry: it does not reconstruct the part or check that the
  dimensions are complete.
- Single-sheet drawings only, with labelled title-block cells.
- The quote rules use generic thresholds and do not produce a price.

## Next steps

1. Label 50 to 100 real drawings and measure against them.
2. Detect GD&T frames and symbols with a small object-detection model, then read
   the frame contents.
3. Use a vision-language model as a fallback reader for low-confidence regions, with
   its output checked by the same parsers and rules before it is accepted.
4. Produce an AS9102 balloon drawing from the extracted features.
5. Tune the quote rules with an estimator against past quotes.

## Layout

```
drawing_to_quote/
  ingest.py     PDF/image → positioned text (vector route, OCR route)
  parse.py      title block, general tolerances, dimensions, notes
  quote.py      quote checklist rules
  report.py     Markdown output
  evaluate.py   accuracy against ground truth
synth/generate.py   synthetic drawings + ground truth
app.py              Streamlit interface
tests/              unit and end-to-end tests
```
