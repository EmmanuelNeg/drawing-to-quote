"""Interpret positioned text as drawing content: title block, general tolerances,
dimensions, surface finish and notes.

Everything here is deterministic and explainable: each extracted value keeps the
raw text it came from, its confidence, and a flag if an OCR correction was applied,
so a quoting engineer can check it against the drawing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher

from .ingest import Page, Phrase

NUM = r"\d+(?:\.\d+)?"

# Title-block labels and the variants seen on real drawings.
TITLE_LABELS = {
    "title": ["TITLE", "DESCRIPTION", "PART NAME"],
    "customer": ["CUSTOMER", "CLIENT"],
    "part_no": ["PART NO", "PART NUMBER", "P/N"],
    "dwg_no": ["DWG NO", "DRAWING NO", "DRG NO", "DRAWING NUMBER"],
    "rev": ["REV", "REVISION", "ISSUE"],
    "material": ["MATERIAL", "MATL", "MATERIAL SPEC"],
    "finish": ["FINISH", "SURFACE TREATMENT", "PROTECTIVE FINISH"],
    "scale": ["SCALE"],
    "units": ["UNITS", "DIMENSIONS IN"],
    "drawn": ["DRAWN", "DRAWN BY"],
    "date": ["DATE"],
    "sheet": ["SHEET"],
}
ALL_LABELS = {lab for labs in TITLE_LABELS.values() for lab in labs} | {"GENERAL TOLERANCES", "NOTES", "NOTES:"}


@dataclass
class Dimension:
    kind: str                       # linear | diameter | radius | thread | angle
    nominal: float
    tol_plus: float | None = None
    tol_minus: float | None = None
    count: int = 1
    pitch: float | None = None
    suffix: str | None = None
    raw: str = ""
    conf: float = 100.0
    tol_source: str = "explicit"    # explicit | general | none
    corrections: list[str] = field(default_factory=list)

    @property
    def band(self) -> float | None:
        if self.tol_plus is None or self.tol_minus is None:
            return None
        return round(self.tol_plus - self.tol_minus, 6)


@dataclass
class Extraction:
    route: str
    title_block: dict = field(default_factory=dict)
    title_block_conf: dict = field(default_factory=dict)
    general_tolerance: dict = field(default_factory=dict)
    dimensions: list[Dimension] = field(default_factory=list)
    surface_finish_ra: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unparsed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for dim, src in zip(d["dimensions"], self.dimensions):
            dim["band"] = src.band
        return d


# ----------------------------------------------------------------- normalising

def normalise(text: str, ocr: bool) -> tuple[str, list[str]]:
    """Canonicalise symbols, and undo common OCR confusions on drawings."""
    fixes = []
    t = text.strip().strip("|'\"“”‘’—_~ ").strip()
    t = t.replace("⌀", "Ø").replace("−", "-").replace("–", "-").replace("+/-", "±")
    t = re.sub(r"(\d),\.?(\d)", r"\1.\2", t)
    if not ocr:
        return t, fixes
    if "£" in t:                                   # Tesseract reads ± as £ fairly often
        t = t.replace("£", "±"); fixes.append("£→±")
    # a single digit split off the front of a number: "2 13.3" -> "213.3"
    m = re.match(r"^(\d) (\d+\.\d+)(\b.*)$", t)
    if m:
        t = m.group(1) + m.group(2) + m.group(3); fixes.append("joined split number")
    # ± in an angle tolerance read as 4, 2 or +: "30° 40.5°" -> "30° ±0.5°"
    t2 = re.sub(r"°\s+[42+t]\s?(\d*\.\d+)\s*[°\"]", r"° ±\1°", t)
    if t2 != t:
        t = t2; fixes.append("angle ± repaired")
    # letters inside a number after R/Ø/M: "ROS" -> "R05" (O→0, S→5, I/l→1, B→8)
    t2 = re.sub(r"(^|(?<=\s))((?:[RØM])[0-9OoSIlB.]*[0-9OoS][0-9OoSIlB.]*)(?=\s|$|x|\+|±)",
                lambda m: m.group(2)[0] + m.group(2)[1:].translate(str.maketrans("OoSIlB", "005118")), t)
    # a number with a lost decimal point after a leading zero: "R05" -> "R0.5"
    t2 = re.sub(r"(^|[\sRØ])0(\d)(?![\d.])", r"\g<1>0.\2", t2)
    if t2 != t:
        t = t2; fixes.append("letters/decimal in number repaired")
    # Ø read as @ © ¢ O or o directly before a number
    t2 = re.sub(r"(^|\s)[@©¢OoG%&](?=\.?\d)", r"\1Ø", t)
    t2 = t2.replace("Ø.", "Ø")
    if t2 != t:
        t = t2; fixes.append("symbol→Ø")
    return t, fixes


# ------------------------------------------------------------------ dimensions

DIM_RE = re.compile(rf"""
    (?:(?P<count>\d{{1,2}})\s*[Xx×]\s+)?
    (?P<prefix>Ø|R|M)?
    (?P<nom>{NUM})
    (?:\s*[xX×]\s*(?P<pitch>{NUM})(?:\s*-\s*(?P<cls>\d[A-Za-z]{{1,2}}))?)?
    (?P<deg>°)?
    (?:\s*(?P<tol>±\s*{NUM}°?|\+\s*{NUM}\s*/\s*-\s*{NUM}|\+\s*{NUM}°?))?
    (?:\s+(?P<suffix>THRU|TYP|DEEP))?
    \s*$""", re.X)


def parse_dimension(text: str, conf: float = 100.0, ocr: bool = False) -> Dimension | None:
    t, fixes = normalise(text, ocr)
    m = DIM_RE.search(t)
    if not m:
        return None
    lead = t[:m.start()].strip()
    if lead and (len(lead) > 4 or not m.group("count") and not m.group("prefix")):
        return None                                # real text before the number: not a dimension
    if lead:
        fixes.append(f"ignored leader noise '{lead}'")
    g = m.groupdict()
    nominal = float(g["nom"])
    count = int(g["count"]) if g["count"] else 1
    prefix, suffix = g["prefix"], g["suffix"]

    if prefix == "Ø":
        kind = "diameter"
    elif prefix == "R":
        kind = "radius"
    elif prefix == "M":
        kind = "thread"
    elif g["deg"]:
        kind = "angle"
    elif suffix == "THRU" or g["count"]:
        kind = "diameter"                         # a counted hole callout whose Ø was lost
        fixes.append("inferred Ø from hole callout")
    else:
        kind = "linear"

    tp = tm = None
    tol = (g["tol"] or "").replace(" ", "").replace("°", "")
    if tol.startswith("±"):
        tp, tm = float(tol[1:]), -float(tol[1:])
    elif "/" in tol:
        a, b = tol[1:].split("/-")
        tp, tm = float(a), -float(b)
    elif tol.startswith("+"):
        if ocr:                                    # lone "+t": almost always a misread ±
            tp, tm = float(tol[1:]), -float(tol[1:]); fixes.append("+→±")
        else:
            tp, tm = float(tol[1:]), 0.0

    if kind == "linear" and nominal == int(nominal) and nominal < 1 and not tol:
        return None
    return Dimension(kind, nominal, tp, tm, count, float(g["pitch"]) if g["pitch"] else None,
                     suffix, text, conf, "explicit" if tp is not None else "none", fixes)


def _fix_lost_diameter(dims: list[Dimension]):
    """'2X 812.0 THRU' is usually '2X Ø12.0 THRU' with Ø misread as 8 (or 0/9).
    Only strip the digit when the literal value is implausible for the part."""
    extent = max([d.nominal for d in dims if d.kind == "linear"] or [0])
    for d in dims:
        if d.kind != "diameter" or "inferred Ø from hole callout" not in d.corrections:
            continue
        s = f"{d.nominal:g}"
        if len(s) > 2 and s[0] in "089" and s[1].isdigit():
            alt = float(s[1:])
            if s[0] == "0" or (extent and d.nominal > 0.5 * extent):
                d.nominal = alt
                d.corrections.append(f"leading '{s[0]}' read as Ø")


# ----------------------------------------------------------------- layout bits

def _is_label(text: str) -> str | None:
    t = re.sub(r"[^A-Z/ ]", "", text.upper()).strip()
    best, score = None, 0.0
    for key, labels in TITLE_LABELS.items():
        for lab in labels:
            r = SequenceMatcher(None, t, lab).ratio()
            if r > score:
                best, score = key, r
    return best if score >= 0.85 else None


def _title_block(phrases: list[Phrase]):
    labels = [(p, _is_label(p.text)) for p in phrases]
    labels = [(p, k) for p, k in labels if k and p.h < 9.5]   # labels are small text
    values, confs, used = {}, {}, set()
    for lab, key in sorted(labels, key=lambda x: (x[0].y0, x[0].x0)):
        if key in values:
            continue
        best, bdy = None, 1e9
        for p in phrases:
            if p is lab or id(p) in used or _is_label(p.text):
                continue
            dy = p.y0 - lab.y1
            if -2 <= dy <= 28 and lab.x0 - 8 <= p.x0 <= lab.x0 + 45 and dy < bdy:
                best, bdy = p, dy
        if best is not None:
            used.add(id(best))
            val = best.text.strip().strip("|'\" ").strip()
            values[key], confs[key] = val, round(best.conf, 1)
    boxes = [p for p, _ in labels] + [p for p in phrases if id(p) in used]
    return values, confs, boxes


def _general_tolerance(phrases: list[Phrase]):
    head = next((p for p in phrases if "GENERAL TOL" in p.text.upper()), None)
    if head is None:
        return {}, []
    lines = [p for p in phrases if p is not head and head.x0 - 10 <= p.x0 <= head.x0 + 60
             and 0 < p.y0 - head.y1 <= 120]
    gt: dict = {"raw": []}
    for p in sorted(lines, key=lambda p: p.y0):
        t, _ = normalise(p.text, p.source != "vector")
        t = t.replace("+", "±") if "±" not in t and re.search(r"X\.X|ANGLE", t.upper()) else t
        gt["raw"].append(t)
        m = re.match(rf"X\.(X+)\s*±\s*({NUM})", t.upper())
        if m:
            gt.setdefault("by_decimals", {})[len(m.group(1))] = float(m.group(2))
        m = re.match(rf"ANGLES?\s*±\s*({NUM})", t.upper())
        if m:
            gt["angle"] = float(m.group(1))
        m = re.search(r"ISO\s*2768\s*-?\s*([fmcv])", t, re.I)
        if m:
            gt["iso2768"] = m.group(1).lower()
    return gt, [head] + lines


ISO2768 = {  # ISO 2768-1 linear tolerances (± mm) by nominal size range
    "f": [(3, 0.05), (6, 0.05), (30, 0.1), (120, 0.15), (400, 0.2), (1000, 0.3)],
    "m": [(3, 0.1), (6, 0.1), (30, 0.2), (120, 0.3), (400, 0.5), (1000, 0.8)],
    "c": [(3, 0.2), (6, 0.3), (30, 0.5), (120, 0.8), (400, 1.2), (1000, 2.0)],
}


def _decimals(raw: str) -> int:
    m = re.search(r"\d+\.(\d+)", raw)
    return len(m.group(1)) if m else 0


def apply_general_tolerance(dims: list[Dimension], gt: dict):
    for d in dims:
        if d.tol_plus is not None or d.kind == "thread":
            continue
        t = None
        if d.kind == "angle":
            t = gt.get("angle")
        elif "by_decimals" in gt:
            table, dec = gt["by_decimals"], _decimals(d.raw)
            # fewer decimals than any row -> coarsest row; more -> finest row
            t = table.get(dec) or table[min(table)] if dec < min(table) else table.get(dec, table[max(table)])
        elif "iso2768" in gt and gt["iso2768"] in ISO2768:
            for upto, tol in ISO2768[gt["iso2768"]]:
                if d.nominal <= upto:
                    t = tol
                    break
        if t is not None:
            d.tol_plus, d.tol_minus, d.tol_source = t, -t, "general"


def _notes(phrases: list[Phrase]):
    head = next((p for p in phrases if p.text.upper().replace(" ", "").startswith("NOTE")), None)
    if head is None:
        return [], []
    lines = [p for p in phrases if p is not head and -10 <= p.x0 - head.x0 <= 40 and 0 < p.y0 - head.y1 <= 220]
    notes = []
    for p in sorted(lines, key=lambda p: p.y0):
        t = re.sub(r"^\s*\d+\s*[.)]\s*", "", p.text).strip()
        if len(t) > 3:
            notes.append(t)
    return notes, [head] + lines


TOL_ONLY = re.compile(rf"^(±\s*{NUM}°?|\+\s*{NUM}\s*/\s*-\s*{NUM}|TYP|THRU)$")


def _attach_tolerances(ph: list[Phrase], ex: Extraction):
    """A callout like '2X Ø20.00 +0.025/-0' is sometimes read as two phrases.
    Attach a tolerance-only (or TYP/THRU) fragment to the dimension on its left."""
    by_raw = {}
    for d in ex.dimensions:
        by_raw.setdefault(d.raw, d)
    for frag in [p for p in ph if p.text in ex.unparsed]:
        t, _ = normalise(frag.text, frag.source != "vector")
        if not TOL_ONLY.match(t):
            continue
        best, bgap = None, 1e9
        for p in ph:
            d = by_raw.get(p.text)
            if d is None or p.vertical != frag.vertical:
                continue
            gap = frag.x0 - p.x1
            if -2 <= gap <= 3 * max(p.h, 6) and abs(p.cy - frag.cy) < 0.6 * max(p.h, 6) and gap < bgap:
                best, bgap = (p, d), gap
        if best is None:
            continue
        p, d = best
        nd = parse_dimension(p.text + " " + frag.text, min(p.conf, frag.conf), True)
        if nd and nd.nominal == d.nominal:
            nd.corrections.append("joined tolerance fragment")
            ex.dimensions[ex.dimensions.index(d)] = nd
            ex.unparsed.remove(frag.text)


def _join_fragments(ph: list[Phrase], ex: Extraction, skip: set, bx0: float, by0: float):
    """OCR sometimes splits one callout into two phrases ("M4x0." + ".7-6H").
    Try joining unparsed neighbours on the same line and keep the join if it parses."""
    pool = [p for p in ph if p.text in ex.unparsed and id(p) not in skip]
    for a in pool:
        for b in pool:
            if a is b or a.text not in ex.unparsed or b.text not in ex.unparsed:
                continue
            gap = b.x0 - a.x1
            if a.vertical == b.vertical and -2 <= gap <= max(a.h, 6) and abs(a.cy - b.cy) < 0.6 * max(a.h, 6):
                joined = (a.text + b.text).replace("..", ".")
                d = parse_dimension(joined, min(a.conf, b.conf), True)
                if d:
                    d.corrections.append("joined split fragments")
                    ex.dimensions.append(d)
                    ex.unparsed.remove(a.text); ex.unparsed.remove(b.text)


# --------------------------------------------------------------------- public

def extract(page: Page) -> Extraction:
    ph = page.phrases
    ex = Extraction(route=page.route)
    ex.title_block, ex.title_block_conf, tb_boxes = _title_block(ph)
    ex.general_tolerance, gt_boxes = _general_tolerance(ph)
    ex.notes, note_boxes = _notes(ph)

    # The drawing field is everything not in the title block, tolerance box or notes.
    if tb_boxes:
        bx0 = min(p.x0 for p in tb_boxes + gt_boxes) - 5
        by0 = min(p.y0 for p in tb_boxes + gt_boxes) - 5
    else:
        bx0 = by0 = 1e9
    skip = {id(p) for p in tb_boxes + gt_boxes + note_boxes}

    for p in ph:
        if id(p) in skip or (p.x0 >= bx0 and p.y0 >= by0):
            continue
        ocr = p.source != "vector"
        t, _ = normalise(p.text, ocr)
        m = re.match(rf"^R\s*a\s*({NUM})$", t, re.I)
        if m:
            ex.surface_finish_ra.append(float(m.group(1)))
            continue
        d = parse_dimension(p.text, p.conf, ocr)
        if d:
            ex.dimensions.append(d)
        elif len(t) > 1:
            ex.unparsed.append(p.text)

    _join_fragments(ph, ex, skip, bx0, by0)
    _attach_tolerances(ph, ex)
    _fix_lost_diameter(ex.dimensions)
    apply_general_tolerance(ex.dimensions, ex.general_tolerance)
    return ex
