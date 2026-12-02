"""Turn an extraction into a technical quote checklist.

The rules are deliberately simple and readable so an estimator can audit them.
They do not produce a price: they surface the cost drivers, special processes,
inspection needs and questions to raise with the customer before quoting.
Thresholds are typical shop-floor rules of thumb and should be tuned to the
capability of the machines and suppliers actually used.
"""
from __future__ import annotations

import re

from .parse import Extraction

MATERIALS = [  # (pattern, family, machinability)
    (r"INCONEL|\b718\b|\b625\b|NIMONIC|WASPALOY|HASTELLOY", "Nickel superalloy", "very difficult"),
    (r"TI-?6AL|TITANIUM|\bTI\b|\bCP TI", "Titanium alloy", "difficult"),
    (r"17-4|15-5|13-8|\bPH\b", "Precipitation-hardening stainless steel", "moderate"),
    (r"\b31[06]L?\b|\b30[34]\b|AISI 3", "Austenitic stainless steel", "moderate"),
    (r"4340|4130|S99|S155|EN24|EN19", "Alloy steel", "moderate"),
    (r"^AL\b|ALUMIN|\b(2014|2024|6061|6082|7050|7075)\b", "Aluminium alloy", "easy"),
]

SPECIAL_PROCESSES = {
    "Heat treatment": [r"HEAT TREAT", r"AMS\s*27(70|59)", r"SOLUTION TREAT"],
    "Anodising": [r"ANODI[SZ]", r"MIL-A-8625", r"AMS\s*2471"],
    "Plating": [r"PLAT(E|ING)", r"QQ-P-416", r"CADMIUM", r"ELECTROLESS NICKEL"],
    "Passivation": [r"PASSIVAT", r"AMS\s*2700"],
    "Chemical conversion coating": [r"CHROMATE", r"MIL-DTL-5541", r"ALODINE"],
    "Shot peening": [r"SHOT PEEN", r"AMS\s*2430"],
    "Penetrant inspection (NDT)": [r"PENETRANT", r"E\s*1417", r"\bFPI\b"],
    "Magnetic particle inspection (NDT)": [r"MAGNETIC PARTICLE", r"E\s*1444", r"\bMPI\b"],
}
QUALITY = {
    "First article inspection (AS9102)": [r"FIRST ARTICLE", r"AS\s*9102", r"\bFAI\b"],
    "Material certificates": [r"MATERIAL CERT", r"MILL CERT"],
    "Certificate of conformity": [r"CERTIFICATE OF CONFORMITY", r"\bC\s*OF\s*C\b"],
    "Part marking": [r"PART MARK", r"\bMARK WITH\b"],
    "Deburr / edge break": [r"SHARP EDGES", r"BURRS?", r"DEBURR"],
}


def _match(text: str, table: dict) -> list[str]:
    t = text.upper()
    return [name for name, pats in table.items() if any(re.search(p, t) for p in pats)]


def tolerance_route(band: float) -> str:
    if band <= 0.02:
        return "Grinding, reaming or honing likely; CMM or air-gauge inspection"
    if band <= 0.05:
        return "Precision CNC finishing pass; CMM or bore-gauge inspection"
    if band <= 0.1:
        return "Standard CNC machining with in-process checks"
    return "Standard machining"


def finish_route(ra: float) -> str:
    if ra <= 0.4:
        return "Lapping, polishing or fine grinding"
    if ra <= 0.8:
        return "Grinding or fine finishing pass"
    if ra <= 1.6:
        return "Fine machining"
    return "Standard machining"


def build(ex: Extraction, review_conf: float = 80.0) -> dict:
    tb = ex.title_block
    dims = ex.dimensions

    material = tb.get("material", "")
    fam = next(((f, m) for p, f, m in MATERIALS if re.search(p, material.upper())), None)

    text_for_rules = " ".join(ex.notes + [tb.get("finish", "")])
    processes = _match(text_for_rules, SPECIAL_PROCESSES)
    quality = _match(" ".join(ex.notes), QUALITY)

    toleranced = [d for d in dims if d.band is not None]
    tight = sorted([d for d in toleranced if d.band <= 0.05], key=lambda d: d.band)
    tightest = min(toleranced, key=lambda d: d.band) if toleranced else None
    holes = sum(d.count for d in dims if d.kind == "diameter")
    threads = [d for d in dims if d.kind == "thread"]

    # Features that drive machining time, for a quick relative complexity read.
    score = len(dims) + 2 * len(tight) + 1.5 * len(threads) + 0.5 * holes + 3 * len(processes)
    score += {"easy": 0, "moderate": 3, "difficult": 6, "very difficult": 9}.get(fam[1] if fam else "", 0)
    level = "High" if score >= 30 else "Medium" if score >= 18 else "Low"

    questions = ["Confirm order quantity, batch sizes and required delivery date."]
    for key, label in [("material", "material specification"), ("rev", "drawing revision"),
                       ("part_no", "part number")]:
        if not tb.get(key):
            questions.append(f"No {label} found on the drawing: request it before quoting.")
    if not ex.general_tolerance.get("by_decimals") and not ex.general_tolerance.get("iso2768"):
        questions.append("No general tolerance block found: confirm the default tolerance for untoleranced dimensions.")
    if not tb.get("units"):
        questions.append("Units not stated: confirm whether dimensions are mm or inches.")
    if fam is None and material:
        questions.append(f"Material '{material}' not recognised: confirm grade, condition and specification.")
    if any(p in processes for p in ["Heat treatment", "Plating", "Anodising", "Shot peening",
                                    "Penetrant inspection (NDT)", "Magnetic particle inspection (NDT)"]):
        questions.append("Special processes are called up: confirm whether customer-approved (e.g. Nadcap) suppliers are mandated.")
    mismatch = finish_mismatch(fam[0] if fam else None, tb.get("finish", ""))
    if mismatch:
        questions.append(mismatch)
    untol = [d for d in dims if d.tol_source == "none" and d.kind not in ("thread",)]
    if untol:
        questions.append(f"{len(untol)} dimension(s) have no explicit or general tolerance: confirm intent.")

    review = []
    for d in dims:
        if d.conf < review_conf or d.corrections:
            why = ", ".join(d.corrections) or f"OCR confidence {d.conf:.0f}%"
            review.append(f"Dimension '{d.raw}' read as {describe(d)} ({why})")
    for k, c in ex.title_block_conf.items():
        if c < review_conf:
            review.append(f"Title block {k} '{tb.get(k)}' (OCR confidence {c:.0f}%)")
    if ex.route == "ocr":
        review.append("Drawing was read by OCR: check all values against the drawing before releasing the quote.")

    return {
        "part": {k: tb.get(k) for k in ("title", "part_no", "dwg_no", "rev", "customer")},
        "material": {"spec": material or None, "family": fam[0] if fam else None,
                     "machinability": fam[1] if fam else None},
        "finish": tb.get("finish"),
        "features": {
            "dimensions": len(dims),
            "holes": holes,
            "threads": [describe(d) for d in threads],
            "radii": sum(1 for d in dims if d.kind == "radius"),
            "surface_finish_ra": ex.surface_finish_ra,
        },
        "tolerances": {
            "tightest": describe(tightest) if tightest else None,
            "tightest_band_mm": tightest.band if tightest else None,
            "tight_count": len(tight),
            "process_implication": tolerance_route(tightest.band) if tightest else None,
            "tight_features": [describe(d) for d in tight],
        },
        "surface_finish_implication": finish_route(min(ex.surface_finish_ra)) if ex.surface_finish_ra else None,
        "special_processes": processes,
        "quality_requirements": quality,
        "inspection": _inspection(tight, threads, quality),
        "complexity": {"score": round(score, 1), "level": level},
        "questions_for_customer": questions,
        "needs_review": review,
    }


# Finishes that are specific to a material family. A call-up outside its family is
# usually a drawing error (copied title block, wrong template) and must be queried.
FINISH_FAMILIES = [
    (r"ANODI[SZ]|MIL-A-8625|CHROMATE|MIL-DTL-5541|ALODINE", {"Aluminium alloy"}, "anodising/chromate conversion is for aluminium"),
    (r"PASSIVAT|AMS\s*2700", {"Precipitation-hardening stainless steel", "Austenitic stainless steel",
                               "Titanium alloy", "Nickel superalloy"}, "passivation is for stainless and corrosion-resistant alloys"),
    (r"CADMIUM", {"Alloy steel", "Precipitation-hardening stainless steel"}, "cadmium plating is normally specified on steels"),
]


def finish_mismatch(family: str | None, finish: str) -> str | None:
    if not family or not finish:
        return None
    for pat, ok, why in FINISH_FAMILIES:
        if re.search(pat, finish.upper()) and family not in ok:
            return f"Finish '{finish}' does not suit {family.lower()} ({why}): confirm the correct finish."
    return None


def _inspection(tight, threads, quality) -> list[str]:
    out = []
    if tight:
        out.append(f"CMM programme for {len(tight)} tight-tolerance feature(s)")
    if threads:
        out.append("Go/no-go thread gauges: " + ", ".join(sorted({f'M{d.nominal:g}x{d.pitch:g}' for d in threads if d.pitch})))
    if "First article inspection (AS9102)" in quality:
        out.append("AS9102 first article inspection report (balloon drawing, forms 1-3)")
    return out


def describe(d) -> str:
    if d is None:
        return ""
    sym = {"diameter": "Ø", "radius": "R", "thread": "M"}.get(d.kind, "")
    s = f"{d.count}X " if d.count > 1 else ""
    s += f"{sym}{d.nominal:g}"
    if d.kind == "thread" and d.pitch:
        s += f"x{d.pitch:g}"
    if d.kind == "angle":
        s += "°"
    if d.tol_plus is not None:
        if d.tol_plus == -d.tol_minus:
            s += f" ±{d.tol_plus:g}"
        else:
            s += f" +{d.tol_plus:g}/{d.tol_minus:g}"
        if d.tol_source == "general":
            s += " (general)"
    return s
