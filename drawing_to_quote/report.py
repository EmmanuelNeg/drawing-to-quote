"""Render the extraction and quote checklist as Markdown for an estimator."""
from __future__ import annotations

from .parse import Extraction
from .quote import describe


def markdown(ex: Extraction, q: dict, source: str) -> str:
    p, m, f, t = q["part"], q["material"], q["features"], q["tolerances"]
    L = [f"# Quote checklist: {p.get('title') or 'Unknown part'}", ""]
    L.append(f"Source: `{source}` (read via {'text layer' if ex.route == 'vector' else 'OCR'})")
    L.append("")
    L.append("| Field | Value |\n|---|---|")
    for k, label in [("part_no", "Part no"), ("dwg_no", "Drawing no"), ("rev", "Revision"), ("customer", "Customer")]:
        L.append(f"| {label} | {p.get(k) or '**missing**'} |")
    L.append(f"| Material | {m['spec'] or '**missing**'}" + (f" ({m['family']}, {m['machinability']} to machine)" if m["family"] else "") + " |")
    L.append(f"| Finish | {q['finish'] or 'not stated'} |")
    L.append(f"| Complexity | {q['complexity']['level']} (score {q['complexity']['score']}) |")
    L.append("")

    L.append("## Features")
    L.append(f"- {f['dimensions']} dimensions, {f['holes']} holes, {f['radii']} radii")
    if f["threads"]:
        L.append(f"- Threads: {', '.join(f['threads'])}")
    if f["surface_finish_ra"]:
        L.append(f"- Surface finish: Ra {', '.join(f'{r:g}' for r in f['surface_finish_ra'])} µm → {q['surface_finish_implication']}")
    L.append("")

    L.append("## Tolerances")
    if t["tightest"]:
        L.append(f"- Tightest: **{t['tightest']}** (band {t['tightest_band_mm']:g} mm) → {t['process_implication']}")
        if t["tight_features"]:
            L.append(f"- {t['tight_count']} feature(s) at or below 0.05 mm band: {', '.join(t['tight_features'])}")
    else:
        L.append("- No tolerances found")
    L.append("")

    for title, items in [("Special processes", q["special_processes"]), ("Quality requirements", q["quality_requirements"]),
                         ("Inspection", q["inspection"]), ("Questions for the customer", q["questions_for_customer"]),
                         ("Check before releasing the quote", q["needs_review"])]:
        L.append(f"## {title}")
        L += [f"- {i}" for i in items] if items else ["- None"]
        L.append("")

    L.append("## All dimensions read")
    L.append("| # | Read as | Raw text | Tolerance from | Confidence |\n|---|---|---|---|---|")
    for i, d in enumerate(ex.dimensions, 1):
        raw = d.raw.replace("|", "\\|")
        L.append(f"| {i} | {describe(d)} | `{raw}` | {d.tol_source} | {d.conf:.0f}% |")
    if ex.notes:
        L.append("\n## Drawing notes")
        L += [f"{i}. {n}" for i, n in enumerate(ex.notes, 1)]
    return "\n".join(L) + "\n"
