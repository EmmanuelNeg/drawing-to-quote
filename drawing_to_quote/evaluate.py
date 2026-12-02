"""Score extraction against ground truth.

    python -m drawing_to_quote.evaluate data/synthetic --route both

Dimensions are matched as a multiset on (kind, nominal, explicit tolerance, count,
pitch). A dimension only counts as correct if every one of those is right, because
a wrong tolerance is as bad as a missed feature when quoting.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from . import ingest, parse

TB_FIELDS = ["title", "customer", "part_no", "dwg_no", "rev", "material", "finish", "scale", "units", "date"]


def _key(kind, nominal, tp, tm, count, pitch):
    r = lambda v: None if v is None else round(float(v), 4)
    return (kind, r(nominal), r(tp), r(tm), int(count or 1), r(pitch))


def score_one(ex: parse.Extraction, truth: dict) -> dict:
    gold = Counter(_key(d["kind"], d["nominal"], d["tol_plus"], d["tol_minus"], d["count"], d["pitch"])
                   for d in truth["dimensions"])
    pred = Counter(_key(d.kind, d.nominal, d.tol_plus if d.tol_source == "explicit" else None,
                        d.tol_minus if d.tol_source == "explicit" else None, d.count, d.pitch)
                   for d in ex.dimensions)
    tp = sum((gold & pred).values())
    gold_nom = Counter((k[0], k[1]) for k in gold.elements())
    pred_nom = Counter((k[0], k[1]) for k in pred.elements())
    tp_nom = sum((gold_nom & pred_nom).values())

    tb_ok = {f: ex.title_block.get(f, "").upper() == str(truth["title_block"][f]).upper() for f in TB_FIELDS}
    notes_hit = sum(any(SequenceMatcher(None, n.upper(), g.upper()).ratio() > 0.9 for n in ex.notes)
                    for g in truth["notes"])
    ra_ok = sorted(ex.surface_finish_ra) == sorted(truth["surface_finish_ra"])
    return dict(dim_tp=tp, dim_pred=sum(pred.values()), dim_gold=sum(gold.values()), dim_tp_nominal=tp_nom,
                tb_ok=tb_ok, notes_hit=notes_hit, notes_gold=len(truth["notes"]), ra_ok=ra_ok)


def summarise(rows: list[dict]) -> dict:
    tp = sum(r["dim_tp"] for r in rows); p = sum(r["dim_pred"] for r in rows); g = sum(r["dim_gold"] for r in rows)
    prec = tp / p if p else 0.0; rec = tp / g if g else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = dict(drawings=len(rows), dim_precision=prec, dim_recall=rec, dim_f1=f1,
               dim_recall_nominal=sum(r["dim_tp_nominal"] for r in rows) / g if g else 0.0,
               notes_recall=sum(r["notes_hit"] for r in rows) / max(1, sum(r["notes_gold"] for r in rows)),
               ra_accuracy=sum(r["ra_ok"] for r in rows) / len(rows))
    out["title_block_accuracy"] = {f: sum(r["tb_ok"][f] for r in rows) / len(rows) for f in TB_FIELDS}
    out["title_block_mean"] = sum(out["title_block_accuracy"].values()) / len(TB_FIELDS)
    return out


def run(folder: Path, route: str, limit: int | None = None, verbose: bool = False) -> dict:
    truths = sorted(folder.glob("drawing_*.json"))[:limit]
    rows, secs = [], []
    for tf in truths:
        truth = json.loads(tf.read_text())
        src = tf.with_suffix(".pdf") if route == "vector" else tf.with_name(tf.stem + "_scan.png")
        t0 = time.time()
        ex = parse.extract(ingest.load(src))
        secs.append(time.time() - t0)
        r = score_one(ex, truth)
        rows.append(r)
        if verbose:
            print(f"{tf.stem}: dims {r['dim_tp']}/{r['dim_gold']} (pred {r['dim_pred']})  "
                  f"tb {sum(r['tb_ok'].values())}/{len(TB_FIELDS)}  notes {r['notes_hit']}/{r['notes_gold']}")
    s = summarise(rows)
    s["route"] = route
    s["seconds_per_drawing"] = sum(secs) / len(secs)
    return s


def to_markdown(results: list[dict]) -> str:
    head = "| Metric | " + " | ".join(r["route"] for r in results) + " |\n|---|" + "---|" * len(results) + "\n"
    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(r) for r in results) + " |\n"
    pct = lambda k: (lambda r: f"{100 * r[k]:.1f}%")
    s = head
    s += row("Drawings", lambda r: str(r["drawings"]))
    s += row("Dimension precision (exact incl. tolerance)", pct("dim_precision"))
    s += row("Dimension recall (exact incl. tolerance)", pct("dim_recall"))
    s += row("Dimension F1", pct("dim_f1"))
    s += row("Dimension recall (kind + nominal only)", pct("dim_recall_nominal"))
    s += row("Title-block fields correct (mean of 10)", pct("title_block_mean"))
    s += row("Notes recovered", pct("notes_recall"))
    s += row("Surface finish correct", pct("ra_accuracy"))
    s += row("Seconds per drawing", lambda r: f"{r['seconds_per_drawing']:.1f}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--route", choices=["vector", "scan", "both"], default="both")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", help="write results JSON and markdown here (prefix)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    routes = ["vector", "scan"] if a.route == "both" else [a.route]
    results = [run(Path(a.folder), r, a.limit, a.verbose) for r in routes]
    md = to_markdown(results)
    print(md)
    if a.out:
        Path(a.out + ".json").write_text(json.dumps(results, indent=2))
        Path(a.out + ".md").write_text(md)


if __name__ == "__main__":
    main()
