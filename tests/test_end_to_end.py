"""Generate one drawing, read it back through the vector route, and compare to truth."""
import random
import sys
from pathlib import Path

from drawing_to_quote import evaluate, ingest, parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth"))
import generate  # noqa: E402


def test_vector_pdf_round_trip(tmp_path):
    truth = generate.make_drawing(0, random.Random(123), tmp_path)
    ex = parse.extract(ingest.load(tmp_path / "drawing_000.pdf"))
    r = evaluate.score_one(ex, truth)
    assert r["dim_tp"] == r["dim_gold"] == r["dim_pred"]
    assert all(r["tb_ok"].values())
    assert r["notes_hit"] == r["notes_gold"]
