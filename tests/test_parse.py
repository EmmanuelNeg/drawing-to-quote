import pytest

from drawing_to_quote import parse, quote
from drawing_to_quote.ingest import Page, Phrase


@pytest.mark.parametrize("text,kind,nom,tp,tm,count,pitch", [
    ("25.00 ±0.05", "linear", 25.0, 0.05, -0.05, 1, None),
    ("138.35 +0.2/-0.1", "linear", 138.35, 0.2, -0.1, 1, None),
    ("213.3 +0/-0.1", "linear", 213.3, 0.0, -0.1, 1, None),
    ("4X Ø6.6 THRU", "diameter", 6.6, None, None, 4, None),
    ("2X Ø12.000 +0.018/-0", "diameter", 12.0, 0.018, 0.0, 2, None),
    ("M8x1.25-6H", "thread", 8.0, None, None, 1, 1.25),
    ("2X M6x1-6H", "thread", 6.0, None, None, 2, 1.0),
    ("R5 TYP", "radius", 5.0, None, None, 1, None),
    ("45° ±0.5°", "angle", 45.0, 0.5, -0.5, 1, None),
])
def test_dimension_formats(text, kind, nom, tp, tm, count, pitch):
    d = parse.parse_dimension(text)
    assert d is not None
    assert (d.kind, d.nominal, d.tol_plus, d.tol_minus, d.count, d.pitch) == (kind, nom, tp, tm, count, pitch)


@pytest.mark.parametrize("text", ["1. HEAT TREAT TO AMS 2770", "PART NO", "Ra 1.6", "01/07/2026", "MATERIAL"])
def test_non_dimensions_rejected(text):
    assert parse.parse_dimension(text) is None


@pytest.mark.parametrize("ocr_text,expected", [
    ("6X @10.00 +0.025/-0", (6, "diameter", 10.0, 0.025)),     # Ø read as @
    ("2X ©12.0 THRU", (2, "diameter", 12.0, None)),            # Ø read as ©
    ("58.42 £0.1", (1, "linear", 58.42, 0.1)),                 # ± read as £
    ("1 49.24 +0.05", (1, "linear", 149.24, 0.05)),            # split number, ± read as +
    ("ee 2X @20.00 +0.025/-0", (2, "diameter", 20.0, 0.025)),  # leader line read as letters
])
def test_ocr_corrections(ocr_text, expected):
    d = parse.parse_dimension(ocr_text, ocr=True)
    assert d is not None and d.corrections
    assert (d.count, d.kind, d.nominal, d.tol_plus) == expected


def test_lost_diameter_symbol_only_stripped_when_implausible():
    dims = [parse.parse_dimension(t, ocr=True) for t in ["160.0", "2X 812.0 THRU", "2X 85.0 THRU"]]
    parse._fix_lost_diameter(dims)
    assert dims[1].nominal == 12.0          # 812 mm hole on a 160 mm part: Ø misread as 8
    assert dims[2].nominal == 85.0          # 85 mm is plausible, leave it


def test_general_tolerance_by_decimals():
    dims = [parse.parse_dimension(t) for t in ["12.5", "40.25", "R1", "30° "]]
    dims = [d for d in dims if d]
    parse.apply_general_tolerance(dims, {"by_decimals": {1: 0.1, 2: 0.05}, "angle": 0.5})
    assert [d.tol_plus for d in dims] == [0.1, 0.05, 0.1, 0.5]
    assert all(d.tol_source == "general" for d in dims)


def test_iso2768_medium():
    dims = [parse.parse_dimension("50")]
    parse.apply_general_tolerance(dims, {"iso2768": "m"})
    assert dims[0].tol_plus == 0.3


def _page(items):
    return Page(1000, 800, [Phrase(t, x, y, x + 8 * len(t), y + h) for t, x, y, h in items], "vector")


def test_title_block_reads_value_under_label():
    page = _page([
        ("MATERIAL", 600, 700, 6), ("Ti-6Al-4V", 603, 712, 9),
        ("REV", 800, 700, 6), ("C", 803, 712, 9),
        ("25.4 ±0.1", 200, 200, 11),
    ])
    ex = parse.extract(page)
    assert ex.title_block == {"material": "Ti-6Al-4V", "rev": "C"}
    assert len(ex.dimensions) == 1


def test_quote_flags_tight_tolerance_and_special_processes():
    page = _page([
        ("MATERIAL", 600, 700, 6), ("INCONEL 718", 603, 712, 9),
        ("Ø8.000 +0.015/-0", 200, 200, 11), ("M6x1-6H", 200, 250, 11),
        ("NOTES:", 40, 600, 10), ("1. HEAT TREAT TO AMS 2770", 44, 616, 9),
        ("2. FIRST ARTICLE INSPECTION TO AS9102 REQUIRED", 44, 632, 9),
    ])
    q = quote.build(parse.extract(page))
    assert q["material"]["machinability"] == "very difficult"
    assert q["tolerances"]["tightest_band_mm"] == 0.015
    assert "Grinding" in q["tolerances"]["process_implication"]
    assert "Heat treatment" in q["special_processes"]
    assert "First article inspection (AS9102)" in q["quality_requirements"]
    assert any("revision" in x for x in q["questions_for_customer"])
    assert any("thread gauges" in x for x in q["inspection"])


def test_finish_material_mismatch_is_queried():
    assert quote.finish_mismatch("Aluminium alloy", "PASSIVATE AMS 2700")
    assert quote.finish_mismatch("Alloy steel", "ANODISE MIL-A-8625 TYPE II")
    assert quote.finish_mismatch("Aluminium alloy", "ANODISE MIL-A-8625 TYPE II") is None
    assert quote.finish_mismatch("Precipitation-hardening stainless steel", "PASSIVATE AMS 2700") is None


@pytest.mark.parametrize("ocr_text,expected", [
    ("6X G20.00 +0.05/-0", ("diameter", 20.0, 0.05)),
    ("80° 40.5°", ("angle", 80.0, 0.5)),
    ("M12x1,.75-6H", ("thread", 12.0, None)),
])
def test_more_ocr_repairs(ocr_text, expected):
    d = parse.parse_dimension(ocr_text, ocr=True)
    assert d is not None and (d.kind, d.nominal, d.tol_plus) == expected


def test_tolerance_fragment_attached_to_callout():
    page = Page(1000, 800, [Phrase("2X Ø20.00", 600, 200, 660, 211, 90, source="ocr"),
                            Phrase("+0.025/-0", 664, 200, 720, 211, 90, source="ocr")], "ocr")
    ex = parse.extract(page)
    assert len(ex.dimensions) == 1
    d = ex.dimensions[0]
    assert (d.count, d.kind, d.nominal, d.tol_plus, d.tol_minus) == (2, "diameter", 20.0, 0.025, 0.0)
