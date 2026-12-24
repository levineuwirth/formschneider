"""The cut against outlines whose truth is known: EB Garamond Initials, and
the set levineuwirth.org already holds of it."""

import os
import re
import sys
from pathlib import Path as File

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(File(__file__).resolve().parent.parent / "lib"))
from finish import FINISH, NoOutlines, Traced, crop_to_ink, fidelity, reference, threshold, traced
from fonts import EBGI
from glyph import glyph
from initial import initial_svg, measure
from paths import fmt, parse
from prepare import otsu
from raster import bare_svg, ink, iou, rasterize
from simplify import simplify
from potrace import trace

SET = File(os.environ.get(
    "FORMSCHNEIDER_SITE_SET",
    File.home() / "Repos/personal/levineuwirth.org/static/initials/eb-garamond"))

needs_font = pytest.mark.skipif(not File(EBGI).exists(), reason="no EB Garamond Initials: run bin/fonts")


def test_potrace_relative_data_reads_absolute():
    # c's points are all relative to the segment's start; m after z to the subpath's
    p = parse("M10 20c1 1 2 2 3 3l5 0zm1 1l1 0z")
    assert fmt(p) == "M10,20C11,21 12,22 13,23L18,23ZM11,21L12,21Z"


@needs_font
@pytest.mark.skipif(not SET.is_dir(), reason="levineuwirth.org's set not found")
@pytest.mark.parametrize("c", "ADFGLNOQTX")
def test_font_outlines_are_the_sites(c):
    site = (SET / f"{c}.svg").read_text()
    d = re.search(r'class="initial-ink"[^>]*d="([^"]+)"', site).group(1)
    path, (w, h) = glyph(EBGI, c)
    assert fmt(path) == d
    assert f'viewBox="0 0 {w} {h}"' in site
    assert fmt(parse(d)) == d


def own(svg: str) -> str:
    """An initial without what is each set's own: its credit, and the moment
    each cut is drawn in (--t)."""
    return re.sub(r"--t:[0-9.]+s", "--t:", re.sub(r"<!--.*?-->", "", svg))


@needs_font
@pytest.mark.skipif(not SET.is_dir(), reason="levineuwirth.org's set not found")
@pytest.mark.parametrize("c", "ADFGLNOQTX")
def test_an_initial_is_written_as_the_site_holds_it(c):
    # The whole file, not only its outlines: the layers, their classes and
    # attributes, the cuts in order, the gradient; so a change to the
    # site's format fails here as well as there.
    path, box = glyph(EBGI, c)
    assert own(initial_svg(path, box, "credit")) == own((SET / f"{c}.svg").read_text())


def test_a_credit_cannot_close_its_comment():
    svg = initial_svg(parse("M0 0l10 0l0 10z"), (10, 10), "pages 3--5 --> <path/>")
    assert svg.count("-->") == 1 and "pages 3–5 –> <path/> -->" in svg


def test_ink_is_said_in_one_place_and_in_two_senses():
    gray = Image.fromarray(np.array([[0, 100, 127, 128, 255]], np.uint8))
    assert ink(gray).tolist() == [[True, True, True, False, False]]              # darker than half
    assert ink(gray, 100 / 255).tolist() == [[True, False, False, False, False]]  # the cut's: below the level
    assert ink(gray, 100 / 255, inclusive=True).tolist() == [[True, True, False, False, False]]   # Otsu's class
    # a picture of two grays: Otsu's level is the darker, so the class is the
    # ink and nothing lies strictly below it
    two = Image.new("L", (64, 64), 255)
    two.paste(0, (16, 16, 48, 48))
    assert otsu(two) == 0
    assert ink(two, otsu(two), inclusive=True).sum() == 32 * 32 and not ink(two, otsu(two)).any()
    assert crop_to_ink(two).size == (32, 32)
    assert np.asarray(threshold(two)).min() == 255


def test_a_picture_the_cut_finds_no_ink_in_is_refused_and_not_cut_to_nothing():
    # at the working width nothing is resampled, so two grays stay two; the
    # cut of it was an empty path, 0.00 of the budget
    two = Image.new("L", (FINISH["width"], FINISH["width"]), 255)
    two.paste(0, (512, 512, 1536, 1536))
    with pytest.raises(NoOutlines):
        traced(two)
    with pytest.raises(NoOutlines):
        traced(Image.new("L", (256, 256), 255))
    soft = two.resize((1024, 1024), Image.Resampling.LANCZOS)      # resampled, it has grays between
    assert len(traced(soft).raw) == 1


@needs_font
def test_a_cut_at_a_tolerance_is_one_file_whoever_asks():
    path, box = glyph(EBGI, "F")
    cut = traced(rasterize(bare_svg(path, box), 1024))
    assert cut.at(0) is cut.raw and cut.at(3) is cut.at(3)                # each refit made once
    assert fmt(cut.at(3)) == fmt(simplify(cut.raw, 3))
    got, svg, cost = cut.written(3, "credit")
    assert got is cut.at(3) and svg == initial_svg(got, cut.box, "credit") and cost == measure(got, svg)
    fit, t = cut.fitted(budget=cost["path_bytes"])
    assert t <= 3 and len(fmt(fit)) <= cost["path_bytes"]
    again = Traced(cut.raw, cut.box)
    assert again.written(3, "credit")[1] == svg
    f = fidelity(reference(rasterize(bare_svg(path, box), 1024)), got, cut.box)
    assert set(f) == {"strays", "lost", "iou"} and f["iou"] > 0.9 and max(f["strays"], f["lost"]) < 10


@needs_font
def test_trace_recovers_a_drawn_initial():
    path, box = glyph(EBGI, "O")
    ref = rasterize(bare_svg(path, box), 500)
    traced = trace(rasterize(bare_svg(path, box), 1024), box)
    assert iou(ref, rasterize(bare_svg(traced, box), 500)) > 0.97


@needs_font
@pytest.mark.skipif(not SET.is_dir(), reason="levineuwirth.org's set not found")
def test_cuts_are_drawn_in_over_the_sites_span():
    # The set keeps no rule for its moments; ours, by where each cut starts,
    # stays within 0.07 s of its every one (lib/initial.py says so too).
    for c in "ADFGLNOQTX":
        path, box = glyph(EBGI, c)
        ours = re.findall(r"--t:([0-9.]+)s", initial_svg(path, box, "credit"))
        theirs = re.findall(r"--t:([0-9.]+)s", (SET / f"{c}.svg").read_text())
        assert len(ours) == len(theirs)
        assert max(abs(float(a) - float(b)) for a, b in zip(ours, theirs)) <= 0.07 + 1e-9, c
