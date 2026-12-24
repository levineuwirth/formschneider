"""The fixed finishing every picture gets, whichever model drew it, and what
it is measured by. The setting is the one the scans bench calls blind,
fixed there on woodcut scans before any generated picture was seen, so
no model's results choose their own finishing; the trial's comparison is
made at it.

The site's cut is fitted to the budget after (decided 2026-11-02, once the
pilot had been seen): the tightest tolerance on the ladder whose path data
fits, capped. Every route and model gets the same rule, and the tolerance
it took is reported beside the size, so the smoothing an initial needed
to fit stays visible. The author reviews each fitted cut against the
fixed one, and may take a tighter tolerance, over budget, when smoothing
damages the drawing.

A cut at a tolerance, written and measured, is made here and nowhere else
(Traced.written): finishing, the sweep and the scans bench all take it
from this module, so the same outlines at the same tolerance are the same
file whoever asks."""

import numpy as np
from PIL import Image

from initial import initial_svg, measure
from paths import Path, fmt
from prepare import Prep, box_for, otsu, prepare
from raster import bare_svg, deviation, edge, ink, iou, rasterize
from simplify import simplify
from potrace import Cut, trace

FINISH = dict(width=2048, median=3, speck=20, tolerance=2)
BUDGET = 17996  # EB Garamond Initials' F, the home page's: path data in bytes
EVAL = 1000     # px along the long side at which a cut is measured against its picture, here and in the benches
LADDER = (2, 3, 4, 5, 6, 8)  # the fit's tolerances, tightest (the fixed finishing's) first; 8 the cap
# An initial's height on the page in CSS px: three lines of 23 px Spectral at
# line height 1.65, 2 x 1.65 x 23 + 0.66 x 23 (the site's typography.css).
DISPLAY_PX = 91.08


class NoOutlines(ValueError):
    """The cut found no ink in a picture."""


def threshold(gray: Image.Image) -> Image.Image:
    """A prepared picture in two levels, its ink black: what a cut is measured against."""
    return Image.fromarray(np.where(ink(gray, otsu(gray)), 0, 255).astype(np.uint8))


def crop_to_ink(gray: Image.Image, least: float = 0.005) -> Image.Image:
    """The picture cut down to its ink, as EB Garamond Initials' boxes are
    their glyphs' bounds: a whole initial is drawn with whatever margin the
    model leaves (about 5% a side in the OpenAI pilot), which would otherwise
    sit inside its box. A row or column counts as ink when at least `least`
    of it is, so a stray speck does not hold the margin open."""
    g = gray.convert("L")
    a = ink(g, otsu(g), inclusive=True)   # Otsu's ink class is at or below its level
    rows, cols = np.flatnonzero(a.mean(1) >= least), np.flatnonzero(a.mean(0) >= least)
    if not len(rows) or not len(cols):
        return gray
    return gray.crop((int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1))


def refit(raw: Path, tolerance: float) -> Path:
    """Traced outlines with fewer curves, none further than `tolerance`
    units from where it was; at 0, as traced."""
    return simplify(raw, tolerance) if tolerance else raw


def fitted(raw: Path, budget: int = BUDGET, ladder: tuple = LADDER, at=None) -> tuple[Path, float]:
    """The traced outlines refit at the tightest tolerance on the ladder whose
    path data fits the budget, or at the cap when none does. `at` gives the
    refit at a tolerance, for a caller that keeps those it has made."""
    at = at or (lambda t: refit(raw, t))
    for t in ladder:
        path = at(t)
        if len(fmt(path)) <= budget:
            break
    return path, t


class Traced:
    """A picture's outlines as traced, in their box, and every refit of
    them, each made once."""

    def __init__(self, raw: Path, box: tuple[int, int]):
        self.raw, self.box, self._at = raw, box, {}

    def at(self, tolerance: float) -> Path:
        if tolerance not in self._at:
            self._at[tolerance] = refit(self.raw, tolerance)
        return self._at[tolerance]

    def fitted(self, budget: int = BUDGET, ladder: tuple = LADDER) -> tuple[Path, float]:
        return fitted(self.raw, budget, ladder, self.at)

    def written(self, tolerance: float, credit: str, outline: Path | None = None) -> tuple[Path, str, dict]:
        """The cut at a tolerance: its outlines, the file the site would
        hold (with the kept letter's own outline, where there is one), and
        what it costs the page."""
        path = self.at(tolerance)
        svg = initial_svg(path, self.box, credit, outline)
        return path, svg, measure(path, svg)


def traced(gray: Image.Image) -> Traced:
    """The finishing up to the refit: prepared, thresholded, traced. A
    picture in which the cut finds no ink is refused: its cut would be an
    empty file, which reads as an initial that costs nothing."""
    pic = prepare(gray, Prep(width=FINISH["width"], median=FINISH["median"]))
    box = box_for(pic.size)
    px = max(pic.size) / 1000
    raw = trace(pic, box, Cut(threshold=otsu(pic), turdsize=round(FINISH["speck"] * px * px)))
    if not raw:
        raise NoOutlines("the cut found no ink: nothing in the picture is darker than the level that "
                         "splits its grays (a picture of two grays only, or a blank one)")
    return Traced(raw, box)


def reference(gray: Image.Image) -> Image.Image:
    """The picture a cut's fidelity is measured against: prepared plainly
    and thresholded at EVAL px, as the scans bench measures."""
    return threshold(prepare(gray, Prep(width=EVAL)))


def fidelity(ref: Image.Image, path: Path, box: tuple[int, int]) -> dict:
    """How faithful outlines are to a reference picture: deviation both
    ways (what strays from it, what of it is lost), in the reference's
    pixels, and the agreement of their ink."""
    drawn = rasterize(bare_svg(path, box), ref.width)
    strays, lost = deviation(ref, drawn)
    return {"strays": strays, "lost": lost, "iou": round(iou(ref, drawn), 4)}


def measures(gray: Image.Image, path: Path, box: tuple[int, int], cost: dict) -> dict:
    """Cost (the file, the outlines, against the budget), the picture's edge
    and bytes per unit of it, and fidelity to the picture (deviation both
    ways in units, and IoU), all at EVAL px as the scans bench measures."""
    ref = reference(gray)
    e = int(edge(ref).sum())
    return {**cost, "edge": e, "per_edge": round(cost["path_bytes"] / e, 3) if e else None,
            "budget": round(cost["path_bytes"] / BUDGET, 3), **fidelity(ref, path, box)}
