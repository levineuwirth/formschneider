"""Pictures as the tracer and the measures see them: grayscale, ink dark on
a white ground. rsvg-convert draws SVG; PIL reads everything else."""

import io
import subprocess

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from paths import Path, fmt


def bare_svg(path: Path, box: tuple[int, int]) -> str:
    """The outlines alone, filled black: what a path looks like as ink."""
    w, h = box
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'
            f'<path d="{fmt(path)}"/></svg>')


def rasterize(svg: str, width: int) -> Image.Image:
    png = subprocess.run(["rsvg-convert", "-w", str(width), "-b", "white"],
                         input=svg.encode(), capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("L")


def flatten(img: Image.Image) -> Image.Image:
    """Any picture onto white, in gray; transparency reads as ground."""
    if img.mode in ("RGBA", "LA", "P"):
        ground = Image.new("RGBA", img.size, "white")
        img = Image.alpha_composite(ground, img.convert("RGBA"))
    return img.convert("L")


def ink(img: Image.Image, level: float = 0.5, inclusive: bool = False) -> np.ndarray:
    """Where a picture is ink: darker than `level`, a fraction of white. The
    one place that says so.

    The cut, and the picture its fidelity is measured against, take ink as
    strictly below Otsu's level (prepare.otsu), so a pixel at the level
    itself is ground: the scans bench fixed the finishing so before any
    generated picture was seen. Where ink is only located
    (the crop to a whole initial's ink, the model's own letter in
    registration) it is Otsu's class itself, the level included
    (`inclusive`). The two differ by the pixels at exactly the level: a few
    hundred of four million in a model's picture. Measured on the 72
    pictures made by 2026-12-24, the inclusive sense moves every cut's path
    data (0.7% at the median, 1.8% at most, as often down as up), takes
    three across the budget and changes the fitted tolerance of six, all of
    them initials the author had kept at the tolerance they had. So the
    author ruled that day that the cut keeps the sense it was fixed with,
    and neither is to be changed to the other. A picture of two grays only
    has no pixel strictly below the level, and so no ink for the cut, which
    finishing refuses (finish.traced)."""
    a = np.asarray(img)
    return a <= round(level * 255) if inclusive else a < level * 255


def iou(a: Image.Image, b: Image.Image) -> float:
    """Agreement of two pictures' ink, as intersection over union."""
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    x, y = ink(a), ink(b)
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else 1.0


def edge(img: Image.Image) -> np.ndarray:
    """Ink pixels with ground beside them: the outline, a pixel wide."""
    a = ink(img)
    p = np.pad(a, 1)
    return a & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def deviation(a: Image.Image, b: Image.Image, q: float = 95) -> tuple[float, float]:
    """How far b's outline strays from a's, and how far a's lies from b's
    (what b lost), each as the q-th percentile of distance, in a's pixels.
    Unlike IoU, a shift of a pixel counts as a pixel however thin the stroke."""
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    ea, eb = edge(a), edge(b)
    if not ea.any() or not eb.any():
        return float("inf"), float("inf")
    return (float(np.percentile(distance_transform_edt(~ea)[eb], q)),
            float(np.percentile(distance_transform_edt(~eb)[ea], q)))
