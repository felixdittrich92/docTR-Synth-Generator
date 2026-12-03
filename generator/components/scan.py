# Copyright (C) 2021-2026, Felix Dittrich.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Grayscale and black-and-white output, as scanners, copiers and fax machines deliver it.

Most documents in the wild are not colour images. Office scanners default to
grayscale, copiers and fax machines produce bitonal pages, and scanner apps on a
phone offer a "B&W" mode that thresholds the photo. A model trained only on colour
renders sees none of that.

Black-and-white uses adaptive (Bradley) thresholding - what those devices do - and
is only kept when every labelled word still shows ink afterwards. A faint word or a
light-on-dark band that thresholding would erase sends the page to grayscale
instead, so a label never points at blank paper.
"""

import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import GenerationConfig

__all__ = ["apply_scan_tone", "dot_matrix", "office_scan", "stroke_ratio", "to_bitonal"]

Polygon = list[list[float]]


def to_bitonal(image: Image.Image, sensitivity: float | None = None, speckle: float | None = None) -> Image.Image:
    """Adaptive black-and-white thresholding, with a little toner speckle.

    A pixel turns black when it is darker than its neighbourhood mean by more than
    ``sensitivity``; a single global threshold would black out every shadow and
    erase every faint line.
    """
    gray = image.convert("L")
    radius = max(6, min(gray.size) // 40)
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32)
    lum = np.asarray(gray, dtype=np.float32)
    k = random.uniform(0.08, 0.18) if sensitivity is None else sensitivity
    black = lum < local * (1.0 - k)
    density = random.uniform(0.0, 0.0015) if speckle is None else speckle
    if density > 0:
        noise = np.random.random(black.shape)
        black ^= noise < density  # toner dust on white, drop-outs in black
    return Image.fromarray(np.where(black, 0, 255).astype(np.uint8)).convert("RGB")


def _words_survive(bitonal: Image.Image, polygons: list[Polygon]) -> bool:
    """Every word box still holds both ink and paper (not erased, not flooded)."""
    arr = np.asarray(bitonal.convert("L")) < 128
    height, width = arr.shape
    for poly in polygons:
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        x0, x1 = max(0, int(min(xs))), min(width, int(max(xs)) + 1)
        y0, y1 = max(0, int(min(ys))), min(height, int(max(ys)) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        ink = float(arr[y0:y1, x0:x1].mean())
        if ink < 0.02 or ink > 0.97:
            return False
    return True


# Thresholding needs pixels to work with: below these text heights glyphs break into
# blobs that no reader - human or model - can tell apart. A crop is measured by its
# word, a page by its *smallest* glyph (footnotes), hence the lower page floor.
MIN_BITONAL_TEXT_PX = 24.0  # crop height, which includes marks above and below the letters
MIN_BITONAL_PAGE_TEXT_PX = 10.0


def apply_scan_tone(
    config: GenerationConfig,
    image: Image.Image,
    polygons: list[Polygon] | None = None,
    text_height: float | None = None,
    min_text_px: float = MIN_BITONAL_TEXT_PX,
) -> Image.Image:
    """Deliver ``image`` in colour, grayscale or black-and-white (``RealismConfig``).

    With ``polygons`` given, black-and-white is only kept if every word survives it;
    otherwise the image is delivered in grayscale. Without them (a recognition crop)
    the caller's legibility check decides. Text smaller than ``min_text_px``
    (``text_height``, the smallest glyph height) is never thresholded.
    """
    realism = config.realism
    r = random.random()
    if r < realism.bitonal_prob:
        if text_height is not None and text_height < min_text_px:
            return image.convert("L").convert("RGB")
        bitonal = to_bitonal(image)
        if polygons is None or _words_survive(bitonal, polygons):
            return bitonal
        return image.convert("L").convert("RGB")
    if r < realism.bitonal_prob + realism.grayscale_prob:
        return image.convert("L").convert("RGB")
    return image


def stroke_ratio(alpha: Image.Image, height: float) -> float:
    """Stroke width of the glyphs as a share of the text height: the erosions (3x3) it takes to remove 90% of the
    ink, twice (a stroke loses a pixel on each side per erosion)."""
    mask = alpha.point(lambda v: 255 if v >= 128 else 0)
    total = int(np.count_nonzero(np.asarray(mask)))
    if total == 0 or height <= 0:
        return 0.0
    steps = 0
    while steps < 30 and np.count_nonzero(np.asarray(mask)) > 0.1 * total:
        mask = mask.filter(ImageFilter.MinFilter(3))
        steps += 1
    return 2.0 * steps / height


def dot_matrix(coverage: Image.Image, rows: tuple[float, float] = (8.0, 12.0)) -> Image.Image:
    """``coverage`` (glyph coverage of a word) as an impact / dot-matrix printer prints it.

    The ink is sampled on a grid of ``rows`` dot rows over the height of the word (a 9-pin head draws a capital
    with 7), and every cell the glyph covers enough gets one round dot. Dots sit closer across than down, as
    the head fires while it moves, and a worn ribbon prints some lighter. A stroke too thin to fill a cell would
    vanish (and the label with it): such a word is returned as it was. ``coverage`` is an ``L`` mask or an
    ``RGBA`` / ``LA`` glyph image (the ink in its alpha); the result has the same mode and size.
    """
    if coverage.mode in ("RGBA", "LA"):
        dots = dot_matrix(coverage.getchannel("A"), rows)
        result = coverage.copy()
        result.putalpha(dots)
        return result
    a = np.asarray(coverage, dtype=np.float32) / 255.0
    ink_rows = np.where(a.max(axis=1) > 0.25)[0]
    ink_cols = np.where(a.max(axis=0) > 0.25)[0]
    if len(ink_rows) < 8 or len(ink_cols) < 2:
        return coverage
    top, bottom, left, right = ink_rows[0], ink_rows[-1] + 1, ink_cols[0], ink_cols[-1] + 1
    pitch_y = (bottom - top) / random.uniform(*rows)
    pitch_x = pitch_y * random.uniform(0.6, 1.0)
    if pitch_y < 2.5:  # too small to be dotted
        return coverage
    radius = pitch_y * random.uniform(0.38, 0.55)
    on = random.uniform(0.3, 0.5)
    worn = random.random() < 0.3
    out = Image.new("L", coverage.size, 0)
    draw = ImageDraw.Draw(out)
    y = top + pitch_y / 2
    while y < bottom:
        y0, y1 = int(y - pitch_y / 2), max(int(y - pitch_y / 2) + 1, int(y + pitch_y / 2))
        x = left + pitch_x / 2
        while x < right:
            x0, x1 = int(x - pitch_x / 2), max(int(x - pitch_x / 2) + 1, int(x + pitch_x / 2))
            if a[y0:y1, x0:x1].mean() >= on:
                tone = int(255 * random.uniform(0.55, 1.0)) if worn else 255
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tone)
            x += pitch_x
        y += pitch_y
    # every part of the glyph must lie next to a dot
    reach = 2 * int(np.ceil(max(pitch_x, pitch_y))) + 1
    near = np.asarray(out.filter(ImageFilter.MaxFilter(reach))) > 0
    core = a > 0.5
    if not core.any() or (near & core).sum() < 0.98 * core.sum():
        return coverage
    return out


def office_scan(
    alpha: Image.Image, text_px: tuple[float, float] = (8.0, 12.0), bold: bool = False
) -> tuple[Image.Image, Image.Image]:
    """The word of ``alpha`` (glyph coverage of a finished crop) as a low-resolution office scan.

    Pages scanned or faxed at 100-150 dpi carry 10-14 px words: near-black ink on near-white paper, strokes thickened
    by toner spread and the optics, sampled at a few pixels per stroke. The coverage is printed in office tones,
    sometimes spread by a pixel (regular strokes only), blurred like scanner optics, area-sampled until the letters
    are ``text_px`` px high, levelled like a scanner does (darkest ink to near-black) and at times thresholded
    (copier / fax) or JPEG-compressed. Returns the scan and its coverage at the same size.
    """
    a = np.asarray(alpha, dtype=np.uint8)
    rows = np.where(a.max(axis=1) > 64)[0]
    height = float(rows[-1] - rows[0] + 1) if len(rows) else float(a.shape[0])
    # Heavy strokes (faux bold, black weights) close their counters once shrunk: no toner spread on them, and
    # their letters stay at least 11 px high. Regular strokes get the spread a toner page shows.
    heavy = bold or stroke_ratio(alpha, height) > 0.08
    if not heavy and height >= 18 and random.random() < 0.6:  # toner spread: a pixel of ink around every stroke
        alpha = alpha.filter(ImageFilter.MaxFilter(3))
    cov = np.asarray(alpha, dtype=np.float32) / 255.0
    ink, paper = random.uniform(0.0, 70.0), random.uniform(205.0, 250.0)
    lum = paper + (ink - paper) * cov + np.random.normal(0.0, random.uniform(1.0, 4.0), cov.shape)
    image = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8))
    image = image.filter(ImageFilter.GaussianBlur(height * random.uniform(0.015, 0.045)))
    lo, hi = text_px
    scale = random.uniform(max(lo, 11.0) if heavy else lo, max(hi, 11.0) if heavy else hi) / height
    if scale < 1.0:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image, alpha = image.resize(size, Image.Resampling.BOX), alpha.resize(size, Image.Resampling.BOX)
    # scanners level the page (darkest ink to black, paper to white): strokes thinner than a pixel stay dark
    lum = np.asarray(image, dtype=np.float32)
    dark, light = float(np.percentile(lum, 1)), float(np.percentile(lum, 99))
    if light - dark > 10:
        ink, paper = random.uniform(0.0, 40.0), random.uniform(215.0, 250.0)
        lum = ink + (np.clip(lum, dark, light) - dark) / (light - dark) * (paper - ink)
        image = Image.fromarray(lum.astype(np.uint8))
    if random.random() < 0.2:  # copier / fax: black and white at the scan resolution
        cut = (ink + paper) / 2
        image = image.point(lambda v: 0 if v < cut else 255)
    image = image.convert("RGB")
    if random.random() < 0.5:
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=random.randint(40, 85))
        image = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return image, alpha
