# Copyright (C) 2021-2026, Felix Dittrich.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Font style classification dataset: word crops labelled with how they are set.

    python -m generator.recipes.font_style prepare --out font_style --languages all
    python -m generator.recipes.font_style render  --out font_style
    python -m generator.recipes.font_style preview --out font_style

For a classifier next to docTR's page/crop orientation models (mindee/doctr#2025):
"is this word bold, italic, underlined, red?" - and, as in Lens (mixfont/lens),
"which font family is it?". Every crop gets one record in ``labels.json``::

    "000042.jpg": {"text": "Rechnung", "lang": "de", "family": "Noto Serif", "category": "SERIF",
                   "font": "Noto Serif Bold Italic", "weight": 700, "bold": true, "italic": true,
                   "underline": "double", "strikethrough": false, "highlight": null, "color": "red"}

``meta/classes.json`` holds ``class_to_idx`` for the families (as Lens ships it),
``meta/families.json`` each family's category, languages and variants, and
``meta/attributes.json`` the value set of every attribute.

The labels are ground truth by construction:

* **family / weight / italic** come from the font files - real bold and light from
  variable fonts (``wght`` 100-900), real italics from italic faces. No faux bold, no
  slanted regular faces, and only slight crop skew, so neither label can be faked.
* **underline / strike-out** are drawn from each face's own ``post`` / ``OS/2``
  metrics, the way word processors draw them; double underlines are two rules.
* **colour** names the ink a reader sees (``black`` ... ``purple``, ``white`` for
  light-on-dark); a crop that went through a grayscale scan is named from its pixels.
* **multilingual**: a family only renders languages whose letters it inks and
  (for complex scripts) shapes; every text is HarfBuzz-checked in its exact face.
* **one class per design**: a family whose letters for a script are a copy of another
  family's (Heebo's Latin is Roboto's) does not render that script, nor do the faces made
  for another script whose Latin reads as a document font (the Times-like Latin of
  Scheherazade New); widths, optical sizes and versions of one family (Fira Sans
  Condensed, Playfair Display) and the clones of Times, Helvetica and Lato are one class.
* **handwritten** is what a hand wrote: handwriting faces drawn with the variation of a
  pen, while script typefaces set as type (a logo, a certificate) are printed; crops carry
  the cut-off neighbouring lines of a dense page, as docTR's expanded boxes do.
* **document fonts**: the faces most pages are set in - Times, Helvetica, Courier,
  Cambria, Computer Modern, ... as free metric-compatible clones (:data:`generator.recipes.fonts.DOC_FONTS`).

Families are sampled uniformly (balanced classes), the document fonts
:data:`DOC_FONT_WEIGHT` times more often; within a family, the language follows the
recipe's script shares. Train and val share the families, not the words.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..components.config import GenerationConfig
from ..components.font_downloader import _HANDWRITING_FONTS, _SIGNATURE_FONTS, FontDownloader
from ..components.font_styles import (
    COLOR_NAMES,
    HIGHLIGHT_COLORS,
    Decorations,
    StyleSpec,
    font_traits,
    set_weight,
    weight_name,
)
from ..components.generator import TextImageGenerator
from ..dataset_generator import SyntheticDatasetGenerator
from .corpus import Corpus, http_get
from .detection import clean_pool, enrich, page_weights
from .fonts import (
    ManifestFontSelector,
    assign_fonts,
    collect_fonts,
    doc_fonts,
    require_harfbuzz,
    scan_fonts,
    write_font_dir,
)
from .languages import allowed_scripts, lang_chars, letter_scripts, primary_script, resolve_languages, script_of
from .render import Progress, Worker, atomic_write_json, make_pool, render_part
from .text import numeric_tokens

__all__ = ["prepare", "render", "preview", "main", "STYLE_FONTS"]

NUM_TRAIN, NUM_VAL = 300_000, 15_000
SHARD_SIZE = 100_000
CHUNK = 128
SEED = 2025
JPEG_QUALITY = 92
MIN_TEXT_LEN, MAX_TEXT_LEN = 1, 32  # characters per word (crop): from 'a' or '5' to long compounds
# Short words ('a', 'и', '5', 'of') are rare in a word list but everywhere on a page.
SHORT_SHARE, SHORT_MAX_LEN = 0.15, 3
VAL_EVERY = 20  # one word in 20 is held out for val (stable hash)

# Variable families with true weights 100-900 and their italics, for Latin, Cyrillic
# and Greek (the non-Latin scripts get theirs from the recipe's font scan). Without
# them almost no face in the collection is heavier than 500.
STYLE_FONTS = [
    ("notosans", "NotoSans[wdth,wght].ttf"), ("notosans", "NotoSans-Italic[wdth,wght].ttf"),
    ("notoserif", "NotoSerif[wdth,wght].ttf"), ("notoserif", "NotoSerif-Italic[wdth,wght].ttf"),
    ("opensans", "OpenSans[wdth,wght].ttf"), ("opensans", "OpenSans-Italic[wdth,wght].ttf"),
    ("roboto", "Roboto[wdth,wght].ttf"), ("roboto", "Roboto-Italic[wdth,wght].ttf"),
    ("inter", "Inter[opsz,wght].ttf"), ("inter", "Inter-Italic[opsz,wght].ttf"),
    ("montserrat", "Montserrat[wght].ttf"), ("montserrat", "Montserrat-Italic[wght].ttf"),
    ("lora", "Lora[wght].ttf"), ("lora", "Lora-Italic[wght].ttf"),
    ("sourceserif4", "SourceSerif4[opsz,wght].ttf"), ("sourceserif4", "SourceSerif4-Italic[opsz,wght].ttf"),
    ("robotomono", "RobotoMono[wght].ttf"), ("robotomono", "RobotoMono-Italic[wght].ttf"),
    ("raleway", "Raleway[wght].ttf"), ("raleway", "Raleway-Italic[wght].ttf"),
    ("merriweather", "Merriweather[opsz,wdth,wght].ttf"), ("merriweather", "Merriweather-Italic[opsz,wdth,wght].ttf"),
    ("playfairdisplay", "PlayfairDisplay[wght].ttf"), ("playfairdisplay", "PlayfairDisplay-Italic[wght].ttf"),
    ("notosansmono", "NotoSansMono[wdth,wght].ttf"),
    ("ibmplexsans", "IBMPlexSans[wdth,wght].ttf"), ("ibmplexsans", "IBMPlexSans-Italic[wdth,wght].ttf"),
    ("ebgaramond", "EBGaramond[wght].ttf"), ("ebgaramond", "EBGaramond-Italic[wght].ttf"),
    ("arimo", "Arimo[wght].ttf"), ("arimo", "Arimo-Italic[wght].ttf"),
]  # fmt: skip

# Real pages are mostly set in these faces: they are drawn this many times more often than the
# other families (the classifier's prior then follows documents, not the font collection).
DOC_FONT_WEIGHT = 3

# Handwriting: the everyday hands and signature styles of every script that the recognition
# and detection recipes write with too (:data:`_HANDWRITING_FONTS`, :data:`_SIGNATURE_FONTS`),
# so that "handwritten" is learned from writing rather than from the few casual faces of a font
# collection.
# Faces Google Fonts files under handwriting that are typeset in practice (Comic Neue is a
# Comic Sans) or neat print (textbook and KaiTi faces): printed text, not handwriting.
PRINTED_LOOKALIKES = {"Comic Neue", "Itim", "Mali", "Klee One", "LXGW WenKai TC"}
# Handwriting faces as regular as type (Playpen Sans, Pangolin and Short Stack read as rounded
# sans): neither clearly handwritten nor printed, they are left out rather than teach either label.
AMBIGUOUS_HANDS = ("Playpen Sans", "Pangolin", "Short Stack")
# Script and brush typefaces that print is set in too (logos, signs, invitations, certificates):
# "handwritten" is what a hand wrote, so a share of their crops are clean type and printed, the
# others written (always with the variation of a hand). Otherwise every printed script reads as handwriting.
TYPESET_HANDS = frozenset({
    "Allura", "Charm", "Charmonman", "Cookie", "Dancing Script", "Great Vibes", "Sacramento", "Satisfy",
    "Yellowtail", "Mr Dafoe", "Rancho", "Sriracha", "Amatic SC", "Permanent Marker",
})  # fmt: skip
TYPESET_PRINTED_PROB = 0.5
# Share of the handwritten crops drawn with the variation of a hand (:func:`hand_warp`),
# and of the printed crops slightly warped (a curved page): a wobble alone is not handwriting.
HAND_PROB, PRINTED_WARP_PROB = 0.8, 0.08
# Share of the crops whose margins carry the cut-off neighbouring lines, as a docTR crop of a dense
# page does (its box is expanded): without them, such strokes at the crop edge read as handwriting.
CONTEXT_PROB = 0.4
# Words in capitals: block capitals are common in handwriting (forms, signs, markers).
UPPER_PROB = {True: 0.25, False: 0.06}
# Ballpoint blue is the most common coloured ink of handwriting.
HANDWRITTEN_BLUE_PROB = 0.3

# What a crop is set in. Weights follow documents (regular and bold most often) but
# every weight a face offers appears; underlines, strike-outs and highlights are the
# emphasis marks of issue #2025, coloured ink one crop in three. Bold stays a minority as on
# real pages: with a third of the crops bold, a classifier calls the short words of a
# regular page (rendered at 144 dpi, ~20 px high) bold whenever their strokes are ambiguous.
BOLD_SHARE = 0.2
ITALIC_SHARE = 0.3
WEIGHT_PRIOR = {100: 0.03, 200: 0.05, 300: 0.12, 400: 0.3, 500: 0.12, 600: 0.1, 700: 0.18, 800: 0.06, 900: 0.04}
UNDERLINE_PRIOR = {0: 0.84, 1: 0.12, 2: 0.04}
STRIKE_PROB = 0.04
HIGHLIGHT_PROB = 0.06
COLORED_PROB = 0.35
INK_HUES = {
    "red": (215, 35, 35),
    "blue": (35, 70, 200),
    "green": (30, 140, 60),
    "orange": (235, 120, 20),
    "purple": (130, 50, 170),
    "brown": (120, 70, 35),
    "yellow": (240, 200, 30),
}
CATEGORIES = ("SANS_SERIF", "SERIF", "DISPLAY", "HANDWRITING", "MONOSPACE", "UNKNOWN")
# Families outside Google Fonts have no category there, and their names do not tell it:
# without these, TeX Gyre Termes (Times) would be UNKNOWN next to Tinos (Times) as SERIF.
KNOWN_CATEGORIES = {
    **dict.fromkeys(("TeX Gyre Termes", "TeX Gyre Pagella", "TeX Gyre Bonum", "TeX Gyre Schola", "Latin Modern Roman",
                     "Aparajita", "Roman Unicode", "Code2000", "Kelvinch", "Javanese Text", "站酷小薇体"), "SERIF"),
    **dict.fromkeys(("TeX Gyre Heros", "Latin Modern Sans", "Arial", "BPG Arial", "Aksaramatee", "Rounded Mplus 1c",
                     "TH Sarabun New", "lipipragatuchhi"), "SANS_SERIF"),
    **dict.fromkeys(("TeX Gyre Cursor", "Latin Modern Mono"), "MONOSPACE"),
    "Nanum Pen": "HANDWRITING", "Shadows Into": "HANDWRITING",
}  # fmt: skip
# Text faces made for another script whose Latin readers take for a document font's: the Latin
# of Scheherazade New, Amiri and Markazi Text (Arabic), Asar (Devanagari) and Tiro Tamil is
# Times-like, that of Meera Inimai (Tamil), Yantramanav, Akshar, Padauk and lipipragatuchhi
# Roboto-like, BPG Arial (Georgian), Almarai (Arabic) and Ramabhadra (Telugu) are Arial-like,
# Noto Sans Hebrew is Noto Sans. On real pages these classes took most of the Times, Roboto and
# Arial words, so they render their own script only. (Their alphabets are not copies, which
# :func:`_borrowed` drops by itself; and a rule for every face made for another script took the
# Latin of 199 families, and with it most of the printed Latin variety.)
LATIN_LOOKALIKES = frozenset({
    "Scheherazade New", "Amiri", "Markazi Text", "Asar", "Tiro Tamil", "Meera Inimai", "Yantramanav", "Akshar",
    "Padauk", "lipipragatuchhi", "BPG Arial", "Almarai", "Ramabhadra", "Noto Sans Hebrew",
})  # fmt: skip
ALPHABETS = frozenset({"LATIN", "CYRILLIC", "GREEK"})
# Faces listed for the letters they cover (the IPA letters of African orthographies, pinyin tone
# marks: Noto Sans and Noto Serif cover them too), not as styles of their own. As classes, Charis SIL
# and Gentium Book Plus took the Times words of real pages.
COVERAGE_FONTS = frozenset({"Andika", "Charis SIL", "Gentium Book Plus"})
# ... and every serif text face made for another script: their Latin is a generic, mostly Times-like
# serif (Aparajita draws Times 20% smaller, too far apart in size for :func:`_borrowed`), and the
# next one took the Times words of real pages whenever one was removed. The sans faces keep theirs
# (many are designs of their own: Poppins, Kanit, Cairo), but for the look-alikes above.
# Script of a family: Google Fonts ``primary_script`` (ISO 15924), else these.
NATIVE_SCRIPTS = {
    "Aparajita": "Deva", "Lohit Marathi": "Deva", "lipipragatuchhi": "Orya", "Javanese Text": "Java",
    "Song Myung": "Kore", "Nanum Pen": "Kore", "TH Sarabun New": "Thai", "Aksaramatee": "Thai", "BPG Arial": "Geor",
    "Rounded Mplus 1c": "Jpan", "站酷小薇体": "Hans",
}  # fmt: skip
_ALPHABET_CODES = frozenset({"Latn", "Cyrl", "Grek"})
# One class per design: the widths, optical sizes and versions of a family (keeper: members)
SIBLINGS: dict[str, tuple[str, ...]] = {
    "Fira Sans": ("Fira Sans Condensed", "Fira Sans Extra Condensed"),
    "IBM Plex Sans": ("IBM Plex Sans Condensed",),
    "Noto Serif Armenian": ("Noto Serif Armenian Condensed", "Noto Serif Armenian SemiCondensed",
                            "Noto Serif Armenian ExtraCondensed"),
    "Playfair": ("Playfair Display",), "Bellota": ("Bellota Text",), "Yaldevi": ("Yaldevi Colombo",),
    "Cormorant Garamond": ("Cormorant Infant",), "Winky Sans": ("Winky Rough",),
}  # fmt: skip
# ... and the metric-compatible clones of Times and Helvetica, for the alphabets they share
# (Arial keeps its Arabic): on a page, nobody can tell Tinos from TeX Gyre Termes. Carlito (for
# Calibri) is drawn from Lato's letters.
CLONES: dict[str, tuple[str, ...]] = {
    "Tinos": ("TeX Gyre Termes", "Roman Unicode"),
    "Arimo": ("Arial", "TeX Gyre Heros"),
    "Lato": ("Carlito",),
}


# =============================================================================
# prepare
# =============================================================================


def _style_fonts(cache: Path, offline: bool) -> list[Path]:
    """The :data:`STYLE_FONTS` variable families (downloaded once into ``cache/style_fonts``)."""
    downloader = FontDownloader(cache_dir=str(cache / "style_fonts"), enabled=not offline)
    out = []
    for family, filename in STYLE_FONTS:
        local = cache / "style_fonts" / f"{family}__{filename}".replace("[", "_").replace("]", "_").replace(",", "_")
        path = str(local) if local.exists() else (downloader._download(family, filename) if not offline else None)
        if path:
            out.append(Path(path))
    return out


def _handwriting_fonts(cache: Path, offline: bool) -> list[Path]:
    """The handwriting and signature faces of every script (downloaded once into ``cache/handwriting_fonts``)."""
    folder = cache / "handwriting_fonts"
    folder.mkdir(parents=True, exist_ok=True)
    downloader = FontDownloader(cache_dir=str(folder), enabled=not offline)
    entries = {
        (family, filenames[0])
        for table in (_HANDWRITING_FONTS, _SIGNATURE_FONTS)
        for faces in table.values()
        for family, filenames in faces
    }
    out = []
    for family, filename in sorted(entries):
        local = folder / f"{family}__{filename}".replace("[", "_").replace("]", "_").replace(",", "_")
        path = str(local) if local.exists() else (downloader._download(family, filename) if not offline else None)
        if path:
            out.append(Path(path))
    return out


def is_handwritten(family: str, category: str) -> bool:
    """Whether the crops of a family are handwriting: its category, unless it is typeset in practice."""
    return category == "HANDWRITING" and family not in PRINTED_LOOKALIKES


def _gf_metadata(family: str, cache_file: Path, offline: bool) -> dict[str, str | None]:
    """Google Fonts ``category`` and ``primary_script`` of ``family`` (``METADATA.pb``), cached.

    Both are None outside Google Fonts; offline, a family missing from the cache is not cached.
    """
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    if family in cache:
        return cache[family]
    found: dict[str, str | None] = {"category": None, "primary_script": None}
    if offline:
        return found
    slug = "".join(c for c in family.lower() if c.isalnum())
    for licence in ("ofl", "apache", "ufl"):
        data = http_get(f"https://raw.githubusercontent.com/google/fonts/main/{licence}/{slug}/METADATA.pb", 30)
        if data:
            for line in data.decode("utf-8", "replace").splitlines():
                key, _, value = line.partition(":")
                if key in found and '"' in value:
                    found[key] = value.split('"')[1]
            break
    cache[family] = found
    atomic_write_json(cache_file, cache, indent=0)
    return found


def _category(family: str, metadata: dict[str, str | None]) -> str:
    """Google Fonts category of ``family``; a name heuristic outside Google Fonts."""
    if metadata.get("category") in CATEGORIES:
        return str(metadata["category"])
    low = family.lower()
    if "mono" in low:
        return "MONOSPACE"
    if "serif" in low and "sans" not in low:
        return "SERIF"
    return "SANS_SERIF" if "sans" in low else "UNKNOWN"


def _foreign_alphabets(
    families: dict[str, dict], categories: dict[str, str], scripts: dict[str, str | None]
) -> dict[str, set[str]]:
    """Languages each family must not render: the alphabets (:data:`ALPHABETS`) of :data:`LATIN_LOOKALIKES` and of
    the serif text faces made for another script (``scripts``: ISO 15924 code of each family, None if unknown)."""
    drop = {}
    serifs = {n for n in families if categories.get(n) == "SERIF" and scripts.get(n) not in (None, *_ALPHABET_CODES)}
    for name in (LATIN_LOOKALIKES & set(families)) | serifs:
        lost = {lang for lang in families[name]["languages"] if primary_script(lang) in ALPHABETS}
        if lost:
            drop[name] = lost
    return drop


def _merge_designs(
    families: dict[str, dict], groups: dict[str, tuple[str, ...]], scripts: frozenset[str] | None = None
) -> None:
    """Merge each group into its keeper (in place): the members' languages of ``scripts`` (all
    by default) and their faces move to the keeper; a member left without languages disappears
    later. Each face keeps its own languages, so a class never renders a text its face lacks."""
    for keeper, members in groups.items():
        if keeper not in families:
            continue
        target = families[keeper]
        for name in members:
            fam = families.get(name)
            if fam is None:
                continue
            moved = {lang for lang in fam["languages"] if scripts is None or primary_script(lang) in scripts}
            if moved:
                target["languages"] |= moved
                target["variants"].update(fam["variants"])
                fam["languages"] -= moved


def _family_weights(families: set[str], doc_families: set[str]) -> dict[str, int]:
    """Turns per sampling round of each class: :data:`DOC_FONT_WEIGHT` for a document font, 1 for the others,
    summed over the faces merged into a class (:data:`SIBLINGS`, :data:`CLONES`). A merge then keeps the share
    of the data its faces had: Times (Tinos, TeX Gyre Termes and Roman Unicode) is drawn 7 times per round,
    and with it the regular Times words that keep a classifier from calling them bold."""

    def weight(name: str) -> int:
        return DOC_FONT_WEIGHT if name in doc_families else 1

    groups = {k: members for g in (SIBLINGS, CLONES) for k, members in g.items()}
    return {name: weight(name) + sum(weight(m) for m in groups.get(name, ())) for name in families}


def _merge_duplicates(families: dict[str, dict]) -> dict[str, dict]:
    """One class per design: "Mplus 1p" and "M PLUS 1p" (two sources, one font) merge."""
    merged: dict[str, dict] = {}
    names: dict[str, str] = {}
    for name in sorted(families, key=lambda n: (-sum(c.isupper() for c in n), n)):  # keep the GF spelling
        key = "".join(c for c in name.casefold() if c.isalnum())
        if key in names:
            target = merged[names[key]]
            target["languages"] |= families[name]["languages"]
            target["variants"].update(families[name]["variants"])
        else:
            names[key] = name
            merged[name] = families[name]
    return merged


# Probes per script; scripts not listed take frequent words of their own languages.
_PROBES = {"LATIN": "Hamburgefonstiv", "CYRILLIC": "Шрифтовобразец", "GREEK": "Γραμματοσειρά"}


def _look(font_dir: Path, variants: dict, text: str, size: float = 48) -> tuple[float, np.ndarray] | None:
    """``text`` in the family at weight ~400, upright, ``size`` px, baseline-aligned: (advance, bitmap)."""

    def score(v: dict) -> tuple[bool, int]:
        lo, hi = v["weight_range"] or (v["weight"], v["weight"])
        return bool(v["italic"]), 0 if lo <= 400 <= hi else abs(int(v["weight"]) - 400)

    variant = min(variants.values(), key=score)
    font = ImageFont.truetype(str(font_dir / variant["file"]), size)
    if variant["weight_range"]:
        set_weight(font, 400)
    width = font.getlength(text)
    if width < 10:
        return None
    # One canvas for every face, baseline at y = 150: tall scripts (Myanmar, Tibetan) fit.
    img = Image.new("L", (int(width) + 8, 240), 0)
    ImageDraw.Draw(img).text((4, 150), text, font=font, fill=255, anchor="ls")
    return width, np.asarray(img, dtype=np.float32) / 255.0


# Widest scaling between a family and a copy of its letters (Noto Sans JP draws the Latin of
# Source Sans 12% larger): the copy is then compared rendered at the size of the original.
MAX_COPY_SCALE = 1.15


def _same_look(a: tuple[float, np.ndarray], b: tuple[float, np.ndarray]) -> bool:
    """Same advance (within 0.5%) and nearly the same ink: a copy, not a look-alike.

    Measured on Latin, the copies rendered at the size of the original: copies 0.00-0.126
    (Noto Sans Arabic = Noto Sans, Khula = Open Sans 0.08, Heebo = Roboto 0.10, Mada and
    Assistant = the Source Sans of Noto Sans JP 0.11, the Times-like Latin of Roman Unicode,
    Tai Heritage Pro and Scheherazade New 0.06-0.13), metric-compatible designs from 0.15
    (Arial vs Arimo 0.15, Arimo vs TeX Gyre Heros 0.18); condensed cuts differ in shape once
    scaled to the same advance.
    """
    (wa, img_a), (wb, img_b) = a, b
    if abs(wa - wb) > 0.005 * max(wa, wb):
        return False
    w = max(img_a.shape[1], img_b.shape[1])
    img_a = np.pad(img_a, ((0, 0), (0, w - img_a.shape[1])))
    img_b = np.pad(img_b, ((0, 0), (0, w - img_b.shape[1])))
    ink = np.maximum(img_a, img_b) > 0.3
    return bool(ink.any()) and float(np.abs(img_a - img_b)[ink].mean()) < 0.135


def _probes(langs: list[str], pools: dict[str, list[str]]) -> dict[str, tuple[str, list[str]]]:
    """``{script: (probe text, its languages)}``: a fixed pangram-like probe or frequent words."""
    by_script: dict[str, list[str]] = defaultdict(list)
    for lang in langs:
        by_script[primary_script(lang)].append(lang)
    out = {}
    for script, members in by_script.items():
        text = _PROBES.get(script)
        if text is None:
            words = [w for lang in members for w in pools.get(lang, [])[:200] if len(w) >= 3][:40]
            text, i = "", 0
            while len(text) < 12 and i < len(words):
                text = (text + " " + words[i]).strip()
                i += 1
        if text:
            out[script] = (text, members)
    return out


def _borrowed(
    families: dict[str, dict], font_dir: Path, probes: dict[str, tuple[str, list[str]]]
) -> dict[str, set[str]]:
    """Languages each family must not render, because its letters for them are another family's.

    Per script, families that draw the probe the same (:func:`_same_look`) form a
    group: German in "Noto Sans Arabic" *is* Noto Sans, Hindi in "Baloo Paaji 2" is
    Baloo 2. The member with the broadest repertoire of that script keeps its
    languages - the family the letters were copied *from* - the others lose them, so
    no two classes share a look. A family whose letters are its own design (Arimo,
    Rubik, Secular One) keeps them even when it also covers other scripts.
    """
    manifest = json.loads((font_dir / "fonts.json").read_text(encoding="utf-8"))["fonts"]
    chars = {n: set().union(*(set(manifest[f]["chars"]) for f in fam["variants"])) for n, fam in families.items()}
    drop: dict[str, set[str]] = defaultdict(set)
    for script, (text, members) in probes.items():
        member_set = set(members)
        looks, repertoire = {}, {}
        for name, fam in families.items():
            if not (fam["languages"] & member_set) or not set(text) - {" "} <= chars[name]:
                continue
            look = _look(font_dir, fam["variants"], text)
            if look is not None:
                looks[name] = look
                repertoire[name] = sum(1 for c in chars[name] if c.isalpha() and script_of(c) == script)
        names = sorted(looks, key=lambda n: looks[n][0])  # by width: copies are neighbours
        parent = {n: n for n in names}

        def root(n: str, parent: dict = parent) -> str:
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for i, name in enumerate(names):
            for other in names[i + 1 :]:
                scale = looks[other][0] / looks[name][0]
                if scale > MAX_COPY_SCALE:
                    break
                # A scaled copy is compared at the size where it has the advance of ``name``
                look = (
                    looks[other] if scale <= 1.005 else _look(font_dir, families[other]["variants"], text, 48 / scale)
                )
                if look is not None and _same_look(looks[name], look):
                    parent[root(other)] = root(name)
        groups: dict[str, list[str]] = defaultdict(list)
        for name in names:
            groups[root(name)].append(name)
        for group in groups.values():
            if len(group) > 1:
                keeper = min(group, key=lambda n: (-repertoire[n], len(n), n))
                for name in set(group) - {keeper}:
                    drop[name] |= member_set
    return drop


def shows_script(text: str, lang: str) -> bool:
    """Whether a crop of ``lang`` shows its script: a language written in another script than the alphabets
    (:data:`ALPHABETS`) needs one of its letters. Its digits, dates and prices alone are drawn with the face's Latin
    glyphs (Jomolhari's are Times'), which tell nothing about the family and teach the classifier to call the
    numbers of Times pages Jomolhari."""
    return primary_script(lang) in ALPHABETS or bool(letter_scripts(text) & allowed_scripts(lang))


def _held_out(word: str) -> bool:
    return zlib.crc32(word.casefold().encode("utf-8")) % VAL_EVERY == 0


def _can_be(variant: dict, bold: bool) -> bool:
    """Whether ``variant`` can be set bold (>= 600) - or, for ``bold=False``, not bold."""
    lo, hi = variant["weight_range"] or (variant["weight"], variant["weight"])
    return hi >= 600 if bold else lo < 600


def _pick_weight(variant: dict, bold: bool, rng: random.Random) -> int:
    if variant["weight_range"] is None:
        return int(variant["weight"])
    lo, hi = variant["weight_range"]
    ws = [w for w in WEIGHT_PRIOR if lo <= w <= hi and (w >= 600) == bold] or [max(lo, min(hi, 700 if bold else 400))]
    return rng.choices(ws, weights=[WEIGHT_PRIOR[w] for w in ws])[0]


def _plan(
    n: int,
    families: dict,
    lang_weights: dict[str, float],
    rng: random.Random,
    family_weights: dict[str, int] | None = None,
) -> list[tuple]:
    """``(family, file, weight, lang, seed)`` per crop.

    Bold and italic are drawn first (:data:`BOLD_SHARE`, :data:`ITALIC_SHARE`): most
    static faces stop at weight 500 and many families have no italic, so balancing
    families alone would leave both rare. The family is then taken in turns from
    those that can provide the combination (all families when none can), each family
    ``family_weights[family]`` turns per round (one by default).
    """
    queues: dict[tuple, list[str]] = {}

    def next_family(names: list[str], key: tuple) -> str:
        queue = queues.setdefault(key, [])
        if not queue:
            turns = [name for name in names for _ in range((family_weights or {}).get(name, 1))]
            queue.extend(rng.sample(turns, len(turns)))
        return queue.pop()

    rows = []
    for _ in range(n):
        want_bold, want_italic = rng.random() < BOLD_SHARE, rng.random() < ITALIC_SHARE
        for bold, italic in ((want_bold, want_italic), (want_bold, None), (None, None)):

            def fits(v: dict, bold=bold, italic=italic) -> bool:
                return (italic is None or v["italic"] == italic) and (bold is None or _can_be(v, bold))

            names = sorted(f for f, fam in families.items() if any(fits(v) for v in fam["variants"]))
            if names:
                break
        family = next_family(names, (bold, italic))
        fam = families[family]
        variant = rng.choice([v for v in fam["variants"] if fits(v)])
        weight = _pick_weight(variant, want_bold if bold is None else bold, rng)
        langs = variant.get("languages") or fam["languages"]  # the languages this face renders
        lang = rng.choices(langs, weights=[lang_weights.get(lg, 1e-3) for lg in langs])[0]
        rows.append((family, variant["file"], weight, lang, rng.getrandbits(31)))
    return rows


def prepare(args) -> None:
    """Word pools, vetted fonts, the family inventory and the crop plan (in ``OUT/meta``)."""
    require_harfbuzz()
    meta = Path(args.out, "meta")
    (meta / "pools").mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    rng = random.Random(SEED)
    langs = resolve_languages(args.languages)
    print(f"{len(langs)} languages: {' '.join(langs)}")

    print("Word pools ...")
    corpus = Corpus(cache / "corpora", full_lists=False, offline=args.offline)
    pools = {}
    for lang in langs:
        words, _ = clean_pool(lang, corpus.raw_words(lang, rng), rng, max_len=MAX_TEXT_LEN)
        if words:
            pools[lang] = words
    langs = [lang for lang in langs if lang in pools]

    print("Fonts ...")
    paths = collect_fonts(Path(args.font_src), cache / "google_fonts", download_extra=not args.offline)
    paths += _style_fonts(cache, args.offline)
    doc_paths = doc_fonts(cache, args.offline)  # in ``paths`` already: kept for their weight
    paths += _handwriting_fonts(cache, args.offline)
    fonts = scan_fonts(paths, cache / "font_scan.json")
    freq = {lang: Counter(c for w in ws for c in w) for lang, ws in pools.items()}
    lang_fonts, _ = assign_fonts(fonts, freq, langs)
    by_lang = write_font_dir(fonts, lang_fonts, meta / "fonts")
    selector = ManifestFontSelector(meta / "fonts", handwriting=False)

    print("Families ...")
    families: dict[str, dict] = {}
    for lang, names in by_lang.items():
        for name in names:
            traits = font_traits(str(meta / "fonts" / name))
            fam = families.setdefault(traits.family, {"variants": {}, "languages": set()})
            fam["languages"].add(lang)
            variant = fam["variants"].setdefault(name, {
                "file": name,
                "italic": traits.italic,
                "weight": traits.weight,
                "weight_range": list(traits.weight_range) if traits.weight_range else None,
                "languages": set(),
            })  # fmt: skip
            variant["languages"].add(lang)
    families = _merge_duplicates(families)
    families = {k: v for k, v in families.items() if not k.startswith(AMBIGUOUS_HANDS) and k not in COVERAGE_FONTS}
    gf = {name: _gf_metadata(name, cache / "gf_metadata.json", args.offline) for name in families}
    categories = {name: KNOWN_CATEGORIES.get(name) or _category(name, gf[name]) for name in families}
    scripts = {name: NATIVE_SCRIPTS.get(name) or gf[name].get("primary_script") for name in families}
    foreign = _foreign_alphabets(families, categories, scripts)
    for name, lost in foreign.items():
        families[name]["languages"] -= lost
    print(f"  Latin look-alikes and serifs made for another script: {len(foreign)} families drop their Latin, "
          f"Cyrillic and Greek ({', '.join(sorted(foreign))})")  # fmt: skip
    borrowed = _borrowed(families, meta / "fonts", _probes(langs, pools))
    for name, lost in borrowed.items():
        families[name]["languages"] -= lost
    by_script = Counter(primary_script(lg) for lost in borrowed.values() for lg in lost)
    print(f"  copied letters: {len(borrowed)} families drop languages whose letters are another family's "
          f"({', '.join(f'{k.lower()} {v}' for k, v in by_script.most_common(8))}): "
          f"{', '.join(sorted(borrowed))}")  # fmt: skip
    _merge_designs(families, SIBLINGS)
    _merge_designs(families, CLONES, ALPHABETS)
    families = {k: v for k, v in families.items() if v["languages"] and v["variants"]}
    for name, fam in families.items():
        langs_of = fam["languages"]
        fam["languages"] = sorted(langs_of)
        fam["variants"] = [
            {**v, "languages": sorted(v["languages"] & langs_of)}
            for v in sorted(fam["variants"].values(), key=lambda v: v["file"])
            if v["languages"] & langs_of
        ]
        fam["category"] = categories[name]
        fam["handwritten"] = is_handwritten(name, fam["category"])
        fam["typeset"] = fam["handwritten"] and name in TYPESET_HANDS  # written or set as type (printed)

    print("Texts ...")
    for lang in langs:
        if not by_lang.get(lang):
            continue
        target = {c for c in lang_chars(lang) if not c.isspace() and selector.candidates(c, lang)}
        words = enrich(lang, [w for w in pools[lang] if selector.candidates(w, lang)], target, rng)
        words += numeric_tokens(lang, 600, target | set("0123456789"), rng, 0.35)
        train = [w for w in words if not _held_out(w)]
        val = [w for w in words if _held_out(w)] or train[: max(1, len(train) // VAL_EVERY)]
        (meta / "pools" / f"{lang}.train.txt").write_text("\n".join(train), encoding="utf-8")
        (meta / "pools" / f"{lang}.val.txt").write_text("\n".join(val), encoding="utf-8")

    lang_weights = page_weights([lg for lg in langs if by_lang.get(lg)])
    classes = {name: i for i, name in enumerate(sorted(families))}
    atomic_write_json(meta / "classes.json", {"class_to_idx": classes}, indent=1)
    atomic_write_json(meta / "families.json", families, indent=1)
    atomic_write_json(
        meta / "attributes.json",
        {
            "family": "see classes.json",
            "category": list(CATEGORIES),
            "weight": [100, 200, 300, 400, 500, 600, 700, 800, 900],
            "bold": "weight >= 600",
            "italic": [False, True],
            "underline": ["none", "single", "double"],
            "strikethrough": [False, True],
            "handwritten": [False, True],
            "highlight": [None, *HIGHLIGHT_COLORS],
            "color": list(COLOR_NAMES),
        },
        indent=1,
    )
    weights = _family_weights(set(families), {font_traits(str(p)).family for p in doc_paths})
    print(f"  sampling weights: {', '.join(f'{k} x{v}' for k, v in sorted(weights.items()) if v > 1)}")
    for split, n in (("train", args.num_train), ("val", args.num_val)):
        rows = _plan(n, families, lang_weights, random.Random(SEED + (split == "val")), weights)
        lines = ["\t".join(map(str, r)) for r in rows]
        (meta / f"{split}_plan.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    n_lang = Counter(len(f["languages"]) for f in families.values())
    print(
        f"{len(families)} families ({sum(len(f['variants']) for f in families.values())} faces) | "
        f"categories {dict(Counter(f['category'] for f in families.values()))} | "
        f"families per language: min {min(sum(lg in f['languages'] for f in families.values()) for lg in langs)}"
    )
    print(f"plan: {args.num_train:,} train / {args.num_val:,} val crops | families covering >1 language: "
          f"{sum(v for k, v in n_lang.items() if k > 1)}")  # fmt: skip


# =============================================================================
# render
# =============================================================================


def _config(args) -> GenerationConfig:
    return GenerationConfig.flat(
        task="recognition",
        output_dir=str(args.out),
        num_workers=args.workers,
        bg_image_dir=args.bg_dir,
        output_jpeg=not args.png,
        output_jpeg_quality=JPEG_QUALITY,
        font_size_range=(18, 56),  # the weight and the serifs have to be visible
        bold_prob=0.0,  # the face's own weight is the label
        outline_prob=0.0,
        perspective_prob=0.1,  # a strong skew would look like an italic
        grayscale_prob=0.1,  # colour is a label; most crops keep it
        bitonal_prob=0.02,
        # Generated designs carry stripes and bands; one through a word reads as a
        # strike-out the label does not have. Ruled paper stays (lines across the whole
        # crop are what an underline is *not*).
        procedural_bg_prob=0.1,
        # Always some paper around the word: an underline or strike-out spans the text,
        # a ruled line on the paper spans the crop - without a margin they look the same.
        margin_prob=1.0,
        margin_range=(0.06, 0.3),
        context_prob=CONTEXT_PROB,  # the neighbouring lines only: no rules (see generate_styled)
    )


class StyleWorker(Worker):
    """Renders one styled crop; the record is the crop's style label."""

    def __init__(self, cfg: GenerationConfig, meta: str):
        meta_dir = Path(meta)
        self.font_dir = meta_dir / "fonts"
        self.selector = ManifestFontSelector(self.font_dir, handwriting=False)
        self.gen = TextImageGenerator(cfg, font_selector=self.selector)
        manifest = json.loads((self.font_dir / "fonts.json").read_text(encoding="utf-8"))
        self.chars = {name: set(info["chars"]) for name, info in manifest["fonts"].items()}
        self.families = json.loads((meta_dir / "families.json").read_text(encoding="utf-8"))
        self.pools: dict[str, dict[str, list[str]]] = {"train": {}, "val": {}}
        for f in (meta_dir / "pools").glob("*.txt"):
            lang, split = f.stem.rsplit(".", 1)
            self.pools[split][lang] = f.read_text(encoding="utf-8").split("\n")
        self.short = {
            split: {lang: [w for w in words if 0 < len(w) <= SHORT_MAX_LEN] for lang, words in pools.items()}
            for split, pools in self.pools.items()
        }
        self.save = ("JPEG", {"quality": cfg.core.output_jpeg_quality}) if cfg.core.output_jpeg else ("PNG", {})

    def _text(self, lang: str, split: str, rng: random.Random) -> str:
        """One word, as docTR's detector boxes it (a space-free run for Thai, CJK ...).

        Over-long entries are skipped rather than cut: a cut can split a cluster.
        """
        pool = self.pools[split].get(lang) or self.pools["train"][lang]
        short = self.short[split].get(lang) or self.short["train"].get(lang)
        if short and rng.random() < SHORT_SHARE:
            pool = short
        for _ in range(20):
            word = rng.choice(pool)
            if MIN_TEXT_LEN <= len(word) <= MAX_TEXT_LEN and not any(c.isspace() for c in word):
                return word
        return ""

    @staticmethod
    def _spec(weight: int | None, rng: random.Random, handwritten: bool = False, written: bool = False) -> StyleSpec:
        underline = rng.choices(list(UNDERLINE_PRIOR), weights=list(UNDERLINE_PRIOR.values()))[0]
        highlight = rng.choice(list(HIGHLIGHT_COLORS)) if rng.random() < HIGHLIGHT_PROB else None
        colored = rng.random() < COLORED_PROB
        hue = INK_HUES[rng.choice(list(INK_HUES))] if colored else None
        if handwritten and rng.random() < HANDWRITTEN_BLUE_PROB:
            colored, hue = True, INK_HUES["blue"]
        if handwritten:
            hand = rng.uniform(0.4, 1.0) if written or rng.random() < HAND_PROB else 0.0
        else:
            hand = rng.uniform(0.15, 0.35) if rng.random() < PRINTED_WARP_PROB else 0.0
        return StyleSpec(
            weight=weight,
            decorations=Decorations(underline=underline, strikethrough=rng.random() < STRIKE_PROB),
            highlight=HIGHLIGHT_COLORS[highlight] if highlight else None,
            ink_hue=hue,
            neutral=not colored,
            hand=hand,
        )

    def render(self, payload, path):
        """Render ``(family, file, weight, lang, seed, split)``; the record is its label."""
        family, file, weight, lang, seed, split = payload
        rng = random.Random(seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        font_path = str(self.font_dir / file)
        chars = self.chars[file]
        handwritten = bool(self.families[family].get("handwritten", False))
        typeset = self.families[family].get("typeset", False) and rng.random() < TYPESET_PRINTED_PROB
        handwritten = handwritten and not typeset  # a script set as type (a logo, a certificate) is printed
        upper = rng.random() < UPPER_PROB[handwritten]
        for _ in range(30):  # a text this exact face inks and shapes cleanly
            text = self._text(lang, split, rng)
            if upper and text.upper() != text and set(text.upper()) - {" "} <= chars:
                text = text.upper()
            if (
                text
                and set(text) - {" "} <= chars
                and shows_script(text, lang)
                and self.selector.shaping.ok(text, font_path)
            ):
                break
        else:
            return None
        traits = font_traits(font_path)
        weight = int(weight) if traits.weight_range else traits.weight
        written = handwritten and self.families[family].get("typeset", False)  # written: always by a hand
        spec = self._spec(weight if traits.weight_range else None, rng, handwritten, written)
        result = self.gen.generate_styled(text, font_path, spec)
        if result is None:
            return None
        image, info = result
        image.save(path, self.save[0], **self.save[1])
        highlight = next((k for k, v in HIGHLIGHT_COLORS.items() if v == spec.highlight), None)
        style_name = weight_name(weight) + (" Italic" if traits.italic else "")
        return {
            "text": text,
            "lang": lang,
            "family": family,
            "category": self.families[family]["category"],
            "font": f"{family} {style_name.replace('Regular Italic', 'Italic')}",
            "weight": weight,
            "bold": weight >= 600,
            "italic": traits.italic,
            "underline": ("none", "single", "double")[spec.decorations.underline],
            "strikethrough": spec.decorations.strikethrough,
            "highlight": highlight,
            "color": info["color"],
            "handwritten": handwritten,
        }


def _read_plan(path: Path, split: str) -> list[tuple]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            family, file, weight, lang, seed = line.split("\t")
            rows.append((family, file, int(weight), lang, int(seed), split))
    return rows


def _finish_part(part: Path, final: Path, labels: dict) -> None:
    atomic_write_json(part / "labels.json", dict(sorted(labels.items())))
    (part / "progress.jsonl").unlink(missing_ok=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(part, final)


def render(args) -> None:
    """Render val and every unfinished train shard (resumable)."""
    require_harfbuzz()
    out, meta = Path(args.out), Path(args.out, "meta")
    if not (meta / "train_plan.tsv").exists():
        sys.exit("Run `prepare` first.")
    train, val = _read_plan(meta / "train_plan.tsv", "train"), _read_plan(meta / "val_plan.tsv", "val")
    cfg = _config(args)
    SyntheticDatasetGenerator(cfg).resolve_backgrounds()
    ext = "png" if args.png else "jpg"
    jobs = []
    if not (out / "val" / "labels.json").exists():
        jobs.append((val, out / "val", out / "_partial" / "val"))
    for s, start in enumerate(range(0, len(train), args.shard_size)):
        final = out / "train" / f"shard_{s:04d}"
        if not (final / "labels.json").exists():
            jobs.append((train[start : start + args.shard_size], final, out / "_partial" / final.name))
    if not jobs:
        print("Nothing to do - all shards are complete.")
    else:
        progress = Progress(sum(len(j[0]) for j in jobs))
        print(f"Rendering {progress.total:,} crops in {len(jobs)} part(s) with {args.workers} workers ...")
        with make_pool(args.workers, StyleWorker, (cfg, str(meta))) as pool:
            for rows, final, part in jobs:
                width = max(6, len(str(len(rows))))
                items = [(f"{i:0{width}d}.{ext}", row) for i, row in enumerate(rows)]
                labels = render_part(pool, items, part, CHUNK, progress, final.name)
                _finish_part(part, final, labels)
                print(f"\n  -> {final}: {len(labels):,} images, {len(rows) - len(labels)} dropped", flush=True)
        shutil.rmtree(out / "_partial", ignore_errors=True)
        print(f"Done in {(time.time() - progress.t0) / 3600:.2f} h.")
    report(out)


def _labels(out: Path) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {"train": [], "val": []}
    for split, folders in (("val", [out / "val"]), ("train", sorted((out / "train").glob("shard_*")))):
        for folder in folders:
            if (folder / "labels.json").exists():
                found[split] += json.loads((folder / "labels.json").read_text(encoding="utf-8")).values()
    return found


def report(out: Path) -> None:
    """Class balance and attribute shares of the rendered labels."""
    labels = _labels(out)
    recs = labels["train"]
    if not recs:
        return
    n = len(recs)
    fam = Counter(r["family"] for r in recs)
    n_langs = len({r["lang"] for r in recs})
    print(f"\ntrain {n:,} / val {len(labels['val']):,} crops | {len(fam)} families, "
          f"{min(fam.values())}-{max(fam.values())} crops each | {n_langs} languages")  # fmt: skip
    for key in ("bold", "italic", "underline", "strikethrough", "highlight", "color", "category"):
        shares = Counter(str(r[key]) for r in recs)
        print(f"  {key:13s} " + "  ".join(f"{k} {v / n:.1%}" for k, v in shares.most_common()))
    weights = Counter(r["weight"] for r in recs)
    print("  weight        " + "  ".join(f"{k} {v / n:.1%}" for k, v in sorted(weights.items())))


# =============================================================================
# preview
# =============================================================================


def preview(args) -> Path:
    """A contact sheet of rendered crops with their labels (``OUT/preview.jpg``)."""
    out = Path(args.out)
    folders = [out / "val", *sorted((out / "train").glob("shard_*"))]
    folder = next((f for f in folders if (f / "labels.json").exists()), None)
    if folder is None:
        sys.exit("Nothing rendered yet - run `render` first.")
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    names = rng.sample(sorted(labels), min(args.samples, len(labels)))
    ui_path = next(iter(sorted((out / "meta" / "fonts").glob("*Inter*"))), None)
    ui = ImageFont.truetype(str(ui_path), 14) if ui_path else ImageFont.load_default()
    tiles = []
    for name in names:
        r = labels[name]
        img = Image.open(folder / "images" / name).convert("RGB")
        img = img.resize((max(1, int(img.width * 56 / img.height)), 56))
        img = img if img.width <= 460 else img.resize((460, 56))
        marks = [r["font"], r["color"]]
        marks += [f"underline {r['underline']}"] if r["underline"] != "none" else []
        marks += ["strike"] if r["strikethrough"] else []
        marks += [f"highlight {r['highlight']}"] if r["highlight"] else []
        tile = Image.new("RGB", (470, 92), (255, 255, 255))
        tile.paste(img, (5, 5))
        ImageDraw.Draw(tile).text((5, 66), " | ".join(marks), fill=(40, 70, 180), font=ui)
        tiles.append(tile)
    cols = 4
    sheet = Image.new("RGB", (cols * 474, ((len(tiles) + cols - 1) // cols) * 96), (225, 228, 233))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 474, (i // cols) * 96))
    target = out / "preview.jpg"
    sheet.save(target, quality=90)
    return target


def main(argv: list[str] | None = None) -> None:
    """Command line entry point (``python -m generator.recipes.font_style``)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "render", "all", "preview", "report"])
    p.add_argument("--out", required=True, help="dataset directory")
    p.add_argument("--languages", default="all", help="preset (european, multilingual, all) or codes: de,fr,ru")
    p.add_argument("--num-train", type=int, default=NUM_TRAIN)
    p.add_argument("--num-val", type=int, default=NUM_VAL)
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--font-src", default="fonts_v1", help="unzipped fonts_v1 release (downloaded if missing)")
    p.add_argument("--cache", default=".recipe_cache", help="corpora, extra fonts and the font scan")
    p.add_argument("--bg-dir", default=None, help="background images (default: the curated download)")
    p.add_argument("--offline", action="store_true", help="never download; use cached corpora and fonts only")
    p.add_argument("--png", action="store_true", help="PNG instead of JPEG")
    p.add_argument("--samples", type=int, default=24, help="preview: crops on the sheet")
    p.add_argument("--seed", type=int, default=0, help="preview: which crops")
    args = p.parse_args(argv)
    if args.step in ("prepare", "all"):
        prepare(args)
    if args.step in ("render", "all"):
        render(args)
    if args.step == "report":
        report(Path(args.out))
    if args.step == "preview":
        print(preview(args))


if __name__ == "__main__":
    main()
