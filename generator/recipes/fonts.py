# Copyright (C) 2021-2026, Felix Dittrich.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Font collection, vetting and per-language font assignment for the recipes.

Every font is scanned once with HarfBuzz:

* **inked characters** - codepoints whose glyph actually draws something. A cmap
  entry pointing at an empty glyph would otherwise produce a crop whose label
  names a character the image does not show.
* **complex scripts it can shape** - Arabic, Indic and South-East Asian scripts
  need the font's GSUB rules; without them letters come out unjoined and
  conjuncts as bare halants.
* **lowercase drawn as capitals** - all-caps display and marker faces (Koulen,
  Permanent Marker) draw 'a' as 'A'. Their Latin / Cyrillic / Greek lowercase
  letters do not count as inked, so a lowercase label is never shown in capitals.

A font *serves* a language when it inks every letter, mark and digit of that
language's own script (plus the shaping rules, for complex scripts). Rendering
then only uses a language's own fonts, so a typeface is never seen dropping a
diacritic it cannot draw - the model would learn "this typeface => no ő".
"""

import json
import os
import random
import shutil
import sys
import unicodedata
import urllib.parse
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..components.font_downloader import FontDownloader
from ..components.font_selector import FontSelector
from ..components.shaping import HAS_HARFBUZZ
from ..components.vocabs import VOCABS
from .corpus import http_get
from .languages import COMPLEX_SCRIPT_TAGS, LANGUAGES, allowed_scripts, script_of

if HAS_HARFBUZZ:
    import uharfbuzz as hb

__all__ = [
    "collect_fonts",
    "doc_fonts",
    "DOC_FONTS",
    "DOC_FONT_ARCHIVES",
    "scan_fonts",
    "assign_fonts",
    "write_font_dir",
    "ManifestFontSelector",
    "ReferenceShaper",
    "require_harfbuzz",
]

FONTS_V1_URL = "https://github.com/felixdittrich92/docTR-Synth-Generator/releases/download/v0.0.1/fonts_v1.zip"

# google/fonts (OFL) faces for scripts fonts_v1 covers thinly or not at all: it has no
# simplified-Chinese face, no Sundanese face, only ~6 faces that can set Chinese/Japanese
# and single digits of faces for Hebrew, Arabic, Ethiopic and most Indic scripts.
EXTRA_FONTS = [
    # Chinese (simplified)
    "notosanssc/NotoSansSC[wght].ttf", "notoserifsc/NotoSerifSC[wght].ttf",
    "zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf", "zcoolqingkehuangyou/ZCOOLQingKeHuangYou-Regular.ttf",
    "zcoolkuaile/ZCOOLKuaiLe-Regular.ttf", "mashanzheng/MaShanZheng-Regular.ttf",
    "zhimangxing/ZhiMangXing-Regular.ttf", "longcang/LongCang-Regular.ttf",
    "liujianmaocao/LiuJianMaoCao-Regular.ttf",
    # Japanese
    "notosansjp/NotoSansJP[wght].ttf", "notoserifjp/NotoSerifJP[wght].ttf",
    "zenmarugothic/ZenMaruGothic-Regular.ttf", "zenkakugothicnew/ZenKakuGothicNew-Regular.ttf",
    "zenoldmincho/ZenOldMincho-Regular.ttf", "sawarabimincho/SawarabiMincho-Regular.ttf",
    "shipporimincho/ShipporiMincho-Regular.ttf", "bizudpgothic/BIZUDPGothic-Regular.ttf",
    "bizudpmincho/BIZUDPMincho-Regular.ttf", "kleeone/KleeOne-Regular.ttf", "kiwimaru/KiwiMaru-Regular.ttf",
    "mplusrounded1c/MPLUSRounded1c-Regular.ttf", "hinamincho/HinaMincho-Regular.ttf",
    "yujisyuku/YujiSyuku-Regular.ttf", "rocknrollone/RocknRollOne-Regular.ttf",
    "dotgothic16/DotGothic16-Regular.ttf", "reggaeone/ReggaeOne-Regular.ttf",
    # Korean
    "notosanskr/NotoSansKR[wght].ttf", "notoserifkr/NotoSerifKR[wght].ttf",
    "nanumgothic/NanumGothic-Regular.ttf", "nanummyeongjo/NanumMyeongjo-Regular.ttf",
    "nanumpenscript/NanumPenScript-Regular.ttf", "blackhansans/BlackHanSans-Regular.ttf",
    "dohyeon/DoHyeon-Regular.ttf", "gowundodum/GowunDodum-Regular.ttf", "gowunbatang/GowunBatang-Regular.ttf",
    "jua/Jua-Regular.ttf", "songmyung/SongMyung-Regular.ttf", "gothica1/GothicA1-Regular.ttf",
    "ibmplexsanskr/IBMPlexSansKR-Regular.ttf",
    # Khmer
    "notosanskhmer/NotoSansKhmer[wdth,wght].ttf", "notoserifkhmer/NotoSerifKhmer[wdth,wght].ttf",
    "battambang/Battambang-Regular.ttf", "hanuman/Hanuman[wght].ttf", "moul/Moul-Regular.ttf",
    "bokor/Bokor-Regular.ttf", "content/Content-Regular.ttf", "dangrek/Dangrek-Regular.ttf",
    "freehand/Freehand-Regular.ttf", "kantumruypro/KantumruyPro[wght].ttf", "koulen/Koulen-Regular.ttf",
    "nokora/Nokora[wght].ttf", "odormeanchey/OdorMeanChey-Regular.ttf",
    "suwannaphum/Suwannaphum-Regular.ttf", "taprom/Taprom-Regular.ttf",
    # Myanmar, Javanese, Sundanese
    "padauk/Padauk-Regular.ttf", "notoserifmyanmar/NotoSerifMyanmar-Regular.ttf",
    "notosansmyanmar/NotoSansMyanmar[wdth,wght].ttf",
    "notosansjavanese/NotoSansJavanese[wght].ttf", "notosanssundanese/NotoSansSundanese[wght].ttf",
    # Hebrew
    "notosanshebrew/NotoSansHebrew[wdth,wght].ttf", "notoserifhebrew/NotoSerifHebrew[wdth,wght].ttf",
    "notorashihebrew/NotoRashiHebrew[wght].ttf", "davidlibre/DavidLibre-Regular.ttf",
    "frankruhllibre/FrankRuhlLibre[wght].ttf", "heebo/Heebo[wght].ttf", "assistant/Assistant[wght].ttf",
    "rubik/Rubik[wght].ttf", "secularone/SecularOne-Regular.ttf", "suezone/SuezOne-Regular.ttf",
    "bellefair/Bellefair-Regular.ttf", "varelaround/VarelaRound-Regular.ttf",
    # Arabic script (naskh, kufi, nastaliq-ish and modern sans)
    "notosansarabic/NotoSansArabic[wdth,wght].ttf", "notonaskharabic/NotoNaskhArabic[wght].ttf",
    "notokufiarabic/NotoKufiArabic[wght].ttf", "amiri/Amiri-Regular.ttf", "cairo/Cairo[slnt,wght].ttf",
    "tajawal/Tajawal-Regular.ttf", "almarai/Almarai-Regular.ttf", "elmessiri/ElMessiri[wght].ttf",
    "lateef/Lateef-Regular.ttf", "scheherazadenew/ScheherazadeNew-Regular.ttf",
    "markazitext/MarkaziText[wght].ttf", "reemkufi/ReemKufi[wght].ttf", "harmattan/Harmattan-Regular.ttf",
    # Devanagari
    "notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf",
    "notoserifdevanagari/NotoSerifDevanagari[wdth,wght].ttf",
    "tirodevanagarimarathi/TiroDevanagariMarathi-Regular.ttf", "hind/Hind-Regular.ttf",
    "mukta/Mukta-Regular.ttf", "poppins/Poppins-Regular.ttf", "rozhaone/RozhaOne-Regular.ttf",
    "baloo2/Baloo2[wght].ttf", "khand/Khand-Regular.ttf", "teko/Teko[wght].ttf",
    "yatraone/YatraOne-Regular.ttf", "kalam/Kalam-Regular.ttf",
    # Bengali, Gujarati, Gurmukhi, Odia
    "notosansbengali/NotoSansBengali[wdth,wght].ttf", "notoserifbengali/NotoSerifBengali[wdth,wght].ttf",
    "hindsiliguri/HindSiliguri-Regular.ttf",
    "notosansgujarati/NotoSansGujarati[wdth,wght].ttf", "notoserifgujarati/NotoSerifGujarati[wght].ttf",
    "hindvadodara/HindVadodara-Regular.ttf", "shrikhand/Shrikhand-Regular.ttf",
    "notosansgurmukhi/NotoSansGurmukhi[wdth,wght].ttf", "notoserifgurmukhi/NotoSerifGurmukhi[wght].ttf",
    "baloopaaji2/BalooPaaji2[wght].ttf",
    "notosansoriya/NotoSansOriya[wdth,wght].ttf", "notoseriforiya/NotoSerifOriya[wght].ttf",
    "baloobhaina2/BalooBhaina2[wght].ttf",
    # Tamil, Telugu, Kannada, Malayalam, Sinhala
    "notosanstamil/NotoSansTamil[wdth,wght].ttf", "notoseriftamil/NotoSerifTamil[wdth,wght].ttf",
    "hindmadurai/HindMadurai-Regular.ttf", "catamaran/Catamaran[wght].ttf",
    "notosanstelugu/NotoSansTelugu[wdth,wght].ttf", "notoseriftelugu/NotoSerifTelugu[wght].ttf",
    "hindguntur/HindGuntur-Regular.ttf", "ramabhadra/Ramabhadra-Regular.ttf", "gidugu/Gidugu-Regular.ttf",
    "notosanskannada/NotoSansKannada[wdth,wght].ttf", "notoserifkannada/NotoSerifKannada[wght].ttf",
    "baloochettan2/BalooChettan2[wght].ttf",
    "notosansmalayalam/NotoSansMalayalam[wdth,wght].ttf",
    "notoserifmalayalam/NotoSerifMalayalam[wght].ttf", "gayathri/Gayathri-Regular.ttf",
    "manjari/Manjari-Regular.ttf", "chilanka/Chilanka-Regular.ttf",
    "notosanssinhala/NotoSansSinhala[wdth,wght].ttf", "notoserifsinhala/NotoSerifSinhala[wdth,wght].ttf",
    "abhayalibre/AbhayaLibre-Regular.ttf", "gemunulibre/GemunuLibre[wght].ttf",
    "yaldevicolombo/YaldeviColombo-Regular.ttf",
    # Thai, Lao
    "notosansthai/NotoSansThai[wdth,wght].ttf", "notoserifthai/NotoSerifThai[wdth,wght].ttf",
    "kanit/Kanit-Regular.ttf", "sarabun/Sarabun-Regular.ttf", "prompt/Prompt-Regular.ttf",
    "mitr/Mitr-Regular.ttf", "chonburi/Chonburi-Regular.ttf", "charmonman/Charmonman-Regular.ttf",
    "taviraj/Taviraj-Regular.ttf", "baijamjuree/BaiJamjuree-Regular.ttf", "k2d/K2D-Regular.ttf",
    "maitree/Maitree-Regular.ttf",
    "notosanslao/NotoSansLao[wdth,wght].ttf", "notoseriflao/NotoSerifLao[wdth,wght].ttf",
    "phetsarath/Phetsarath-Regular.ttf",
    # Armenian, Georgian, Ethiopic
    "notosansarmenian/NotoSansArmenian[wdth,wght].ttf",
    "notoserifarmenian/NotoSerifArmenian[wdth,wght].ttf",
    "notosansgeorgian/NotoSansGeorgian[wdth,wght].ttf",
    "notoserifgeorgian/NotoSerifGeorgian[wdth,wght].ttf",
    "notosansethiopic/NotoSansEthiopic[wdth,wght].ttf",
    "notoserifethiopic/NotoSerifEthiopic[wdth,wght].ttf", "abyssinicasil/AbyssinicaSIL-Regular.ttf",
    # Tibetan, Thaana, Syriac, N'Ko, Cherokee, Canadian syllabics, Ol Chiki, Meetei Mayek, Tifinagh
    "jomolhari/Jomolhari-Regular.ttf", "notoseriftibetan/NotoSerifTibetan[wght].ttf",
    "notosansthaana/NotoSansThaana[wght].ttf",
    "notosanssyriac/NotoSansSyriac[wght].ttf", "notosanssyriaceastern/NotoSansSyriacEastern[wght].ttf",
    "notosanssyriacwestern/NotoSansSyriacWestern[wght].ttf",
    "notosansnko/NotoSansNKo-Regular.ttf", "notosanscherokee/NotoSansCherokee[wght].ttf",
    "notosanscanadianaboriginal/NotoSansCanadianAboriginal[wght].ttf",
    "notosansolchiki/NotoSansOlChiki[wght].ttf", "notosansmeeteimayek/NotoSansMeeteiMayek[wght].ttf",
    "notosanstifinagh/NotoSansTifinagh-Regular.ttf",
    # Latin with the IPA letters of African orthographies (ɛ ɔ ŋ ɖ ɣ ʋ ɓ ɗ ƴ) and pinyin tone marks
    "notosans/NotoSans[wdth,wght].ttf", "notoserif/NotoSerif[wdth,wght].ttf", "andika/Andika-Regular.ttf",
    "gentiumbookplus/GentiumBookPlus-Regular.ttf", "charissil/CharisSIL-Regular.ttf",
    # check boxes, bullets, arrows and maths of the shared signs
    "notosanssymbols/NotoSansSymbols[wght].ttf", "notosanssymbols2/NotoSansSymbols2-Regular.ttf",
    "notosansmath/NotoSansMath-Regular.ttf",
]  # fmt: skip
_GOOGLE_FONTS_RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl/"

# Fallback for languages whose own-script letter set no face covers completely: keep
# faces that render this share of the language's text (by character occurrence).
OCCURRENCE_COVERAGE = 0.995
# Letters rarer than this share of a language's characters need not be in every face.
RARE_LETTER_SHARE = 2e-4
# Below this many full-coverage faces, the occurrence rule is used as well.
MIN_FONTS_PER_LANGUAGE = 3
_SCAN_VERSION = 3  # 2: shaping rules of Tibetan, Syriac, N'Ko and Meetei Mayek; 3: caps-only lowercase
_INKLESS = {"Zs", "Zl", "Zp", "Cc", "Cf"}
# Lowercase / capital pairs whose shapes differ in an ordinary face: a face drawing most of them alike draws the
# script's lowercase as capitals (all-caps display and marker faces, unicase faces)
CASE_PAIRS = {
    "LATIN": "aA bB dD eE gG hH nN qQ rR tT",
    "CYRILLIC": "аА бБ еЕ рР уУ дД фФ",
    "GREEK": "αΑ βΒ εΕ ηΗ ρΡ νΝ",
}
# A pair is drawn alike when the lowercase glyph matches its capital (IoU of the size-normalised ink) by at least
# CASE_SAME_IOU and clearly better than another capital (placeholder faces draw every letter the same)
CASE_SAME_IOU = 0.7
CASE_MARGIN = 0.2
# Share of the pairs a face must draw alike to count as caps-only (1,197 scanned faces: caps-only 1.0, others <= 0.71)
CASE_ALIKE_SHARE = 0.8


def require_harfbuzz() -> None:
    """Exit with an explanation when the recipes cannot verify shaping."""
    from PIL import features

    problems = []
    if not HAS_HARFBUZZ:
        problems.append('uharfbuzz is missing: pip install "doctr-synth-generator[recipes]"')
    if not features.check("raqm"):
        problems.append(
            "Pillow has no libraqm - Arabic, Hebrew and every Indic script would be shaped wrong.\n"
            "  Install libraqm/libfribidi (e.g. apt install libraqm0 libfribidi0) and check PIL.features.check('raqm')."
        )
    if problems:
        sys.exit(
            "Cannot build a dataset whose images are guaranteed to match their labels:\n  " + "\n  ".join(problems)
        )


# -----------------------------------------------------------------------------
# Collection
# -----------------------------------------------------------------------------


# The faces most documents are set in, or metric-compatible clones of them, under free
# licenses: Times (Tinos, TeX Gyre Termes), Helvetica (TeX Gyre Heros), Courier (Cousine),
# Cambria (Caladea), Palatino (TeX Gyre Pagella), Bookman (TeX Gyre Bonum), Century
# Schoolbook (TeX Gyre Schola), Verdana-like DejaVu Sans, Comic Sans (Comic Neue) and the
# Computer Modern of LaTeX papers (Latin Modern). Without them the classifier never sees the
# faces of most real pages, and names the closest look-alike of another script instead.
_FACES = ("Regular", "Bold", "Italic", "BoldItalic")
DOC_FONTS = [
    *((family, f"{name}-{face}.ttf") for family, name in (("tinos", "Tinos"), ("cousine", "Cousine"),
                                                           ("caladea", "Caladea"), ("comicneue", "ComicNeue"))
      for face in _FACES),
]  # fmt: skip
# Fonts outside Google Fonts: (archive URL, members) - TeX Gyre and Latin Modern (GUST font
# license), DejaVu (Bitstream Vera license).
DOC_FONT_ARCHIVES = [
    ("https://mirrors.ctan.org/fonts/tex-gyre.zip",
     [f"tex-gyre/opentype/texgyre{name}-{face}.otf" for name in ("termes", "heros", "pagella", "bonum", "schola")
      for face in ("regular", "bold", "italic", "bolditalic")]),
    ("https://mirrors.ctan.org/fonts/lm.zip",
     [f"lm/fonts/opentype/public/lm/{name}.otf" for name in (
         "lmroman10-regular", "lmroman10-bold", "lmroman10-italic", "lmroman10-bolditalic",
         "lmsans10-regular", "lmsans10-bold", "lmsans10-oblique", "lmsans10-boldoblique",
         "lmmono10-regular", "lmmono10-italic")]),
    ("https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.zip",
     [f"dejavu-fonts-ttf-2.37/ttf/{name}.ttf" for name in (
         "DejaVuSans", "DejaVuSans-Bold", "DejaVuSans-Oblique", "DejaVuSans-BoldOblique",
         "DejaVuSansMono", "DejaVuSansMono-Bold", "DejaVuSansMono-Oblique", "DejaVuSansMono-BoldOblique")]),
]  # fmt: skip


def doc_fonts(cache: Path, offline: bool) -> list[Path]:
    """The :data:`DOC_FONTS` and :data:`DOC_FONT_ARCHIVES` faces (downloaded once into ``cache/doc_fonts``)."""
    folder = cache / "doc_fonts"
    folder.mkdir(parents=True, exist_ok=True)
    downloader = FontDownloader(cache_dir=str(folder), enabled=not offline)
    out = []
    for family, filename in DOC_FONTS:
        local = folder / f"{family}__{filename}"
        path = str(local) if local.exists() else (downloader._download(family, filename) if not offline else None)
        if path:
            out.append(Path(path))
    for url, members in DOC_FONT_ARCHIVES:
        missing = [m for m in members if not (folder / m.rsplit("/", 1)[-1]).exists()]
        archive = folder / url.rsplit("/", 1)[-1]
        if missing and not archive.exists() and not offline:
            data = http_get(url, timeout=600)
            if data:
                archive.write_bytes(data)
            else:
                print(f"  WARNING: could not download {url}")
        if missing and archive.exists():
            with zipfile.ZipFile(archive) as z:
                for member in missing:
                    (folder / member.rsplit("/", 1)[-1]).write_bytes(z.read(member))
        out += [folder / m.rsplit("/", 1)[-1] for m in members if (folder / m.rsplit("/", 1)[-1]).exists()]
    return out


def collect_fonts(font_src: Path, extra_dir: Path, download_extra: bool = True) -> list[Path]:
    """All candidate font files: ``fonts_v1`` (downloaded if missing) + :data:`EXTRA_FONTS` + the document fonts
    (:data:`DOC_FONTS`, cached next to ``extra_dir``)."""
    if not font_src.exists():
        print(f"Downloading fonts_v1 -> {font_src} ...")
        data = http_get(FONTS_V1_URL, timeout=600)
        if not data:
            sys.exit(f"Could not download fonts_v1 ({FONTS_V1_URL}); download it manually and pass --font-src")
        zpath = font_src.with_suffix(".zip")
        zpath.write_bytes(data)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(font_src)
    extra_dir.mkdir(parents=True, exist_ok=True)
    if download_extra:
        for rel in EXTRA_FONTS:
            dst = extra_dir / rel.split("/")[-1].replace("[", "_").replace("]", "").replace(",", "_")
            if not dst.exists():
                data = http_get(_GOOGLE_FONTS_RAW + urllib.parse.quote(rel), timeout=600)
                if data:
                    dst.write_bytes(data)
                else:
                    print(f"  WARNING: could not download {rel}")
    files = list(font_src.rglob("*")) + list(extra_dir.iterdir()) + doc_fonts(extra_dir.parent, not download_extra)
    return sorted(p for p in files if p.is_file() and p.suffix.lower() in (".ttf", ".otf"))


# -----------------------------------------------------------------------------
# Scanning
# -----------------------------------------------------------------------------


def _scan_one(path: Path) -> dict | None:
    """Inked characters and shapeable complex scripts of one font file."""
    try:
        face = hb.Face(hb.Blob.from_file_path(str(path)))
        font = hb.Font(face)
        inked = []
        for cp in face.unicodes:
            ch = chr(cp)
            if unicodedata.category(ch) in _INKLESS:
                inked.append(ch)  # spaces/format characters draw nothing by design
                continue
            gid = font.get_nominal_glyph(cp)
            ext = font.get_glyph_extents(gid) if gid else None
            if ext and ext.width and ext.height:
                inked.append(ch)
        tags = set(face.get_table_script_tags("GSUB"))
        complex_ok = sorted(s for s, need in COMPLEX_SCRIPT_TAGS.items() if tags & need)
        caps_only = caps_only_scripts(path, set(inked))
        # A lowercase letter drawn as its capital is not drawn: the face is never chosen for a lowercase label of that
        # script (its crop would show capitals under a lowercase label), only for capitals, digits and symbols
        inked = [c for c in inked if not (c.islower() and c.upper() != c and script_of(c) in caps_only)]
        return {"chars": "".join(inked), "complex": complex_ok}
    except Exception:
        return None


def _ink(font, ch: str, size: int = 64):
    """Binary ink of ``ch``, cropped to its bounding box and resized to 24x24 (None if it draws nothing)."""
    from PIL import Image, ImageDraw

    img = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(img).text((size // 2, size // 4), ch, font=font, fill=255)
    a = np.asarray(img) > 127
    ys, xs = np.where(a)
    if len(xs) < 10:
        return None
    crop = Image.fromarray((a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] * 255).astype(np.uint8))
    return np.asarray(crop.resize((24, 24), Image.Resampling.BILINEAR)) > 127


def _iou(a, b) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def caps_only_scripts(path: str | Path, chars: set[str]) -> set[str]:
    """Scripts (of :data:`CASE_PAIRS`) whose lowercase letters the face draws as capitals.

    Shapes are compared size-normalised, so small caps count as capitals too. Needs at least 4 pairs the face inks.
    """
    from PIL import ImageFont

    try:
        font = ImageFont.truetype(str(path), 64)
    except OSError:
        return set()
    out = set()
    for script, pairs in CASE_PAIRS.items():
        pairs_ = [p for p in pairs.split() if p[0] in chars and p[1] in chars]
        if len(pairs_) < 4:
            continue
        inks = [(_ink(font, p[0]), _ink(font, p[1])) for p in pairs_]
        inks = [(lo, ca) for lo, ca in inks if lo is not None and ca is not None]
        if len(inks) < 4:
            continue
        alike = 0
        for i, (low, cap) in enumerate(inks):
            other = inks[(i + 1) % len(inks)][1]  # another capital of the same face
            own = _iou(low, cap)
            alike += own >= CASE_SAME_IOU and own - _iou(low, other) >= CASE_MARGIN
        if alike >= CASE_ALIKE_SHARE * len(inks):
            out.add(script)
    return out


def scan_fonts(paths: list[Path], cache_file: Path) -> dict[Path, dict]:
    """Scan every font (cached across builds, keyed by path, size and mtime)."""
    cache: dict = {}
    if cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}
    if cache.get("version") != _SCAN_VERSION:
        cache = {"version": _SCAN_VERSION, "fonts": {}}
    out: dict[Path, dict] = {}
    dirty = False
    for i, p in enumerate(paths, 1):
        st = p.stat()
        key = f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        info = cache["fonts"].get(key)
        if info is None:
            info = _scan_one(p) or {"chars": "", "complex": [], "broken": True}
            cache["fonts"][key] = info
            dirty = True
        if not info.get("broken"):
            out[p] = {"chars": set(info["chars"]), "complex": set(info["complex"])}
        if i % 200 == 0:
            print(f"  scanned {i}/{len(paths)} fonts")
    if dirty:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return out


# -----------------------------------------------------------------------------
# Assignment
# -----------------------------------------------------------------------------


def _own_letters(lang: str) -> set[str]:
    """Letters, marks and digits of the language's own script(s) - what a face must draw."""
    scripts = allowed_scripts(lang)
    own = set()
    for c in VOCABS[LANGUAGES[lang][0]]:
        cat = unicodedata.category(c)
        if cat[0] in "LM" and script_of(c) in scripts:
            own.add(c)
        elif cat == "Nd":
            own.add(c)
    return own


def assign_fonts(
    fonts: dict[Path, dict], char_freq: dict[str, Counter], languages: list[str]
) -> tuple[dict[str, list[Path]], dict[str, str]]:
    """Faces per language, plus the language's letters no face can draw at all.

    A face qualifies when it inks every own-script letter/mark/digit of the language
    and - for complex scripts - carries the script's shaping rules. Scripts whose
    letter set no face covers in full (CJK: tens of thousands of ideographs) fall
    back to faces rendering :data:`OCCURRENCE_COVERAGE` of the language's text.
    """
    out: dict[str, list[Path]] = {}
    impossible: dict[str, str] = {}
    for lang in languages:
        scripts = allowed_scripts(lang)
        need_shaping = scripts & set(COMPLEX_SCRIPT_TAGS)
        shapers = [p for p, f in fonts.items() if need_shaping <= f["complex"]]
        own = _own_letters(lang)
        drawable = set().union(*(fonts[p]["chars"] for p in shapers)) if shapers else set()
        impossible[lang] = "".join(sorted(own - drawable))
        freq = char_freq.get(lang, Counter())
        total = sum(freq.values())
        # Letters a reader meets in real text. A face lacking one of them would only
        # ever be shown without it; archaic or rare letters (Devanagari ॻ, Latin ŉ)
        # are drawn only by the faces that have them, which costs no realism.
        required = {c for c in own & drawable if not total or freq[c] >= RARE_LETTER_SHARE * total}
        full = [p for p in shapers if required <= fonts[p]["chars"]]
        if len(full) < MIN_FONTS_PER_LANGUAGE:
            if total:
                partial = [
                    p
                    for p in shapers
                    if p not in full
                    and sum(n for c, n in freq.items() if c in fonts[p]["chars"]) >= OCCURRENCE_COVERAGE * total
                ]
                full += partial
        out[lang] = full
    return out, impossible


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_font_dir(fonts: dict[Path, dict], lang_fonts: dict[str, list[Path]], font_dir: Path) -> dict[str, list[str]]:
    """Materialise the used faces in ``font_dir`` plus a ``fonts.json`` manifest.

    Returns ``{lang: [file names]}``.
    """
    used = sorted({p for ps in lang_fonts.values() for p in ps})
    names = {p: p.name for p in used}
    if len(set(names.values())) != len(names):  # the same file name from two sources
        names = {p: f"{i:04d}_{p.name}" for i, p in enumerate(used)}
    shutil.rmtree(font_dir, ignore_errors=True)
    font_dir.mkdir(parents=True)
    for p in used:
        _link_or_copy(p, font_dir / names[p])
    by_lang = {lang: [names[p] for p in ps] for lang, ps in lang_fonts.items()}
    manifest = {
        "fonts": {
            names[p]: {"chars": "".join(sorted(fonts[p]["chars"])), "complex": sorted(fonts[p]["complex"])}
            for p in used
        },
        "languages": by_lang,
    }
    (font_dir / "fonts.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return by_lang


# -----------------------------------------------------------------------------
# Selection at render time
# -----------------------------------------------------------------------------


class ReferenceShaper:
    """Shapes a text with one face per complex script that draws the dotted circle U+25CC.

    HarfBuzz marks a broken cluster (a vowel sign on an independent vowel, a sign inside a conjunct) with a dotted
    circle only if the face has one: a few faces do not, and the render check cannot see the broken cluster there.
    A label is checked once here, with a face of its script that has it, whatever face renders the crop.

    Args:
        font_dir: directory written by :func:`write_font_dir`.
    """

    def __init__(self, font_dir: str | Path):
        font_dir = Path(font_dir)
        manifest = json.loads((font_dir / "fonts.json").read_text(encoding="utf-8"))
        self.fonts: dict[str, tuple] = {}
        for name, info in sorted(manifest["fonts"].items()):
            for script in info["complex"]:
                if script in self.fonts:
                    continue
                font = hb.Font(hb.Face(hb.Blob.from_file_path(str(font_dir / name))))
                dotted = font.get_nominal_glyph(0x25CC)
                if dotted:
                    self.fonts[script] = (font, dotted)

    def problem(self, text: str) -> str | None:
        """``"dotted_circle_<SCRIPT>"`` if a cluster of ``text`` is broken, else ``None``."""
        if "\u25cc" in text:
            return None
        scripts = {script_of(c) for c in text if c.isalpha() or unicodedata.category(c)[0] == "M"}
        for script in scripts & set(self.fonts):
            font, dotted = self.fonts[script]
            buf = hb.Buffer()
            buf.add_str(text)
            buf.guess_segment_properties()
            hb.shape(font, buf, {})
            if any(info.codepoint == dotted for info in buf.glyph_infos):
                return f"dotted_circle_{script}"
        return None


class ManifestFontSelector(FontSelector):
    """:class:`FontSelector` over a vetted font directory with a per-language restriction.

    Character support comes from ``fonts.json`` (inked glyphs only, no font parsing at
    start-up). Set :attr:`language` before each sample: candidates are then that
    language's faces first, and any face covering the text otherwise (numbers and
    punctuation, or English words on a non-Latin page). A face is never used for a
    complex script it has no shaping rules for, and every choice is confirmed by
    HarfBuzz (see :class:`~generator.components.shaping.ShapingChecker`).

    Args:
        font_dir: directory written by :func:`write_font_dir`.
        verify_shaping: shape each text before accepting a face.
        handwriting: allow downloading handwriting faces (detection forms).
        cache_dir: where downloaded handwriting faces are cached.
    """

    def __init__(
        self, font_dir: str | Path, verify_shaping: bool = True, handwriting: bool = True, cache_dir: str | None = None
    ):
        # The base class refuses an empty font table without downloads, which is what
        # a manifest-backed selector starts with; downloads are switched off after.
        super().__init__(
            None, auto_download=True, font_cache_dir=cache_dir or ".font_cache", verify_shaping=verify_shaping
        )
        self.auto_download = handwriting
        self.downloader.enabled = handwriting
        font_dir = Path(font_dir)
        manifest = json.loads((font_dir / "fonts.json").read_text(encoding="utf-8"))
        self.paths = [str(font_dir / name) for name in manifest["fonts"]]
        index = {name: i for i, name in enumerate(manifest["fonts"])}
        self._char_mask: dict[str, int] = {}
        self._script_mask: dict[str, int] = dict.fromkeys(COMPLEX_SCRIPT_TAGS, 0)
        for name, info in manifest["fonts"].items():
            bit = 1 << index[name]
            for c in info["chars"]:
                self._char_mask[c] = self._char_mask.get(c, 0) | bit
            for s in info["complex"]:
                self._script_mask[s] |= bit
        self._lang_mask = {
            lang: sum(1 << index[n] for n in names if n in index) for lang, names in manifest["languages"].items()
        }
        self._path_bit = {p: 1 << i for i, p in enumerate(self.paths)}
        self.language: str | None = None

    @property
    def languages(self) -> list[str]:
        """Languages the manifest has faces for."""
        return [lang for lang, m in self._lang_mask.items() if m]

    def _mask(self, text: str) -> int:
        mask = -1
        for c in set(text):
            if c.isspace():
                continue
            mask &= self._char_mask.get(c, 0)
            if not mask:
                return 0
            script = script_of(c)
            if script in self._script_mask:
                mask &= self._script_mask[script]
        return 0 if mask == -1 else mask

    def _paths(self, mask: int) -> list[str]:
        out = []
        while mask:
            low = mask & -mask
            out.append(self.paths[low.bit_length() - 1])
            mask ^= low
        return out

    def candidates(self, text: str, language: str | None = None) -> list[str]:
        """Faces that ink every character of ``text`` (the language's own faces first)."""
        mask = self._mask(text)
        lang = language if language is not None else self.language
        if mask and lang in self._lang_mask and mask & self._lang_mask[lang]:
            mask &= self._lang_mask[lang]
        return self._paths(mask)

    def get_font_for_text(self, text: str) -> str | None:
        """A face from :meth:`candidates` that shapes ``text`` cleanly, or ``None``."""
        found = self.candidates(text)
        return self._first_clean(text, found) if found else None

    def supports(self, text: str, font_path: str) -> bool:
        """Whether ``font_path`` inks every character of ``text`` and shapes it cleanly."""
        bit = self._path_bit.get(font_path)
        if bit is None:  # a downloaded handwriting face
            return super().supports(text, font_path)
        return bool(self._mask(text) & bit) and self.shaping.ok(text, font_path)

    def renders(self, text: str, language: str | None = None, rng: random.Random | None = None) -> bool:
        """Whether some face renders ``text`` cleanly (used to vet pool tokens)."""
        found = self.candidates(text, language)
        if not found:
            return False
        if not self.shaping.enabled:
            return True
        order = (rng or random).sample(found, min(len(found), self.MAX_SHAPING_TRIES))
        return any(self.shaping.ok(text, p) for p in order)
