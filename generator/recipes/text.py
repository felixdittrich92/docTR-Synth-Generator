# Copyright (C) 2021-2026, Felix Dittrich.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

"""Token-level text helpers: casing, punctuation, homoglyphs, numbers, fillers."""

import random
import unicodedata
from collections import defaultdict

from ..components.corpus_downloader import generate_numeric_tokens
from ..components.vocabs import VOCABS
from .languages import LANGUAGES, PUNCT, primary_script, punct_style

__all__ = [
    "upper",
    "capitalize",
    "random_case",
    "attach_punct",
    "is_ambiguous",
    "digit_system",
    "mixes_digit_systems",
    "native_digit_systems",
    "native_number_tokens",
    "numeric_tokens",
    "field_tokens",
    "digit_filler",
    "combining_filler",
    "cycle_sample",
    "zipf_sample",
    "symbol_token",
]

# -----------------------------------------------------------------------------
# Casing
# -----------------------------------------------------------------------------


def upper(w: str, lang: str) -> str:
    """Language-aware upper case (Turkish dotted İ, Greek all-caps without tonos)."""
    if lang in ("tr", "az"):
        return w.replace("i", "İ").upper()
    if lang in ("el", "grc"):  # all-caps Greek drops the tonos, keeps the dialytika
        return unicodedata.normalize("NFC", unicodedata.normalize("NFD", w).replace("\u0301", "").upper())
    return w.upper()


def capitalize(w: str, lang: str) -> str:
    """First letter upper case. Not ``str.title()``: ``"it's".title() == "It'S"``."""
    if lang == "nl" and w.startswith("ij"):
        return "IJ" + w[2:]
    head = "İ" if (lang in ("tr", "az") and w[0] == "i") else w[0].upper()
    return head + w[1:]


def random_case(
    w: str,
    lang: str,
    charset: set[str],
    rng: random.Random,
    upper_prob: float = 0.08,
    title_prob: float = 0.25,
    max_len: int = 24,
    drop_ambiguous: bool = True,
) -> str:
    """Return ``w`` unchanged, title-cased or upper-cased; never leaves ``charset``."""
    if not w or w.upper() == w.lower() or primary_script(lang) == "GEORGIAN":  # caseless
        return w
    r = rng.random()
    if r < upper_prob:
        v = upper(w, lang)
    elif r < upper_prob + title_prob:
        v = capitalize(w, lang)
    else:
        return w
    if not set(v) <= charset or len(v) > max_len:
        return w
    return w if drop_ambiguous and is_ambiguous(v, primary_script(lang)) else v


def attach_punct(w: str, lang: str, charset: set[str], rng: random.Random, max_len: int = 24) -> str:
    """Attach script-appropriate punctuation, as word crops from real pages carry it."""
    trail, lead, wraps = PUNCT[punct_style(lang)]
    r = rng.random()
    if lang == "es" and r < 0.15:
        v = rng.choice([f"¿{w}?", f"¡{w}!"])
    elif lang in ("el", "grc") and r < 0.15:
        v = w + ";"  # the Greek question mark
    elif wraps and r < 0.2:
        v = rng.choice(wraps).format(w)
    elif lead and r < 0.32:
        v = rng.choice(lead) + w
    elif trail:
        v = w + rng.choice(trail)
    else:
        return w
    return v if set(v) <= charset and len(v) <= max_len else w


# -----------------------------------------------------------------------------
# Homoglyphs
# -----------------------------------------------------------------------------

# Letters that render identically to a Latin (or, for Greek, Cyrillic) letter in
# practically every font. A token made only of them (Russian 'се', Greek 'ΤΟ') is
# pixel-identical to a different string in another script, so whichever label it
# gets is noise. Such tokens are only ever labelled in the higher-priority script
# (Latin > Cyrillic > Greek), which makes the label a function of the image.
_CYR_LIKE_LAT = set("аеорсухіјѕһёїә" + "АВЕКМНОРСТХІЈЅҮЁЇӘ")
_GRK_LIKE_LAT = set("οινϊ" + "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧΪ")
_GRK_LIKE_CYR = set("οϊ" + "ΑΒΓΕΗΙΚΜΟΠΡΤΥΦΧΪ")
# Letters of further scripts that Unicode's confusables table (confusables.txt) maps to a Latin letter, digit or sign:
# a word made only of them ('ᎠᏓ' ~ 'DL', 'ⵏ' ~ 'l') is labelled in Latin (or not at all).
_LIKE_LAT = {
    "CHEROKEE": set("ᎠᎡᎢᎥᎩᎪᎫᎬᎮᏁᏃᏇᏋᏍᏐᏒᏓᏔᏕᏖᏙᏚᏞᏟᏢᏦᏧᏮᏰᏳᏴ"),
    "CANADIAN": set("ᐃᐯᐳᐸᑌᑎᑭᑯᑲᒍᒥᒪᕼ"),
    "TIFINAGH": set("ⴹⵊⵏⵔⵕⵜ"),  # + ⵜ, a plus sign
    "NKO": set("ߊߋߌߓߕߠߡ"),
}


def is_ambiguous(word: str, script: str) -> bool:
    """True if the word renders identically to a different string in another script."""
    letters = {c for c in word if c.isalpha()}
    if letters and script in _LIKE_LAT:
        return letters <= _LIKE_LAT[script]
    if not letters or script not in ("CYRILLIC", "GREEK"):
        return False
    if script == "CYRILLIC":
        return letters <= _CYR_LIKE_LAT
    return letters <= _GRK_LIKE_LAT or letters <= _GRK_LIKE_CYR


# -----------------------------------------------------------------------------
# Numbers
# -----------------------------------------------------------------------------


def digit_system(c: str) -> str | None:
    """The numbering system of a character: ``"ASCII"``, a decimal run (identified by
    its zero: ٠ ۰ ० ๐ ...) or a script's own numerals (Ethiopic ፩፪፫); ``None`` otherwise.

    Superscripts, subscripts and fractions belong to no system: they are written next to any
    digits (10², H₂O, 1½)."""
    if not unicodedata.category(c).startswith("N"):
        return None
    if c.isascii():
        return "ASCII"
    if unicodedata.name(c, "").startswith(("SUPERSCRIPT", "SUBSCRIPT", "VULGAR FRACTION")):
        return None
    if unicodedata.category(c) == "Nd":
        return chr(ord(c) - unicodedata.digit(c))
    return unicodedata.name(c, "?").split(" ", 1)[0]


def mixes_digit_systems(word: str) -> bool:
    """'۰42', '፪543' - number strings no real document contains."""
    return len({d for c in word if (d := digit_system(c))}) > 1


def native_digit_systems(lang: str, charset: set[str]) -> list[dict[str, str]]:
    """Every complete non-ASCII digit run in the language's vocab, as ASCII->native maps.

    A list: Persian has both ٠-٩ and ۰-۹, Burmese both the Myanmar and the Shan digits.
    """
    runs: dict[str, dict[int, str]] = defaultdict(dict)
    for c in VOCABS[LANGUAGES[lang][0]]:
        if unicodedata.category(c) == "Nd" and not c.isascii() and c in charset:
            runs[chr(ord(c) - unicodedata.digit(c))][unicodedata.digit(c)] = c
    return [{str(d): run[d] for d in range(10)} for run in runs.values() if len(run) == 10]


def native_number_tokens(native: dict[str, str], n: int, rng: random.Random) -> list[str]:
    """Numbers written entirely in one script's own digits, every digit used evenly."""
    digits = list(native.values())
    bag: list[str] = []
    out = []
    for _ in range(n):
        length = rng.randint(1, 6)
        if len(bag) < length + 2:
            extra = digits * 4
            rng.shuffle(extra)
            bag += extra
        body = "".join(bag.pop() for _ in range(length))
        r = rng.random()
        if r < 0.25 and length >= 4:  # date-like
            body = body[:2] + rng.choice(".-/") + body[2:4] + rng.choice(".-/") + body[4:]
        elif r < 0.45 and length >= 3:  # decimal
            body = body[:-2] + rng.choice(",.") + body[-2:]
        elif r < 0.55:
            body += "%"
        out.append(body)
    return out


_NEVER_ALONE = set("\\°^_`~()[]{}")


def numeric_tokens(
    lang: str, n: int, charset: set[str], rng: random.Random, native_prob: float = 0.4, allow_spaces: bool = False
) -> list[str]:
    """Prices, dates, codes, percentages ... - in ASCII or the language's own digits."""
    if n <= 0:
        return []
    systems = native_digit_systems(lang, charset)
    currency = sorted(c for c in charset if unicodedata.category(c) == "Sc") or ["$"]
    out: list[str] = []
    for t in generate_numeric_tokens(int(n * 2) + 200, seed=rng.randint(0, 2**31)):
        if " " in t and not allow_spaces:
            continue
        if len(t) == 1 and not t.isalnum():
            # A lone '|', '&' or '+' is a real word box (separators, "Smith & Co"), but
            # at the generator's rate it would outnumber the same symbol in context;
            # a lone backslash, degree sign or bracket hardly ever stands on its own.
            if t in _NEVER_ALONE or rng.random() < 0.6:
                continue
        if rng.random() < 0.35:
            for s in "€$£¥":
                t = t.replace(s, rng.choice(currency))
        if systems and rng.random() < native_prob:
            t = t.translate({ord(k): v for k, v in rng.choice(systems).items()})
        if t and set(t) - {" "} <= charset and not mixes_digit_systems(t):
            out.append(t)
    rng.shuffle(out)
    return cycle_sample(out, n, rng) if out else []


def _group(rng: random.Random, sep: str) -> str:
    """An integer of 1-3 digits and 0-2 more groups of three, joined by the thousands separator ``sep``."""
    head = str(rng.randint(1, 999))
    return sep.join([head] + [f"{rng.randint(0, 999):03d}" for _ in range(rng.choice([0, 1, 1, 1, 2]))])


def _price(rng: random.Random) -> str:
    """A price as receipts print it: '25.000', '52,000', '1.234,56', '1,234.56', '12.50', '3,20', '4500'."""
    kind = rng.random()
    if kind < 0.5:  # thousands grouped, no decimals (IDR, KRW, VND, ... receipts)
        return _group(rng, rng.choice(".,"))
    if kind < 0.75:  # grouped with decimals: either convention
        sep, dec = rng.choice([(".", ","), (",", ".")])
        return f"{_group(rng, sep)}{dec}{rng.randint(0, 99):02d}"
    if kind < 0.9:
        return f"{rng.randint(0, 99)}{rng.choice('.,')}{rng.randint(0, 99):02d}"
    return str(rng.randint(100, 99999))


_FIELD_CAPS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # no I / O: a lone one is the digit's twin


def field_tokens(lang: str, words: list[str], n: int, charset: set[str], rng: random.Random) -> list[str]:
    """``n`` tokens of receipts and forms: prices with thousands separators, unit prices ('@28,000', '2@'),
    quantities, lone digits and capitals, codes ('PB1', '#123'), percentages and field labels ('NAME:', 'TOTAL',
    'Date:') made from ``words``. Labels of form fields and receipt lines are mostly capitals: a model that
    rarely sees short capital words on a blurry scan reads 'TO' as Cyrillic 'то'.
    """
    short = [w for w in words if len(w) <= 6] or words
    currency = sorted(c for c in charset if unicodedata.category(c) == "Sc")
    out: list[str] = []
    for _ in range(max(0, n) * 4):
        if len(out) >= n:
            break
        kind = rng.random()
        if kind < 0.25:
            t = _price(rng)
            if rng.random() < 0.05:
                t = "-" + t
            elif currency and rng.random() < 0.1:
                c = rng.choice(currency)
                t = c + t if rng.random() < 0.6 else t + c
        elif kind < 0.35:
            t = rng.choice([
                "@" + _price(rng),
                "@" + str(rng.randint(10, 99999)),
                f"{rng.randint(1, 20)}@",
                f"{rng.randint(1, 9)}x@",
            ])
            t = "@" if rng.random() < 0.05 else t
        elif kind < 0.43:
            q = str(rng.randint(1, 20))
            t = rng.choice([q, q, q + "x", q + "X", "x" + q, q + "pcs", "Qty", "QTY", "Qty:", "PCS", "pcs"])
        elif kind < 0.5:
            t = rng.choice("0123456789" + _FIELD_CAPS + "%#*+=/")
        elif kind < 0.8:
            if not words:
                continue
            w = rng.choice(short) if rng.random() < 0.6 else rng.choice(words)
            t = upper(w, lang) + rng.choice(["", "", "", ":", ":", "."])
        elif kind < 0.88:
            if not words:
                continue
            t = capitalize(rng.choice(words), lang) + rng.choice([":", ":", ""])
        elif kind < 0.95:
            letters = "".join(rng.choice(_FIELD_CAPS) for _ in range(rng.randint(1, 3)))
            digits = str(rng.randint(0, 9999))
            t = rng.choice([
                letters + digits,
                letters + "-" + digits,
                "#" + digits,
                "No." + digits,
                letters + digits[:1],
            ])
        else:
            p = str(rng.randint(1, 50))
            t = rng.choice([f"({p}%)", f"{p}%", f"-{p}%", f"{p},{rng.randint(0, 9)}%"])
        if t and len(t) <= 24 and set(t) <= charset:
            out.append(t)
    return out


def digit_filler(charset: set[str], missing: list[str], rng: random.Random, n_each: int) -> list[str]:
    """Same-system numbers for digits no language block produced (e.g. Shan digits)."""
    out = []
    for char in missing:
        system = digit_system(char)
        if system is None or system == "ASCII":
            continue
        siblings = sorted(c for c in charset if digit_system(c) == system) or [char]
        out += [char + "".join(rng.choice(siblings) for _ in range(rng.randint(0, 4))) for _ in range(n_each)]
    return out


def combining_filler(charset: set[str], missing: list[str], rng: random.Random, n_each: int) -> list[str]:
    """Base letter + combining mark tokens, for marks no real word supplied.

    The base letters are of the mark's script (the generic combining diacritics U+0300-036F: Latin) and have no
    precomposed form with the mark: 'a' + U+0301 is drawn exactly like 'á', which NFC labels always spell precomposed,
    while Yoruba 'ẹ' + U+0301 has no precomposed letter and needs the mark.
    """
    out = []
    for mark in missing:
        if not unicodedata.combining(mark):
            continue
        name = unicodedata.name(mark, "")
        script = "LATIN" if name.startswith("COMBINING") else name.split(" ", 1)[0]
        own = [c for c in charset if c.isalpha() and unicodedata.name(c, "").startswith(script)]
        bases = sorted(c for c in own if unicodedata.normalize("NFC", c + mark) == c + mark) or sorted(own)
        if not bases:
            continue
        out += ["".join(rng.choice(bases) + mark for _ in range(rng.randint(1, 3))) for _ in range(n_each)]
    return out


def cycle_sample(words: list[str], k: int, rng: random.Random) -> list[str]:
    """``k`` samples where every word repeats as evenly as possible (no Zipf pile-up)."""
    if not words:
        return []
    out: list[str] = []
    while len(out) < k:
        batch = list(words)
        rng.shuffle(batch)
        out.extend(batch[: k - len(out)])
    return out


def zipf_sample(ranked: list[str], k: int, rng: random.Random, exponent: float = 1.0, offset: int = 10) -> list[str]:
    """``k`` samples of a frequency-ranked list, weight ``1 / (rank + offset) ** exponent``.

    Real text is Zipfian: a few words ('the', 'and', Kannada 'ಮತ್ತು') make up a large share of every page. The
    ``offset`` flattens the head, so the top word of a 150k-word list gets ~1% of the samples, not the ~8% of a plain
    1/rank law (an ``exponent`` below 1 flattens the whole list).
    """
    if not ranked or k <= 0:
        return []
    weights = [1.0 / (rank + offset) ** exponent for rank in range(len(ranked))]
    return rng.choices(ranked, weights=weights, k=k)


# -----------------------------------------------------------------------------
# Symbols in context
# -----------------------------------------------------------------------------


def _num(rng: random.Random, lo: int = 1, hi: int = 4) -> str:
    return "".join(rng.choice("0123456789") for _ in range(rng.randint(lo, hi)))


def _caps(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ABCDEFGHIJKLMNOPRSTUVW") for _ in range(n))


# How each ASCII symbol is really written in documents. Every entry is a list of
# builders taking (word, rng); a symbol missing here is attached to a word or number.
_SYMBOL_TEMPLATES: dict[str, list] = {
    "&": [
        lambda w, r: f"{_caps(r, 1)}&{_caps(r, 1)}",
        lambda w, r: f"{_caps(r, 2)}&{_caps(r, 1)}",
        lambda w, r: "&",
        lambda w, r: f"{w}&{w[:3]}",
        lambda w, r: f"&{w}",
    ],
    "\\": [
        lambda w, r: f"C:\\{w}",
        lambda w, r: f"{w}\\{_num(r)}",
        lambda w, r: f"\\{w}",
        lambda w, r: f"{_num(r)}\\{_num(r, 1, 2)}",
    ],
    "|": [
        lambda w, r: "|",
        lambda w, r: f"{w}|",
        lambda w, r: f"|{w}",
        lambda w, r: f"{_num(r)}|{_num(r)}",
        lambda w, r: f"|{_num(r)}|",
    ],
    "_": [
        lambda w, r: f"{w}_{w[:4]}",
        lambda w, r: f"{w}_{_num(r)}",
        lambda w, r: f"_{w}",
        lambda w, r: "____",
        lambda w, r: f"{w}_",
    ],
    "^": [
        lambda w, r: f"x^{_num(r, 1, 1)}",
        lambda w, r: f"{_num(r, 1, 2)}^{_num(r, 1, 2)}",
        lambda w, r: f"{w}^",
        lambda w, r: f"^{_num(r)}",
    ],
    "°": [
        lambda w, r: f"{_num(r, 1, 3)}°",
        lambda w, r: f"{_num(r, 1, 2)}°C",
        lambda w, r: f"{_num(r, 1, 3)}°F",
        lambda w, r: f"{_num(r, 1, 2)},{_num(r, 1, 1)}°",
    ],
    "@": [lambda w, r: f"@{w}", lambda w, r: f"{w}@{w[:4]}.com", lambda w, r: f"{w[:3]}@{w}.de"],
    "#": [lambda w, r: f"#{_num(r)}", lambda w, r: f"#{w}", lambda w, r: f"Nr.#{_num(r)}"],
    "~": [lambda w, r: f"~{_num(r)}", lambda w, r: f"~/{w}", lambda w, r: f"{w}~"],
    "*": [lambda w, r: f"{w}*", lambda w, r: f"*{_num(r)}", lambda w, r: "***", lambda w, r: f"*{w}"],
    "=": [lambda w, r: f"{w}={_num(r)}", lambda w, r: f"x={_num(r)}", lambda w, r: "=", lambda w, r: f"={_num(r)}"],
    "+": [lambda w, r: f"+{_num(r)}", lambda w, r: f"{_num(r)}+{_num(r)}", lambda w, r: f"{w}+"],
    "<": [lambda w, r: f"<{_num(r)}", lambda w, r: f"<{w}>", lambda w, r: f"<{w}"],
    ">": [lambda w, r: f">{_num(r)}", lambda w, r: "->", lambda w, r: f"{w}>"],
    "[": [lambda w, r: f"[{_num(r, 1, 2)}]", lambda w, r: f"[{w}]", lambda w, r: f"[{w}"],
    "]": [lambda w, r: f"[{_num(r, 1, 2)}]", lambda w, r: f"[{w}]", lambda w, r: f"{w}]"],
    "{": [lambda w, r: f"{{{w}}}", lambda w, r: f"{{{_num(r)}}}", lambda w, r: f"{{{w}"],
    "}": [lambda w, r: f"{{{w}}}", lambda w, r: f"{{{_num(r)}}}", lambda w, r: f"{w}}}"],
    "`": [lambda w, r: f"`{w}`", lambda w, r: f"{w}`"],
    "/": [lambda w, r: f"{_num(r)}/{_num(r)}", lambda w, r: f"{w}/{w[:4]}", lambda w, r: "km/h"],
    "%": [lambda w, r: f"{_num(r, 1, 3)}%", lambda w, r: f"{_num(r, 1, 2)},{_num(r, 1, 1)}%"],
}


def _year(rng: random.Random) -> str:
    return str(rng.randint(1950, 2026))


def _quotes(char: str, *pairs: tuple[str, str]) -> list:
    """A word between each pair of quotes holding ``char``, or the phrase start / end it marks."""
    out: list = []
    for left, right in pairs:
        out.append(lambda w, r, a=left, b=right: f"{a}{w}{b}")
        if char == left:
            out.append(lambda w, r, a=left: f"{a}{w}")
        if char == right:
            out.append(lambda w, r, b=right: f"{w}{b}")
    return out


# The shared signs (``SHARED_SIGNS``): superscripts and subscripts on numbers, units and formulas,
# fractions after a number, operators between numbers, quotes around words, marks after names.
_SUPERSCRIPT_DIGITS, _SUBSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹", "₀₁₂₃₄₅₆₇₈₉"
for _c in _SUPERSCRIPT_DIGITS:
    _SYMBOL_TEMPLATES[_c] = [
        lambda w, r, c=_c: f"{_num(r, 1, 3)}{c}",
        lambda w, r, c=_c: f"{r.choice(['m', 'cm', 'km', 'x', 'n'])}{c}",
        lambda w, r, c=_c: f"10{c}",
        lambda w, r, c=_c: f"{w}{c}",  # a footnote
    ]
for _c in _SUBSCRIPT_DIGITS:
    _SYMBOL_TEMPLATES[_c] = [
        lambda w, r, c=_c: f"H{c}O",
        lambda w, r, c=_c: f"CO{c}",
        lambda w, r, c=_c: f"x{c}",
        lambda w, r, c=_c: f"{w}{c}",
    ]
for _c, _builders in {
    "⁺": [lambda w, r: "Ca²⁺", lambda w, r: f"{w}⁺", lambda w, r: f"{_num(r, 1, 1)}⁺"],
    "⁻": [lambda w, r: f"10⁻{r.choice(_SUPERSCRIPT_DIGITS[1:])}", lambda w, r: f"{w}⁻", lambda w, r: "OH⁻"],
    "⁼": [lambda w, r: f"x⁼{_num(r, 1, 1)}", lambda w, r: f"{w}⁼"],
    "⁽": [lambda w, r: f"x⁽{r.choice(_SUPERSCRIPT_DIGITS)}⁾", lambda w, r: f"⁽{w}"],
    "⁾": [lambda w, r: f"x⁽{r.choice(_SUPERSCRIPT_DIGITS)}⁾", lambda w, r: f"{w}⁾"],
    "₊": [lambda w, r: f"x₊{r.choice(_SUBSCRIPT_DIGITS)}", lambda w, r: f"{w}₊"],
    "₋": [lambda w, r: f"x₋{r.choice(_SUBSCRIPT_DIGITS)}", lambda w, r: f"{w}₋"],
    "₌": [lambda w, r: f"x₌{r.choice(_SUBSCRIPT_DIGITS)}", lambda w, r: f"{w}₌"],
    "₍": [lambda w, r: f"x₍{r.choice(_SUBSCRIPT_DIGITS)}₎", lambda w, r: f"₍{w}"],
    "₎": [lambda w, r: f"x₍{r.choice(_SUBSCRIPT_DIGITS)}₎", lambda w, r: f"{w}₎"],
    "±": [lambda w, r: f"±{_num(r, 1, 2)}", lambda w, r: f"{_num(r, 1, 3)}±{_num(r, 1, 2)}", lambda w, r: "±"],
    "×": [lambda w, r: f"{_num(r, 1, 3)}×{_num(r, 1, 3)}", lambda w, r: f"×{_num(r, 1, 2)}", lambda w, r: "×"],
    "÷": [lambda w, r: f"{_num(r, 1, 3)}÷{_num(r, 1, 2)}", lambda w, r: "÷"],
    "≈": [lambda w, r: f"≈{_num(r, 1, 3)}", lambda w, r: "≈", lambda w, r: f"{_num(r, 1, 2)}≈{_num(r, 1, 2)}"],
    "≠": [lambda w, r: f"x≠{_num(r, 1, 2)}", lambda w, r: "≠", lambda w, r: f"{_num(r, 1, 2)}≠{_num(r, 1, 2)}"],
    "≤": [lambda w, r: f"≤{_num(r, 1, 3)}", lambda w, r: "≤", lambda w, r: f"x≤{_num(r, 1, 2)}"],
    "≥": [lambda w, r: f"≥{_num(r, 1, 3)}", lambda w, r: "≥", lambda w, r: f"x≥{_num(r, 1, 2)}"],
    "∞": [lambda w, r: "∞", lambda w, r: "+∞", lambda w, r: f"{w}∞"],
    "√": [lambda w, r: f"√{_num(r, 1, 3)}", lambda w, r: "√", lambda w, r: f"√{w}"],
    "‰": [lambda w, r: f"{_num(r, 1, 2)}‰", lambda w, r: f"{_num(r, 1, 2)},{_num(r, 1, 1)}‰"],
    "–": [lambda w, r: f"{_num(r, 1, 4)}–{_num(r, 1, 4)}", lambda w, r: "–", lambda w, r: f"{w}–"],
    "—": [lambda w, r: "—", lambda w, r: f"{w}—", lambda w, r: f"—{w}"],
    "…": [lambda w, r: f"{w}…", lambda w, r: "…", lambda w, r: f"…{w}"],
    "•": [lambda w, r: "•", lambda w, r: f"•{w}"],
    "„": _quotes("„", ("„", "“")),
    "‚": _quotes("‚", ("‚", "‘")),
    "“": _quotes("“", ("„", "“"), ("“", "”")),
    "”": _quotes("”", ("“", "”")),
    "‘": _quotes("‘", ("‚", "‘"), ("‘", "’")),
    "’": _quotes("’", ("‘", "’")) + [lambda w, r: f"{w}’s", lambda w, r: f"l’{w}"],
    "«": _quotes("«", ("«", "»"), ("»", "«")),
    "»": _quotes("»", ("«", "»"), ("»", "«")),
    "‹": _quotes("‹", ("‹", "›"), ("›", "‹")),
    "›": _quotes("›", ("‹", "›"), ("›", "‹")),
    "©": [lambda w, r: f"©{_year(r)}", lambda w, r: f"©{w}", lambda w, r: "©"],
    "®": [lambda w, r: f"{w}®", lambda w, r: "®"],
    "™": [lambda w, r: f"{w}™", lambda w, r: "™"],
    "№": [lambda w, r: f"№{_num(r, 1, 4)}", lambda w, r: "№"],
    "†": [lambda w, r: f"†{_year(r)}", lambda w, r: f"{w}†", lambda w, r: "†"],
    "‡": [lambda w, r: f"{w}‡", lambda w, r: "‡"],
    "§": [lambda w, r: f"§{_num(r, 1, 3)}", lambda w, r: "§", lambda w, r: "§§"],
    "¶": [lambda w, r: f"¶{_num(r, 1, 2)}", lambda w, r: "¶"],
    "←": [lambda w, r: "←", lambda w, r: f"←{w}", lambda w, r: f"{w}←"],
    "→": [lambda w, r: "→", lambda w, r: f"→{w}", lambda w, r: f"{w}→"],
    "↑": [lambda w, r: "↑", lambda w, r: f"↑{_num(r, 1, 2)}%", lambda w, r: f"{w}↑"],
    "↓": [lambda w, r: "↓", lambda w, r: f"↓{_num(r, 1, 2)}%", lambda w, r: f"{w}↓"],
    "↔": [lambda w, r: "↔", lambda w, r: f"{w}↔", lambda w, r: f"↔{w}"],
    "⇐": [lambda w, r: "⇐", lambda w, r: f"⇐{w}", lambda w, r: f"{w}⇐"],
    "⇒": [lambda w, r: "⇒", lambda w, r: f"⇒{w}", lambda w, r: f"{w}⇒"],
    "⇔": [lambda w, r: "⇔", lambda w, r: f"{w}⇔", lambda w, r: f"⇔{w}"],
    "∂": [lambda w, r: "∂", lambda w, r: "∂x", lambda w, r: f"∂{w[:1]}", lambda w, r: "∂f/∂x"],
    "∫": [lambda w, r: "∫", lambda w, r: "∫dx", lambda w, r: f"∫{w[:3]}"],
    # check boxes and marks of forms: alone, or in front of the option they mark ('☒ Ja')
    **{c: [lambda w, r, c=c: c, lambda w, r, c=c: c, lambda w, r, c=c: f"{c}{w}"] for c in "☐☑☒"},
    **{c: [lambda w, r, c=c: c, lambda w, r, c=c: f"{w}{c}", lambda w, r, c=c: f"{c}{w}"] for c in "✓✗"},
    # bullets in front of list items, stars of ratings
    **{c: [lambda w, r, c=c: c, lambda w, r, c=c: f"{c}{w}"] for c in "■◆►"},
    "★": [lambda w, r: "★", lambda w, r: f"★{w}", lambda w, r: "★" * r.randint(2, 5), lambda w, r: f"{_num(r, 1, 1)}★"],
}.items():
    _SYMBOL_TEMPLATES[_c] = _builders
for _c in "¼½¾⅓⅔⅛⅜⅝⅞":
    _SYMBOL_TEMPLATES[_c] = [lambda w, r, c=_c: f"{_num(r, 1, 2)}{c}", lambda w, r, c=_c: c]


def symbol_token(char: str, word: str, rng: random.Random) -> str:
    r"""A token that uses ``char`` the way documents do (``R&D``, ``25°C``, ``C:\\Users``)."""
    builders = _SYMBOL_TEMPLATES.get(char)
    if builders:
        return rng.choice(builders)(word, rng)
    r = rng.random()
    if unicodedata.category(char)[0] == "S":  # currency, maths, units: next to numbers
        if r < 0.5:
            return f"{_num(rng)}{char}"
        if r < 0.8:
            return f"{char}{_num(rng)}"
        return char if r < 0.9 else word + char
    if r < 0.6:
        return word + char  # trailing punctuation (word. word۔ word؛)
    if r < 0.85:
        return char + word
    return char
