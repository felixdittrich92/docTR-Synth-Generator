# Copyright (C) 2021-2026, Felix Dittrich.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://opensource.org/licenses/Apache-2.0> for full license details.

import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import lru_cache

from .vocabs import VOCABS

__all__ = [
    "LANGUAGE_TO_VOCAB",
    "VOCAB_TO_LANGUAGE",
    "resolve_target_vocab",
    "resolve_vocab_charset",
    "filter_in_vocab",
    "augment_words_for_coverage",
    "is_large_script_char",
    "cluster_problem",
]

# ISO 639-1 code -> VOCABS key (only mappings whose vocab actually exists).
LANGUAGE_TO_VOCAB: dict[str, str] = {
    "af": "afrikaans",
    "ar": "arabic",
    "az": "azerbaijani",
    "be": "belarusian",
    "bg": "bulgarian",
    "bn": "bengali",
    "ca": "catalan",
    "cs": "czech",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "et": "estonian",
    "eu": "basque",
    "fa": "persian",
    "fi": "finnish",
    "fr": "french",
    "ga": "irish",
    "gu": "gujarati",
    "he": "hebrew",
    "hi": "hindi",
    "hr": "croatian",
    "hu": "hungarian",
    "hy": "armenian",
    "id": "indonesian",
    "is": "icelandic",
    "it": "italian",
    "ja": "japanese",
    "ka": "georgian",
    "kn": "kannada",
    "ko": "korean",
    "lt": "lithuanian",
    "lv": "latvian",
    "mk": "macedonian",
    "ml": "malayalam",
    "ms": "malay",
    "mr": "marathi",
    "mt": "maltese",
    "my": "burmese",
    "nb": "norwegian",
    "nl": "dutch",
    "no": "norwegian",
    "or": "odia",
    "pl": "polish",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "si": "sinhala",
    "sk": "slovak",
    "sl": "slovene",
    "sq": "albanian",
    "sv": "swedish",
    "ta": "tamil",
    "te": "telugu",
    "th": "thai",
    "tr": "turkish",
    "uk": "ukrainian",
    "ur": "urdu",
    "vi": "vietnamese",
}


VOCAB_TO_LANGUAGE: dict[str, str] = {}
for _iso, _key in LANGUAGE_TO_VOCAB.items():
    VOCAB_TO_LANGUAGE.setdefault(_key, _iso)  # first ISO code wins


def resolve_vocab_charset(vocab: str | list[str] | tuple[str, ...] | set[str] | None) -> set[str] | None:
    """Resolve a vocab spec into the set of allowed characters.

    Args:
        vocab: a single :data:`VOCABS` key (e.g. ``"german"``), a literal string
            of characters, or an iterable of any of those. The result is the
            union over all of them - so ``["german", "urdu", "odia"]`` yields the
            combined character set those three vocabs cover.

    Returns:
        The union character set, or ``None`` when nothing resolves.
    """
    if not vocab:
        return None
    items = [vocab] if isinstance(vocab, str) else list(vocab)
    chars: set[str] = set()
    for item in items:
        if not item:
            continue
        chars |= set(VOCABS[item]) if item in VOCABS else set(item)
    return chars or None


def resolve_target_vocab(language: str | None, target_vocab: str | list[str] | None) -> set[str] | None:
    """Resolve the set of characters that must be covered.

    Args:
        language (str | None): ISO 639-1 code used to look up a vocab.
        target_vocab: Explicit override - a :data:`VOCABS` key, a literal string
            of characters, or a list of those (their union). Takes precedence
            over ``language`` when set.

    Returns:
        set[str] | None: The character set to cover, or ``None`` when nothing
        sensible can be resolved (e.g. CJK, which has no fixed small vocab).
    """
    if target_vocab:
        return resolve_vocab_charset(target_vocab)
    if language:
        key = LANGUAGE_TO_VOCAB.get(language.lower())
        if key and key in VOCABS:
            return set(VOCABS[key])
    return None


def filter_in_vocab(words: list[str], charset: set[str] | None) -> list[str]:
    """Keep only words whose every character lies within ``charset``.

    A no-op when ``charset`` is ``None``. This is what guarantees a recognition
    model trained on a fixed vocab never sees a label it cannot encode.
    """
    if not charset:
        return list(words)
    return [w for w in words if w and set(w) <= charset]


_LARGE_SCRIPT_THRESHOLD = 400  # scripts bigger than this (CJK, Hangul) get their own, lower floor
LARGE_SCRIPT_FLOOR = 5  # default per-character floor for those scripts
_LARGE_SCRIPTS = {"CJK", "HANGUL"}  # name prefixes of ideographs and precomposed syllables


@lru_cache(maxsize=4096)
def _script_of(char: str) -> str:
    """Coarse Unicode script bucket for a character, e.g. ``"LATIN"``/``"HEBREW"``.

    Digits, punctuation, symbols and separators are script-neutral and return
    ``"COMMON"``. Combining marks inherit the script named in their Unicode name
    so they stay attached to letters of the same script.
    """
    category = unicodedata.category(char)
    if category[0] in ("N", "P", "S", "Z", "C"):
        return "COMMON"
    try:
        name = unicodedata.name(char)
    except ValueError:
        return "COMMON"
    if name.startswith("MODIFIER LETTER"):
        # Modifier letters are written inside words of a host script (Uzbek oʻ/gʻ,
        # Hawaiian ʻokina, Georgian ჼ). Treated as a script of their own they only
        # ever pair with each other, which yields tokens like "ʻʼʻ".
        return "GEORGIAN" if "GEORGIAN" in name else "LATIN"
    return name.split(" ", 1)[0]  # the first word of the name is the script/block


def _is_mark(char: str) -> bool:
    """True for combining marks (nonspacing, spacing-combining or enclosing).

    Uses the general category rather than the combining class, because spacing
    vowel signs (e.g. Devanagari matras) have a combining class of 0 yet still
    must follow a base letter.
    """
    return unicodedata.category(char).startswith("M")


def _is_virama(char: str) -> bool:
    """True for viramas/halants - stackers that must be followed by a consonant.

    Canonical combining class 9 marks this family across Brahmic scripts
    (Devanagari U+094D, Bengali U+09CD, Tamil U+0BCD, Myanmar U+1039, Khmer
    U+17D2, ...). A dangling virama renders a dotted circle, so synthesised
    tokens must keep it between two base letters.
    """
    return unicodedata.combining(char) == 9


# Thai/Lao vowels that are stored before their consonant in logical order and
# render to its left (Unicode "Logical_Order_Exception"). On their own they make
# an incomplete syllable, so a synthesised token must keep a consonant after them.
_PREBASE_VOWELS = set("\u0e40\u0e41\u0e42\u0e43\u0e44\u0ec0\u0ec1\u0ec2\u0ec3\u0ec4")


def _is_prebase_vowel(char: str) -> bool:
    """True for Thai/Lao left-reordering vowels that must precede a consonant."""
    return char in _PREBASE_VOWELS


# Stackers: a consonant must follow (Khmer coeng, Myanmar virama). Myanmar writes kinzi as asat + virama (င်္).
_STACKERS = {"\u17d2", "\u1039"}
_KINZI = ("\u103a", "\u1039")
# Scripts where one consonant takes at most one dependent vowel sign (two-part vowels are single NFC characters).
_ONE_VOWEL_SIGN = {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA",
                   "MALAYALAM", "SINHALA", "THAANA", "MEETEI"}  # fmt: skip
_TONE_MARKS = set("\u0e48\u0e49\u0e4a\u0e4b\u0ec8\u0ec9\u0eca\u0ecb")


def _is_vowel_sign(char: str) -> bool:
    if not char or not _is_mark(char):
        return False
    name = unicodedata.name(char, "")
    return "VOWEL SIGN" in name or (name.startswith("THAANA") and char != "\u07b0")


def cluster_problem(text: str) -> str | None:
    """Why ``text`` cannot be a real label (a broken cluster, a stray mark), or ``None``.

    A mark sits on a letter of its own script (the generic combining marks U+0300-036F on any letter), never twice in
    a row; one dependent vowel sign per consonant where scripts allow only one; a virama follows a letter and is not
    followed by a vowel sign; a stacker is followed by a consonant; Thai / Lao tone marks are not doubled; and the text
    is NFC. Shaping (dotted circles) is checked separately with a font.
    """
    if unicodedata.normalize("NFC", text) != text:
        return "not_nfc"
    base = None
    for i, c in enumerate(text):
        prev, nxt = (text[i - 1] if i else ""), (text[i + 1] if i + 1 < len(text) else "")
        if not _is_mark(c):
            base = c if unicodedata.category(c).startswith("L") else None
            continue
        if base is None:
            return "mark_without_letter"
        name = unicodedata.name(c, "")
        if not name.startswith("COMBINING") and _script_of(c) != _script_of(base):
            return "mark_on_other_script"
        if c == prev:
            return "repeated_mark"
        if _is_virama(c):
            if _is_vowel_sign(nxt) or (_is_virama(prev) and (prev, c) != _KINZI):
                return "misplaced_virama"
            if c in _STACKERS and not (nxt and unicodedata.category(nxt).startswith("L")):
                return "dangling_stacker"
        if _is_vowel_sign(c) and _is_vowel_sign(prev) and _script_of(c) in _ONE_VOWEL_SIGN:
            return "two_vowel_signs"
        if c in _TONE_MARKS and prev in _TONE_MARKS:
            return "two_tone_marks"
    return None


def _boundary(text: str, i: int) -> bool:
    """True if a cluster ends before ``text[i]`` (where a character may be inserted or the text cut)."""
    if i <= 0 or i >= len(text):
        return True
    return not _is_mark(text[i]) and not _is_virama(text[i - 1]) and not _is_prebase_vowel(text[i - 1])


def _cut(text: str, n: int = 16) -> str:
    """``text`` cut to at most ``n`` characters at a cluster boundary (whole if no boundary allows it)."""
    if len(text) <= n:
        return text
    b = max((i for i in range(1, n + 1) if _boundary(text, i)), default=0)
    return text[:b] if b else text


# Representative base consonant per script, keyed by the script name returned by
# ``_script_of``. Used only as a fallback when a target charset contains combining
# marks of a script but none of that script's base letters (e.g. the
# ``*_matras`` / ``*_virama`` building-block vocabs): a matra or virama cannot
# render alone, so we scaffold it on a valid same-script consonant.
_CARRIER: dict[str, list[str]] = {
    "ARABIC": ["\u0628"],  # beh
    "HEBREW": ["\u05d1"],  # bet
    "DEVANAGARI": ["\u0915"],  # ka
    "BENGALI": ["\u0995"],  # ka
    "GUJARATI": ["\u0a95"],  # ka
    "GURMUKHI": ["\u0a15"],  # ka
    "ORIYA": ["\u0b15"],  # ka
    "TAMIL": ["\u0b95"],  # ka
    "TELUGU": ["\u0c15"],  # ka
    "KANNADA": ["\u0c95"],  # ka
    "MALAYALAM": ["\u0d15"],  # ka
    "SINHALA": ["\u0d9a"],  # alpapraana kayanna
    "THAI": ["\u0e01"],  # ko kai
    "LAO": ["\u0e81"],  # ko
    "MYANMAR": ["\u1000"],  # ka
    "KHMER": ["\u1780"],  # ka
    "TIBETAN": ["\u0f40"],  # ka
    "THAANA": ["\u0780"],  # haa
    "SYRIAC": ["\u0710"],  # alaph
    "NKO": ["\u07de"],  # ka
    "MEETEI": ["\uabc0"],  # kok
    "JAVANESE": ["\ua98f"],  # ka
    "SUNDANESE": ["\u1b8a"],  # ka
    "CYRILLIC": ["\u0430"],  # a
    "GREEK": ["\u03b1"],  # alpha
}


def _make_token(
    char: str,
    script_words: dict[str, list[str]],
    script_base_letters: dict[str, list[str]],
    rng: random.Random,
) -> str:
    """Build a short, **single-script**, valid, word-like token containing ``char``.

    Two rules keep the result renderable: the token never mixes scripts (a Hebrew
    letter is only ever placed in a Hebrew token), and a combining mark is always
    attached to a base letter of the same script rather than left to render alone
    on a dotted circle.
    """
    script = _script_of(char)
    if script == "COMMON":
        if unicodedata.category(char) == "No" and not char.isascii():
            # A script's own number signs (Tamil ௰ 'ten', Ethiopic ፪, Odia fractions):
            # alone or next to each other - never beside ASCII digits, which would
            # mix two digit systems in one number.
            block = unicodedata.name(char, "").split(" ", 1)[0]
            kin = [c for c in script_base_letters.get(f"#{block}", []) if c != char]
            return char + ("".join(rng.choice(kin) for _ in range(rng.randint(0, 2))) if kin else "")
        # Script-neutral symbol/digit/punctuation: emit standalone (optionally
        # with a few digits) so the renderer is free to pick whatever font covers
        # it, without dragging in letters of an unrelated script.
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 3)))
        return char + digits

    base_letters = [
        c
        for c in (script_base_letters.get(script, []) or _CARRIER.get(script, []))
        # Never scaffold with a left-reordering vowel or a modifier letter: "ʻʼʻ"
        # is not a word in any orthography.
        if c not in _PREBASE_VOWELS and unicodedata.category(c) != "Lm"
    ]
    if not base_letters:
        base_letters = _CARRIER.get(script, [])
    bases = script_words.get(script, [])

    if _is_mark(char):
        if _is_virama(char):
            # A virama/halant (canonical combining class 9) is a stacker: it must
            # sit BETWEEN two base letters (consonant + virama + consonant) to form
            # a valid conjunct, never dangling at the end (which renders a dotted
            # circle). This matters for Myanmar U+1039, Khmer U+17D2, Indic halants.
            for _ in range(6):  # prefer a real word where a letter already follows
                if not bases:
                    break
                word = rng.choice(bases)
                positions = [
                    i
                    for i in range(len(word) - 1)
                    if unicodedata.category(word[i]).startswith("L")
                    and unicodedata.category(word[i + 1]).startswith("L")
                ]
                if positions:
                    i = rng.choice(positions)
                    return _cut(word[: i + 1] + char + word[i + 1 :])
            if base_letters:  # scaffold: always a consonant on both sides of the virama
                lead = "".join(rng.choice(base_letters) for _ in range(rng.randint(1, 2)))
                tail = "".join(rng.choice(base_letters) for _ in range(rng.randint(1, 2)))
                return _cut(lead + char + tail)
            return ""
        # A non-virama combining mark must sit on a base letter. Prefer inserting
        # it right after a letter of a real same-script word.
        for _ in range(6):
            if not bases:
                break
            word = rng.choice(bases)
            # After a letter that does not already carry a mark: a second matra
            # or a mark wedged between a consonant and its virama is a broken
            # cluster, which the shaper draws with a dotted circle.
            # Never on a letter it composes with: alef + hamza below is drawn as 'إ', which NFC labels spell
            # precomposed.
            positions = [
                i
                for i, c in enumerate(word)
                if unicodedata.category(c).startswith("L")
                and c not in _PREBASE_VOWELS
                and (i + 1 == len(word) or not _is_mark(word[i + 1]))
                and (i == 0 or not _is_virama(word[i - 1]))
                and unicodedata.normalize("NFC", c + char) == c + char
            ]
            if positions:
                i = rng.choice(positions)
                return _cut(word[: i + 1] + char + word[i + 1 :])
        # Fall back to a couple of same-script base letters (the one carrying the mark does not compose with it).
        carriers = [c for c in base_letters if unicodedata.normalize("NFC", c + char) == c + char]
        if carriers:
            lead = "".join(rng.choice(base_letters) for _ in range(rng.randint(0, 1))) + rng.choice(carriers)
            tail = "".join(rng.choice(base_letters) for _ in range(rng.randint(0, 2)))
            return _cut(lead + char + tail)
        return ""  # no base letter available for this script -> cannot place validly

    # Non-mark character (letter or standalone modifier).
    if _is_prebase_vowel(char):
        # A Thai/Lao left-reordering vowel needs a consonant after it. Prefer
        # inserting it directly before a letter of a real word; else scaffold
        # vowel + consonant(s).
        for _ in range(6):
            if not bases:
                break
            word = rng.choice(bases)
            positions = [
                i for i, c in enumerate(word) if unicodedata.category(c).startswith("L") and _boundary(word, i)
            ]
            if positions:
                i = rng.choice(positions)
                return _cut(word[:i] + char + word[i:])
        if base_letters:
            tail = "".join(rng.choice(base_letters) for _ in range(rng.randint(1, 2)))
            return _cut(char + tail)
        return ""
    if unicodedata.category(char) == "Lm":
        # Modifier letters (Uzbek oʻ, ʼ) follow a letter inside a real word.
        for _ in range(6):
            if not bases:
                break
            word = rng.choice(bases)
            positions = [
                i
                for i, c in enumerate(word)
                if c.isalpha() and unicodedata.category(c) != "Lm" and _boundary(word, i + 1)
            ]
            if positions:
                i = rng.choice(positions)
                return _cut(word[: i + 1] + char + word[i + 1 :])
        if base_letters:
            return _cut(rng.choice(base_letters) + char + rng.choice(base_letters))
        return char  # no host letter at all (e.g. Japanese ー on its own script bucket)
    if char.isupper() and char.lower() != char:
        # A capital belongs at the start of a word ("Ổng"), not wedged inside one
        # ("guichỔo"): replace the first letter of a real word, else lead a scaffold.
        lower = [w for w in bases if w[:1].isalpha() and w[:1].islower()]
        if lower and rng.random() < 0.8:
            word = rng.choice(lower)
            return _cut(char + word[1:])
        rest = [c for c in base_letters if c.islower()] or list(base_letters)
        return _cut(char + "".join(rng.choice(rest) for _ in range(rng.randint(0, 4)))) if rest else char
    if bases and rng.random() < 0.6:
        word = rng.choice(bases)
        pos = rng.choice([i for i in range(len(word) + 1) if _boundary(word, i)])  # never inside a cluster
        return _cut(word[:pos] + char + word[pos:])
    if base_letters:
        left = "".join(rng.choice(base_letters) for _ in range(rng.randint(0, 3)))
        right = "".join(rng.choice(base_letters) for _ in range(rng.randint(0, 3)))
        return (left + char + right) or char
    return char


def is_large_script_char(char: str) -> bool:
    """Whether ``char`` belongs to a script with thousands of characters (CJK ideographs, Hangul)."""
    return _script_of(char) in _LARGE_SCRIPTS


def augment_words_for_coverage(
    words: list[str],
    target_chars: set[str],
    min_count: int = 3,
    seed: int | None = None,
    accept: Callable[[str], bool] | None = None,
    large_min_count: int | None = None,
) -> tuple[list[str], int, int]:
    """Append synthetic tokens so every target character is well represented.

    Tokens are kept within a single script so they always render with one font.
    Characters of very large scripts (CJK ideographs, Hangul: thousands each) are
    covered to their own, lower floor ``large_min_count`` (default
    ``min(min_count, LARGE_SCRIPT_FLOOR)``): real words carrying them first, then
    short runs of 2-4 under-represented characters of the script - so a rare
    syllable such as '걁' is in the data at all, without a floor of thousands
    per character bloating the dataset.

    Args:
        words (list[str]): The real word pool.
        target_chars (set[str]): Characters that should each appear ``>= min_count``
            times across the returned list.
        min_count (int): Minimum occurrences required per target character.
        seed (int | None): Seed for reproducible token synthesis.
        accept (Callable[[str], bool] | None): Optional gate for *synthesised*
            tokens, e.g. "some font shapes this without a dotted circle". A
            rejected token is redrawn; attested real words are never gated.
        large_min_count (int | None): Floor for characters of very large scripts.

    Returns:
        tuple[list[str], int, int]: ``(augmented_words, n_tokens_added,
        n_chars_synthesised_for)``.
    """
    if not target_chars or min_count <= 0:
        return words, 0, 0

    rng = random.Random(seed)
    counts: Counter[str] = Counter()
    for word in words:
        counts.update(word)

    # Group target characters by script so synthesis never crosses scripts. Keep
    # base letters (category L) separate from marks: only base letters are used as
    # scaffolding, so a token never starts with - or consists only of - marks.
    script_letters: dict[str, list[str]] = defaultdict(list)
    script_base_letters: dict[str, list[str]] = defaultdict(list)
    for char in target_chars:
        script = _script_of(char)
        if script != "COMMON":
            script_letters[script].append(char)
            if unicodedata.category(char).startswith("L"):
                script_base_letters[script].append(char)
        elif unicodedata.category(char) in ("No", "Nd") and not char.isascii():
            # Native number signs of a block, keyed "#TAMIL" etc., so _make_token can
            # pair one with its own kind (Ethiopic ፲ + ፪) instead of ASCII digits.
            script_base_letters["#" + unicodedata.name(char, "").split(" ", 1)[0]].append(char)
    for table in (script_letters, script_base_letters):
        for script in table:
            table[script].sort()
    script_words: dict[str, list[str]] = defaultdict(list)
    for word in words:
        if not word:
            continue
        scripts = {s for s in (_script_of(ch) for ch in word) if s != "COMMON"}
        if len(scripts) == 1:  # only pure single-script words make safe scaffolds
            script_words[next(iter(scripts))].append(word)

    # Huge scripts (e.g. thousands of CJK ideographs) can't be covered by
    # synthesis; rely on the corpus for those instead of bloating the dataset.
    oversized = {s for s, chars in script_letters.items() if len(chars) > _LARGE_SCRIPT_THRESHOLD}

    # Real words that already contain an under-represented character give
    # linguistically-attested clusters (correct diacritic combinations, real
    # orthography). Prefer repeating those over synthesising; synthesis is then
    # only a fallback for characters genuinely absent from the corpus (rare
    # punctuation, currency, capitals in a lower-cased corpus, ...).
    large_floor = min(min_count, LARGE_SCRIPT_FLOOR if large_min_count is None else large_min_count)

    def floor_of(c: str) -> int:
        return large_floor if _script_of(c) in oversized else min_count

    under_present = {c for c in target_chars if 0 < counts.get(c, 0) < floor_of(c)}
    real_with: dict[str, list[str]] = defaultdict(list)
    if under_present:
        for word in words:
            if not word:
                continue
            for char in set(word) & under_present:
                real_with[char].append(word)

    extra: list[str] = []
    deficient = 0
    for char in sorted(target_chars):
        if counts.get(char, 0) >= min_count or _script_of(char) in oversized:
            continue  # large scripts: below
        deficient += 1
        attested = real_with.get(char)
        attempts = 0
        # Cap attempts per char so a stubborn case can never loop forever.
        while counts.get(char, 0) < min_count and attempts < min_count * 4 + 4:
            attempts += 1
            if attested:
                token = rng.choice(attested)  # real, attested word - correct combinations
            else:
                token = _make_token(char, script_words, script_base_letters, rng)
                if token and cluster_problem(token):
                    continue  # a broken cluster or a non-NFC token could never be a real label
                if token and accept is not None and not accept(token):
                    continue  # malformed for this script (or unrenderable): draw another
            if not token:
                break  # cannot place this character validly (no same-script base letter)
            extra.append(token)
            counts.update(token)  # a token may satisfy several characters at once

    for script in sorted(oversized):
        lacking = [c for c in sorted(script_letters[script]) if counts.get(c, 0) < large_floor]
        deficient += len(lacking)
        for char in lacking:  # attested words first
            for word in rng.sample(real_with.get(char, []), min(len(real_with.get(char, [])), large_floor)):
                if counts.get(char, 0) >= large_floor:
                    break
                extra.append(word)
                counts.update(word)
        for _ in range(large_floor):  # then runs of 2-4 still-lacking characters
            lacking = [c for c in lacking if counts.get(c, 0) < large_floor]
            if not lacking:
                break
            rng.shuffle(lacking)
            i = 0
            while i < len(lacking):
                run = lacking[i : i + rng.randint(2, 4)]
                i += len(run)
                tokens = ["".join(run)] if accept is None or accept("".join(run)) else run
                for token in tokens:
                    if len(token) > 1 or accept is None or accept(token):
                        extra.append(token)
                        counts.update(token)

    return words + extra, len(extra), deficient
