"""Repairs for known, checkable errors of extraction and of the statistical lemmatiser.

Small Spanish models return the surface form for many verbs ("protegeremos") or an
impossible infinitive ("fortalecerer"). A wrong lemma silently splits every count,
so forms are checked against a frequency list and rebuilt only when that list knows
the result. Nothing is changed when there is no evidence for a better reading.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

_FUTURE = re.compile(r"(.+[aeií]r)(?:é|ás|á|emos|éis|án|ía|ías|íamos|íais|ían)\Z")
_IRREGULAR_FUTURE = {
    "tendr": "tener", "pondr": "poner", "saldr": "salir", "vendr": "venir", "habr": "haber",
    "podr": "poder", "querr": "querer", "sabr": "saber", "har": "hacer", "dir": "decir",
    "valdr": "valer", "cabr": "caber",
}
_IRREGULAR = re.compile(
    r"(?P<prefix>(?:man|ob|re|con|de|sos|dis|im|pro|com|su|inter|pre)?)(?P<stem>"
    + "|".join(sorted(_IRREGULAR_FUTURE, key=len, reverse=True))
    + r")(?:é|ás|á|emos|éis|án|ía|ías|íamos|íais|ían)\Z"
)
_ENDINGS = sorted(
    ["o", "as", "a", "amos", "áis", "an", "es", "e", "emos", "éis", "en", "imos", "ís", "aba", "abas", "ábamos", "aban", "ía", "ías", "íamos", "ían", "é", "aste", "ó", "aron", "í", "iste", "ió", "ieron", "iera", "ieras", "iéramos", "ieran", "iese", "iesen", "ara", "aras", "áramos", "aran", "ase", "asen", "ado", "ada", "ados", "adas", "ido", "ida", "idos", "idas", "ando", "iendo", "ad", "ed", "id"],
    key=len, reverse=True,
)
_CLITIC = re.compile(r"(?:me|te|se|nos|os|lo|la|los|las|le|les){1,2}\Z")
_STEM_SPELLING = (("zc", "c"), ("qu", "c"), ("gu", "g"), ("c", "z"), ("j", "g"), ("ue", "o"), ("ie", "e"), ("y", ""))
# Singular words in -s whose shorter form is a word too, or nearly.
_SINGULAR_IN_S = {"dios", "caos", "cosmos", "martes", "status", "blues", "logos"}
# Endings of adjectives that change with the gender. Without them "casa", taken for an adjective, would become "caso".
_FEMININE = re.compile(r".{2,}(?:ic|os|ad|id|iv|an|eñ|ari|ori|ern)a\Z")
_ACCENTED = str.maketrans("aeiou", "áéíóú")
_UNACCENTED = str.maketrans("áéíóú", "aeiou")
GLUED_LANGUAGES = {"es": "yaoe", "ca": "iao", "pt": "eao", "it": "eao"}


@lru_cache(maxsize=200_000)
def zipf(word: str, language: str) -> float:
    """Frequency on the Zipf scale (0 when unknown or when wordfreq is not installed)."""
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return -1.0
    try:
        return zipf_frequency(word, language)
    except LookupError:
        return -1.0


def has_frequencies(language: str) -> bool:
    """Whether a general frequency list exists: every language has a frequent "a", "de" or "the"."""
    return max(zipf(word, language) for word in ("a", "de", "the", "der")) > 0


def _is_infinitive(word: str) -> bool:
    return word.endswith(("ar", "er", "ir", "ír"))


@lru_cache(maxsize=100_000)
def _spanish_infinitive(form: str) -> str | None:
    match = _IRREGULAR.fullmatch(form)
    if match:
        candidate = match["prefix"] + _IRREGULAR_FUTURE[match["stem"]]
        if zipf(candidate, "es") >= 1.5:
            return candidate
    match = _FUTURE.fullmatch(form)
    if match and zipf(match[1], "es") >= 1.5:
        return match[1]
    bases = [form]
    clitic = _CLITIC.search(form)
    if clitic and clitic.start() >= 4:
        plain = form[: clitic.start()].translate(str.maketrans("áéíóú", "aeiou"))
        if _is_infinitive(plain) and zipf(plain, "es") >= 1.5:
            return plain
        bases.append(plain)
    best: tuple[float, str] | None = None
    for base in bases:
        for ending in _ENDINGS:
            stem = base[: -len(ending)]
            if not base.endswith(ending) or len(stem) < 3:
                continue
            stems = [stem]
            for old, new in _STEM_SPELLING:
                position = stem.rfind(old)
                if position > 0:
                    stems.append(stem[:position] + new + stem[position + len(old):])
            for number, item in enumerate(stems):
                for suffix in ("ar", "er", "ir"):
                    score = zipf(item + suffix, "es") - (0.8 if number else 0.0)
                    if score >= 2.0 and (best is None or score > best[0]):
                        best = (score, item + suffix)
            if best is not None:
                break
    return best[1] if best else None


@lru_cache(maxsize=100_000)
def _spanish_singular(form: str) -> str | None:
    """"cobardes" gives "cobarde", "veces" gives "vez" and "naciones" gives "nación"; "crisis" and "país" give nothing."""
    if len(form) < 4 or not form.isalpha() or not form.endswith("s") or form in _SINGULAR_IN_S:
        return None
    candidates = [form[:-1]] if form[-2] in "aeiouáéíóú" else []
    if form.endswith("es") and form[-3] not in "aeiouáéíóú":
        stem = form[:-3] + "z" if form.endswith("ces") else form[:-2]
        plain = stem.translate(_UNACCENTED)
        vowel = max(map(plain.rfind, "aeiou"))
        candidates += [stem, plain, plain[:vowel] + plain[vowel].translate(_ACCENTED) + plain[vowel + 1 :]] if vowel >= 0 else []
    best = max(candidates, key=lambda word: zipf(word, "es"), default="")
    # "cafés" is a plural and "cortés" is not: there the singular has to be the usual form.
    margin = 0.0 if form[-2] in "áéíóú" else 1.0
    return best if zipf(best, "es") >= max(2.0, zipf(form, "es") - margin) else None


def repair_lemma(language: str, text: str, lemma: str, pos: str, morph: str) -> str:
    """Return a corrected lemma, or the original one when it is acceptable."""
    if " " in lemma:
        # "convertir él": the model writes the clitic pronoun inside the lemma.
        lemma = lemma.split(" ")[0]
    if language != "es" or not has_frequencies("es"):
        return lemma
    form, folded = text.casefold(), lemma.casefold()
    if pos in {"VERB", "AUX"}:
        future = "Tense=Fut" in morph or "Mood=Cnd" in morph
        if not future and _is_infinitive(folded) and zipf(folded, "es") >= 1.5:
            return lemma
        return _spanish_infinitive(form) or lemma
    if pos in {"NOUN", "ADJ"} and folded == form:
        folded = _spanish_singular(form) or folded
    if pos == "ADJ" and _FEMININE.fullmatch(folded):
        masculine = folded[:-1] + "o"
        if zipf(masculine, "es") >= max(2.0, zipf(folded, "es") - 0.5):
            return masculine
    if folded != lemma.casefold():
        return folded
    # "caos" and "crisis" are singular: the shorter form barely exists.
    singular = pos == "NOUN" and form.endswith("s") and folded == form[:-1]
    return form if singular and zipf(form, "es") - zipf(folded, "es") > 1.5 else lemma


def split_glued_words(
    language: str, text: str, offsets: Sequence[int], paragraphs: Sequence[tuple[int, int]]
) -> tuple[str, list[int], list[tuple[int, int]]]:
    """Separate "personasy" into "personas y" where the PDF lost the space."""
    letters = GLUED_LANGUAGES.get(language)
    cuts: list[int] = []
    if letters and has_frequencies(language):
        for match in re.finditer(rf"[^\W\d_]{{4,}}[{letters}](?![^\W\d_])", text):
            word = match[0].casefold()
            if zipf(word, language) <= 0 and zipf(word[:-1], language) >= 3.5:
                cuts.append(match.end() - 1)
    if not cuts:
        return text, list(offsets), list(paragraphs)
    pieces: list[str] = []
    mapped: list[int] = []
    position = 0
    for cut in cuts:
        pieces.append(text[position:cut])
        mapped.extend(offsets[position:cut])
        pieces.append(" ")
        mapped.append(offsets[cut - 1])
        position = cut
    pieces.append(text[position:])
    mapped.extend(offsets[position:])

    def shift(value: int) -> int:
        return value + sum(1 for cut in cuts if cut < value)

    return "".join(pieces), mapped, [(shift(low), shift(high)) for low, high in paragraphs]
