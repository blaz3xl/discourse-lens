"""Corpus statistics over annotated texts, each result with its method and its limits.

Every function returns plain data: counts with their denominators, the measure, the
unit of analysis and the offsets needed to read the evidence. The text, not the word,
is the sampling unit: tests that generalise use one value per text, and a single text
only ever gets descriptive figures.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from itertools import pairwise
from typing import Any

from ..locales import LocalizedError, languages
from ..locales import text as message
from . import stats
from .annotate import AnnotatedText, Token, is_content
from .grammar import clauses, discourse_marks, light_words
from .query import TokenQuery, compile_query
from .repair import has_frequencies, zipf

ATTRIBUTES = {"form", "lemma", "lemma_pos"}
MAX_ROWS = 1_000
_SEED = 2008

# Names, formulas and readings of each measure live in locales/<language>/methods.json.


# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #


def _key(token: Token, attribute: str) -> str:
    if attribute == "form":
        return token.norm
    lemma = token.lemma.casefold()
    return lemma if attribute == "lemma" else f"{lemma}/{token.pos}"


def _selector(attribute: str, pos: Sequence[str] | None, content_only: bool) -> Callable[[Token], bool]:
    if attribute not in ATTRIBUTES:
        raise LocalizedError("lab.unit")
    wanted = {p.upper() for p in pos} if pos else None
    light = light_words()
    return lambda token: (
        token.is_word
        and (wanted is None or token.pos in wanted)
        and (not content_only or is_content(token) and token.lemma.casefold() not in light)
    )


def _require(texts: Sequence[AnnotatedText]) -> None:
    if not texts:
        raise LocalizedError("lab.no_texts")


def _label(text: AnnotatedText) -> str:
    return text.name or text.revision_id or "—"


def _parts(texts: Sequence[AnnotatedText]) -> tuple[list[tuple[str, list[Token]]], str]:
    """The divisions used for dispersion: texts, or tenths when there is only one."""
    if len(texts) > 1:
        return [(_label(text), text.words) for text in texts], "texts"
    words = texts[0].words
    size = max(1, math.ceil(len(words) / 10))
    return [
        (f"{n + 1}/10", words[n * size : (n + 1) * size]) for n in range(10) if words[n * size : (n + 1) * size]
    ], "tenths"


@lru_cache(maxsize=1)
def _months() -> dict[str, int]:
    return {name: n for language in languages() for n, name in enumerate(message(language, "dates.months").split(), 1)}


def when(value: str) -> tuple[int, int, int] | None:
    """Year, month and day of a date as people write it, with zero for what it does not say."""
    value = value.casefold()
    year = re.search(r"(?<!\d)(?:1[4-9]|20)\d\d(?!\d)", value)
    if year is None:
        return None
    before, after = (re.findall(r"(?<!\d)\d\d?(?!\d)", part) for part in (value[: year.start()], value[year.end() :]))
    if names := re.findall(r"[^\W\d_]{3,}", value):  # with an unknown month name, only the year is certain
        month = next((n for word in names for name, n in _months().items() if name.startswith(word)), 0)
        day = int((before + after)[0]) if month and before + after else 0
    else:
        month, day = (*map(int, before[::-1] or after), 0, 0)[:2]
        if month > 12:
            month, day = day, month
    return (int(year[0]), month, day if day <= 31 else 0) if 0 < month <= 12 else (int(year[0]), 0, 0)


def consecutive(groups: Mapping[str, Sequence[AnnotatedText]], dates: Mapping[str, tuple[int, int, int]]) -> bool:
    """Whether the groups come one after the other in time. A date that only says the year may be any day of it."""
    known = [[dates[t.revision_id] for t in texts if t.revision_id in dates] for texts in groups.values()]
    if len(known) < 2 or not all(known):
        return False
    spans = sorted((min((y, m or 1, d or 1) for y, m, d in group), max((y, m or 12, d or 31) for y, m, d in group)) for group in known)
    return all(before[1] < after[0] for before, after in pairwise(spans))


# --------------------------------------------------------------------------- #
# Profile, diversity, readability
# --------------------------------------------------------------------------- #

_STRONG = "aeoáéóàèòâêô"
_WEAK = "iuü"
_ACCENTED_WEAK = "íú"


@lru_cache(maxsize=100_000)
def syllables_es(word: str) -> int:
    """Spanish syllable nuclei: hiatus between strong vowels and with accented i/u."""
    word = re.sub(r"qu(?=[eiéí])|gu(?=[eiéí])", "k", word.casefold())
    word = re.sub(r"y(?![aeiouáéíóú])", "i", word)
    count, previous = 0, ""
    for char in word:
        if char in _STRONG or char in _ACCENTED_WEAK:
            if not (previous in _WEAK and previous and char in _STRONG) or previous == "":
                count += 1
            previous = char
        elif char in _WEAK:
            if not previous or previous in _ACCENTED_WEAK or previous == char:
                count += 1
            previous = char
        elif char != "h":
            previous = ""
    return max(1, count)


@lru_cache(maxsize=100_000)
def syllables_en(word: str) -> int:
    word = word.casefold()
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(1, count)


def readability(text: AnnotatedText) -> dict[str, Any] | None:
    words = [t for t in text.words if t.text.isalpha()]
    sentences = len(text.sentences)
    if len(words) < 30 or not sentences or text.language not in {"es", "en"}:
        return None
    per_sentence = len(words) / sentences
    if text.language == "es":
        ratio = sum(syllables_es(t.norm) for t in words) / len(words)
        score = 206.835 - 62.3 * ratio - per_sentence
        bands = [(40, "very_difficult"), (55, "fairly_difficult"), (65, "standard"), (80, "fairly_easy"), (1e9, "very_easy")]
        method = "ifsz"
    else:
        ratio = sum(syllables_en(t.norm) for t in words) / len(words)
        score = 206.835 - 84.6 * ratio - 1.015 * per_sentence
        bands = [(30, "very_difficult"), (50, "difficult"), (60, "fairly_difficult"), (70, "standard"),
                 (80, "fairly_easy"), (90, "easy"), (1e9, "very_easy")]
        method = "flesch"
    band = next(name for limit, name in bands if score < limit)
    return {"method": method, "score": round(score, 1), "band": band,
            "words_per_sentence": round(per_sentence, 1), "syllables_per_word": round(ratio, 2)}


def describe(texts: Sequence[AnnotatedText]) -> dict[str, Any]:
    """Size, diversity and difficulty of each text."""
    _require(texts)
    rows = []
    for text in texts:
        words = text.words
        forms = [t.norm for t in words]
        lemmas = [t.lemma.casefold() for t in words]
        counts = Counter(forms)
        content = sum(is_content(t) for t in words)
        unknown = [t for t in words if t.text.isalpha() and len(t.norm) > 3 and t.pos != "PROPN" and zipf(t.norm, text.language) == 0]
        rows.append({
            "document": _label(text), "revision_id": text.revision_id, "language": text.language,
            "parser": text.model, "tokens": len(words), "types": len(counts), "lemmas": len(set(lemmas)),
            "hapax": sum(1 for v in counts.values() if v == 1), "sentences": len(text.sentences),
            "paragraphs": len(text.paragraphs), "pages": len(text.pages) or None,
            "words_per_sentence": round(len(words) / len(text.sentences), 1) if text.sentences else None,
            "lexical_density": round(100 * content / len(words), 1) if words and text.parsed else None,
            "mattr": _round(stats.mattr(forms, 50)) if len(forms) >= 50 else None,
            "mtld": _round(stats.mtld(forms), 1) if len(forms) >= 100 else None,
            "hdd": _round(stats.hdd(forms)), "readability": readability(text),
            "unknown_words": len(unknown),
            "unknown_share": round(100 * len(unknown) / len(words), 2) if words else 0,
            "unknown_examples": [w for w, _ in Counter(t.text for t in unknown).most_common(12)],
        })
    return {"texts": rows, "tokens": sum(r["tokens"] for r in rows), "methods": ["mattr", "mtld", "ifsz"]}


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None or math.isnan(value) else round(value, digits)


# --------------------------------------------------------------------------- #
# Frequency and dispersion
# --------------------------------------------------------------------------- #


def frequency(
    texts: Sequence[AnnotatedText], *, attribute: str = "lemma", pos: Sequence[str] | None = None,
    content_only: bool = True, minimum: int = 2, limit: int = 100, contains: str = "",
) -> dict[str, Any]:
    _require(texts)
    select = _selector(attribute, pos, content_only)
    parts, unit = _parts(texts)
    sizes = [len(words) for _, words in parts]
    counts = [Counter(_key(t, attribute) for t in words if select(t)) for _, words in parts]
    total = Counter()
    for item in counts:
        total.update(item)
    tokens = sum(sizes)
    needle = contains.casefold().strip()
    rows = []
    chosen = [(w, f) for w, f in total.most_common() if f >= minimum and (not needle or needle in w)]
    for rank, (word, f) in enumerate(chosen[: min(limit, MAX_ROWS)], 1):
        spread = [c[word] for c in counts]
        dp = stats.deviation_of_proportions(spread, sizes)
        rows.append({"rank": rank, "item": word, "f": f, "pmw": round(stats.per_million(f, tokens), 1),
                     "range": stats.range_count(spread), "dp": _round(dp[1] if dp else None), "parts": spread})
    return {"rows": rows, "total_types": len(chosen), "tokens": tokens, "attribute": attribute,
            "parts": [name for name, _ in parts], "part_unit": unit, "methods": ["dp"]}


def ngrams(
    texts: Sequence[AnnotatedText], *, n: int = 3, minimum: int = 3, limit: int = 100, contains: str = "",
) -> dict[str, Any]:
    """Recurrent word sequences inside sentences, without the ones contained in a longer row."""
    _require(texts)
    if not 2 <= n <= 8:
        raise LocalizedError("lab.ngram_size")
    parts: list[Counter[tuple[str, ...]]] = []
    for text in texts:
        counter: Counter[tuple[str, ...]] = Counter()
        for low, high in text.sentences:
            run: list[str] = []
            for token in [*text.tokens[low:high], None]:
                if token is not None and token.is_word:
                    run.append(token.norm)
                    continue
                for i in range(len(run) - n + 1):
                    counter[tuple(run[i : i + n])] += 1
                run = []
        parts.append(counter)
    total: Counter[tuple[str, ...]] = Counter()
    for counter in parts:
        total.update(counter)
    needle = contains.casefold().strip()
    chosen = [(" ".join(g), f, sum(1 for c in parts if c[g])) for g, f in total.most_common()
              if f >= minimum and (not needle or needle in " ".join(g))]
    tokens = sum(len(t.words) for t in texts)
    return {"rows": [{"rank": i, "item": g, "f": f, "pmw": round(stats.per_million(f, tokens), 1), "range": r}
                     for i, (g, f, r) in enumerate(chosen[: min(limit, MAX_ROWS)], 1)],
            "total_types": len(chosen), "tokens": tokens, "n": n, "texts": len(texts)}


# --------------------------------------------------------------------------- #
# Keyness
# --------------------------------------------------------------------------- #


def keyness(
    target: Sequence[AnnotatedText], reference: Sequence[AnnotatedText] | None = None, *,
    attribute: str = "lemma", pos: Sequence[str] | None = None, content_only: bool = True,
    minimum: int = 3, limit: int = 100, negative: bool = False, spread: bool = False,
) -> dict[str, Any]:
    """Words that set the target apart from other texts, or from general language. spread: only those of several texts."""
    _require(target)
    if reference is None:
        return _keyness_general(target, pos=pos, content_only=content_only, minimum=minimum, limit=limit, spread=spread)
    _require(reference)
    if {t.revision_id for t in target if t.revision_id} & {t.revision_id for t in reference}:
        raise LocalizedError("lab.same_document")
    if {t.language for t in target} != {t.language for t in reference}:
        raise LocalizedError("lab.same_language")
    select = _selector(attribute, pos, content_only)

    def side(texts: Sequence[AnnotatedText]) -> tuple[list[Counter[str]], list[int]]:
        return ([Counter(_key(t, attribute) for t in text.words if select(t)) for text in texts],
                [len(text.words) for text in texts])

    left, left_sizes = side(target)
    right, right_sizes = side(reference)
    a_all, b_all = sum(left, Counter()), sum(right, Counter())
    c, d = sum(left_sizes), sum(right_sizes)
    if not c or not d:
        raise LocalizedError("lab.empty_side")
    odds = stats.log_odds_dirichlet(a_all, b_all)
    by_text = len(left) >= 3 and len(right) >= 3
    rows = []
    for word in a_all.keys() | b_all.keys():
        a, b = a_all[word], b_all[word]
        if max(a, b) < minimum:
            continue
        ratio = stats.log_ratio(a, b, c, d)
        if (ratio < 0) != negative or ratio == 0:
            continue
        g2 = stats.log_likelihood(a, b, c, d)
        low, high = stats.log_ratio_interval(a, b, c, d)
        row = {"item": word, "f": a, "f_ref": b, "pmw": round(stats.per_million(a, c), 1),
               "pmw_ref": round(stats.per_million(b, d), 1), "log_ratio": round(ratio, 2),
               "low": round(low, 2), "high": round(high, 2), "g2": round(g2, 2),
               "bic": round(stats.bic_ll(g2, c + d), 1), "z": round(odds[word][1], 2) if word in odds else None,
               "range": sum(1 for x in left if x[word]), "range_ref": sum(1 for x in right if x[word]),
               "absent": not a or not b}
        row["few"] = _few(row["range_ref"], len(right)) if negative else _few(row["range"], len(left))
        if by_text:
            result = stats.mann_whitney([x[word] / n for x, n in zip(left, left_sizes, strict=True) if n],
                                        [x[word] / n for x, n in zip(right, right_sizes, strict=True) if n])
            row["p_text"], row["cliff"] = result["p"], round(result["cliffs_delta"], 2)
        rows.append(row)
    if by_text and rows:
        for row, adjusted in zip(rows, stats.benjamini_hochberg([r["p_text"] for r in rows]), strict=True):
            row["p_text"], row["p_adjusted"] = round(row["p_text"], 4), round(adjusted, 4)
    solid = [r for r in rows if r["g2"] >= 6.63 and not (spread and r["few"])]
    # Ordered by the shrunken log-odds: effect size without the noise of rare words.
    solid.sort(key=lambda r: -abs(r["z"] or 0))
    return {"rows": solid[: min(limit, MAX_ROWS)], "candidates": len(rows), "kept": len(solid), "mode": "corpus",
            "tokens": c, "tokens_ref": d, "texts": len(left), "texts_ref": len(right), "attribute": attribute,
            "text_test": by_text, "least": _least(len(left), len(right), len(rows)) if by_text else None,
            "methods": ["log_ratio", "g2", "bic", "log_odds", *(["text_test"] if by_text else [])]}


def _few(texts: int, total: int) -> bool:
    """A word of fewer than three texts, or of under 5% of them, may belong to one text and not to the whole."""
    return total >= 3 and texts < max(3, 0.05 * total)


def _least(left: int, right: int, comparisons: int = 1) -> float:
    """The smallest adjusted p within reach of a single difference: above .05, nothing could have come out firm on its own."""
    return round(min(1.0, comparisons * stats.least_p(left, right)), 4)


def _keyness_general(
    target: Sequence[AnnotatedText], *, pos: Sequence[str] | None, content_only: bool, minimum: int, limit: int, spread: bool,
) -> dict[str, Any]:
    languages = {t.language for t in target}
    if len(languages) != 1:
        raise LocalizedError("lab.same_language")
    language = languages.pop()
    if not has_frequencies(language):
        raise LocalizedError("lab.no_general_list")
    select = _selector("form", pos, content_only)
    counts = Counter(t.norm for text in target for t in text.words if select(t))
    tokens = sum(len(t.words) for t in target)
    rows, unlisted = [], []
    for word, f in counts.items():
        if f < minimum or not word.replace("-", "").isalpha():
            continue
        general = 10 ** (zipf(word, language) - 3) if zipf(word, language) > 0 else 0.0
        pmw = stats.per_million(f, tokens)
        if not general:
            unlisted.append({"item": word, "f": f})
            continue
        ratio = math.log2(pmw / general)
        texts = sum(1 for t in target if word in t.index.tables["norm"])
        if ratio > 0 and not (spread and _few(texts, len(target))):
            rows.append({"item": word, "f": f, "pmw": round(pmw, 1), "pmw_ref": round(general, 2),
                         "log_ratio": round(ratio, 2), "simple_maths": round((pmw + 100) / (general + 100), 2),
                         "range": texts, "few": _few(texts, len(target))})
    # Simple maths with n=100 (Kilgarriff 2009) favours words that are frequent and distinctive.
    rows.sort(key=lambda r: -r["simple_maths"])
    return {"rows": rows[: min(limit, MAX_ROWS)], "candidates": len(rows), "kept": len(rows), "mode": "general",
            "tokens": tokens, "texts": len(target), "attribute": "form", "text_test": False, "language": language,
            "unlisted": sorted(unlisted, key=lambda r: -r["f"])[:30], "methods": ["log_ratio", "simple_maths"]}


# --------------------------------------------------------------------------- #
# Texts to read closely
# --------------------------------------------------------------------------- #

_STRETCH = 100


def choose(
    texts: Sequence[AnnotatedText], reference: Sequence[AnnotatedText] | None = None, *, strata: Mapping[str, str] | None = None,
    scores: Mapping[str, float] | None = None, lot: int = 0, typical: int = 0, odd: int = 0, high: int = 0, low: int = 0, seed: int = 1,
) -> dict[str, Any]:
    """Texts for a close reading. Each draw is made apart, so one text can come out for two reasons.

    lot: every text has the same chance and every stratum its share. typical, odd: the most and the fewest
    keywords of the whole set per 100 words. high, low: the most and the fewest points in the screen.
    """
    _require(texts)
    lot, typical, odd, high, low = (max(0, min(n, len(texts))) for n in (lot, typical, odd, high, low))
    if not any((lot, typical, odd, high, low)):
        raise LocalizedError("choose.none")
    # By name: the same texts and seed give the same list, whatever the order they come in.
    texts, rng = sorted(texts, key=lambda t: (_label(t), t.revision_id)), random.Random(seed)
    luck, start = [rng.random() for _ in texts], int(rng.random() * len(texts))
    parts = [(strata or {}).get(t.revision_id, "") for t in texts]
    points = [(scores or {}).get(t.revision_id) for t in texts]
    if (high or low) and points.count(None) == len(points):
        raise LocalizedError("choose.no_screens")
    typicality, keywords = _typicality(texts, reference) if typical or odd else ([None] * len(texts), [])
    mixed = sorted(range(len(texts)), key=lambda i: (parts[i], luck[i]))

    def first(values: Sequence[float | None], size: int, sign: int) -> list[int]:
        return [i for _, _, i in sorted((sign * v, luck[i], i) for i, v in enumerate(values) if v is not None)[:size]]

    draws = {"lot": [mixed[(start + n * len(texts)) // lot] for n in range(lot)], "typical": first(typicality, typical, -1),
             "odd": first(typicality, odd, 1), "high": first(points, high, -1), "low": first(points, low, 1)}
    rows = [{"document": _label(texts[i]), "revision_id": texts[i].revision_id, "reasons": [name for name, found in draws.items() if i in found],
             "stratum": parts[i], "typicality": _round(typicality[i], 2), "score": _round(points[i])}
            for i in dict.fromkeys(i for found in draws.values() for i in found)]
    return {"rows": rows, "texts": len(texts), "seed": seed, "draws": {name: len(found) for name, found in draws.items() if found},
            "keywords": keywords, "short_texts": [_label(t) for t, v in zip(texts, typicality, strict=True) if v is None] if typical or odd else [],
            "unscored": points.count(None) if high or low else 0,
            "methods": [name for name, used in (("by_lot", lot), ("typicality", typical or odd), ("by_score", high or low)) if used]}


def _typicality(texts: Sequence[AnnotatedText], reference: Sequence[AnnotatedText] | None) -> tuple[list[float | None], list[str]]:
    """Mean number of different keywords in each stretch of 100 words: unlike their total, it does not grow with the length."""
    found = keyness(texts, reference, spread=True)
    keywords = {row["item"]: row for row in found["rows"]}
    if len(keywords) < 10:
        raise LocalizedError("choose.few_keywords")
    values: list[float | None] = []
    for text in texts:
        words = [_key(t, found["attribute"]) for t in text.words]
        counts = [len(keywords.keys() & words[n : n + _STRETCH]) for n in range(0, len(words) - _STRETCH + 1, _STRETCH)]
        values.append(sum(counts) / len(counts) if counts else None)
    return values, list(keywords)


# --------------------------------------------------------------------------- #
# Concordance and collocation
# --------------------------------------------------------------------------- #


def _hits(texts: Sequence[AnnotatedText], query: TokenQuery) -> list[tuple[int, int, int]]:
    return [(n, first, last) for n, text in enumerate(texts)
            for first, last in query.find(text.tokens, text.sentences, text.index)]


def concordance(
    texts: Sequence[AnnotatedText], query: str, *, context: int = 12, limit: int = 100, offset: int = 0,
    sort: str = "text", sample: int | None = None,
) -> dict[str, Any]:
    """Key word in context with exact offsets. sort: text, left, right, node. sample: how many, drawn evenly from the texts."""
    _require(texts)
    hits = _hits(texts, compile_query(query))
    total, found_in = len(hits), len({h[0] for h in hits})
    if sample is not None and 0 < sample < total:
        hits = _evenly(hits, sample)
    context = max(1, min(context, 40))

    def words(n: int, positions: Sequence[int]) -> tuple[str, ...]:
        tokens = texts[n].tokens
        return tuple(tokens[i].norm for i in positions if 0 <= i < len(tokens) and tokens[i].is_word)

    keys: dict[str, Callable[[tuple[int, int, int]], object]] = {
        "left": lambda h: words(h[0], range(h[1] - 1, h[1] - 4, -1)),
        "right": lambda h: words(h[0], range(h[2], h[2] + 3)),
        "node": lambda h: words(h[0], range(h[1], h[2])),
    }
    if sort in keys:
        hits.sort(key=keys[sort])  # type: ignore[arg-type]
    rows = []
    for n, first, last in hits[offset : offset + min(limit, MAX_ROWS)]:
        text = texts[n]
        tokens = text.tokens
        start, end = tokens[first].start, tokens[last - 1].end
        rows.append({
            "document": _label(text), "revision_id": text.revision_id, "start": start, "end": end,
            "location": text.location(start), "sentence": tokens[first].sentence,
            "left": _flat(text.text[tokens[max(0, first - context)].start : start]),
            "node": _flat(text.text[start:end]),
            "right": _flat(text.text[end : tokens[min(len(tokens), last + context) - 1].end]),
        })
    tokens_total = sum(len(t.words) for t in texts)
    return {"rows": rows, "total": total, "drawn": len(hits), "shown": len(rows), "offset": offset,
            "pmw": round(stats.per_million(total, tokens_total), 1), "tokens": tokens_total,
            "range": found_in, "texts": len(texts), "query": query, "methods": ["even_sample"] if len(hits) < total else []}


def _evenly(hits: Sequence[tuple[int, int, int]], size: int) -> list[tuple[int, int, int]]:
    """One hit of each text by lot, then another of each, until there are enough: long texts do not fill the sample."""
    rng = random.Random(_SEED)
    by_text = defaultdict(list)
    for hit in sorted(hits, key=lambda _: rng.random()):
        by_text[hit[0]].append(hit)
    turns = sorted((turn, rng.random(), hit) for found in by_text.values() for turn, hit in enumerate(found))
    return sorted(hit for _, _, hit in turns[:size])


def _flat(value: str) -> str:
    return " ".join(value.split())


def collocations(
    texts: Sequence[AnnotatedText], query: str, *, window: int = 5, minimum: int = 3, limit: int = 60,
    attribute: str = "lemma", content_only: bool = True, measure: str = "log_dice", same_sentence: bool = True,
) -> dict[str, Any]:
    """Words that keep company with the node inside a window, with several measures."""
    _require(texts)
    if measure not in {"log_dice", "mi", "mi3", "t_score", "log_likelihood", "delta_p"}:
        raise LocalizedError("lab.measure")
    window = max(1, min(window, 15))
    select = _selector(attribute, None, content_only)
    hits = _hits(texts, compile_query(query))
    if not hits:
        return {"rows": [], "node_frequency": 0, "query": query, "window": window, "methods": ["log_dice", "mi", "delta_p"]}
    totals = Counter(_key(t, attribute) for text in texts for t in text.words if select(t))
    size = sum(len(t.words) for t in texts)
    left: Counter[str] = Counter()
    right: Counter[str] = Counter()
    where: dict[str, set[int]] = defaultdict(set)
    slots = 0
    for n, first, last in hits:
        tokens = texts[n].tokens
        low, high = texts[n].sentences[tokens[first].sentence] if same_sentence else (0, len(tokens))
        for side, positions in ((left, range(first - 1, low - 1, -1)), (right, range(last, high))):
            taken = 0
            for i in positions:
                if not tokens[i].is_word:
                    continue
                taken += 1
                if taken > window:
                    break
                slots += 1
                if select(tokens[i]):
                    key = _key(tokens[i], attribute)
                    side[key] += 1
                    where[key].add(n)
    span = max(1, round(slots / len(hits)))
    rows = []
    for word in left.keys() | right.keys():
        o = left[word] + right[word]
        if o < minimum:
            continue
        scores = stats.association_measures(o, len(hits), totals[word], size, span)
        rows.append({"item": word, "f": o, "left": left[word], "right": right[word], "total": totals[word],
                     "range": len(where[word]), **{k: round(v, 4) for k, v in scores.items()}})
    rows.sort(key=lambda r: -float(r.get(measure, 0)))
    return {"rows": rows[: min(limit, MAX_ROWS)], "candidates": len(rows), "node_frequency": len(hits), "query": query,
            "window": window, "mean_span": span, "minimum": minimum, "measure": measure, "tokens": size,
            "texts": len(texts), "methods": ["log_dice", "mi", "delta_p"]}


_RELATIONS = {
    "amod": "modifier", "nmod": "complement", "nk": "modifier", "compound": "modifier", "poss": "complement",
}


def word_sketch(texts: Sequence[AnnotatedText], query: str, *, minimum: int = 1, limit: int = 15) -> dict[str, Any]:
    """What the node does and what is done to it, from the parse of every sentence."""
    _require(texts)
    if not all(text.parsed for text in texts):
        raise LocalizedError("lab.needs_parser")
    groups: dict[str, Counter[str]] = {name: Counter() for name in
                                       ("modifiers", "complements", "subject_of", "object_of", "passive_subject_of",
                                        "predicated_as", "coordinated", "modal_with")}
    nodes = 0
    for n, first, last in _hits(texts, compile_query(query)):
        nodes += 1
        text = texts[n]
        heads = {i for i in range(first, last) if text.tokens[i].is_word and not first <= text.tokens[i].head < last or text.tokens[i].head == i}
        by_subject, by_object = _clause_index(text)
        for i in heads:
            token = text.tokens[i]
            for j in _dependents(text).get(i, ()):
                child = text.tokens[j]
                if child.dep in {"amod", "nk"} and child.pos == "ADJ":
                    groups["modifiers"][child.lemma.casefold()] += 1
                elif child.dep in {"nmod", "poss", "compound"} and child.is_word:
                    groups["complements"][child.lemma.casefold()] += 1
                elif child.dep in {"conj", "cj"}:
                    groups["coordinated"][child.lemma.casefold()] += 1
            if token.dep in {"conj", "cj"}:
                groups["coordinated"][token.head_lemma.casefold()] += 1
            for clause in by_subject.get(i, ()):
                verb = f"no {clause.lemma}" if clause.negated else clause.lemma
                if clause.voice == "copular":
                    groups["predicated_as"][verb] += 1
                elif clause.voice in {"passive", "passive_no_agent", "se_passive"}:
                    groups["passive_subject_of"][verb] += 1
                else:
                    groups["subject_of"][verb] += 1
                if clause.modal:
                    groups["modal_with"][clause.modal] += 1
            for clause in by_object.get(i, ()):
                groups["object_of"][clause.lemma] += 1
    return {"query": query, "node_frequency": nodes,
            "relations": {name: [{"item": w, "f": f} for w, f in counter.most_common(limit) if f >= minimum]
                          for name, counter in groups.items()}}


def _dependents(text: AnnotatedText) -> dict[int, list[int]]:
    if "dependents" not in text.cache:
        result: dict[int, list[int]] = defaultdict(list)
        for token in text.tokens:
            if token.head != token.i:
                result[token.head].append(token.i)
        text.cache["dependents"] = result
    return text.cache["dependents"]


def _clause_index(text: AnnotatedText) -> tuple[dict, dict]:
    if "clause_index" not in text.cache:
        subjects, objects = defaultdict(list), defaultdict(list)
        for clause in clauses(text):
            if clause.subject is not None:
                subjects[clause.subject].append(clause)
            for item in clause.objects:
                objects[item].append(clause)
        text.cache["clause_index"] = (subjects, objects)
    return text.cache["clause_index"]


# --------------------------------------------------------------------------- #
# Distribution and comparison between groups
# --------------------------------------------------------------------------- #


def distribution(
    texts: Sequence[AnnotatedText], queries: Mapping[str, str], dates: Mapping[str, tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """Where each query occurs: relative positions for a barcode, counts per text and the date of each one."""
    _require(texts)
    if not queries or len(queries) > 12:
        raise LocalizedError("lab.queries")
    sizes = [len(t.words) for t in texts]
    series = []
    for label, source in queries.items():
        query = compile_query(source)
        positions, counts = [], []
        for text in texts:
            found = [first / max(1, len(text.tokens)) for first, _ in query.find(text.tokens, text.sentences, text.index)]
            positions.append([round(p, 4) for p in found])
            counts.append(len(found))
        dp = stats.deviation_of_proportions(counts, sizes) if len(texts) > 1 else None
        rates = [stats.per_million(c, s) for c, s in zip(counts, sizes, strict=True)]
        series.append({"label": label, "query": source, "total": sum(counts), "counts": counts,
                       "pmw": [round(r, 1) for r in rates], "positions": positions,
                       "range": stats.range_count(counts), "dp": _round(dp[1] if dp else None),
                       "juilland_d": _round(stats.juilland_d(rates))})
    return {"texts": [_label(t) for t in texts], "dates": [(dates or {}).get(t.revision_id) for t in texts], "sizes": sizes, "series": series,
            "methods": ["dp"]}


def compare_query(
    groups: Mapping[str, Sequence[AnnotatedText]], query: str, dates: Mapping[str, tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """Rate of one query in two or more groups of texts, one value per text."""
    if len(groups) < 2:
        raise LocalizedError("lab.two_groups")
    compiled = compile_query(query)
    rows, rates_by_group = [], []
    for name, texts in groups.items():
        _require(texts)
        counts = [sum(1 for _ in compiled.find(t.tokens, t.sentences, t.index)) for t in texts]
        sizes = [len(t.words) for t in texts]
        rates = [stats.per_million(c, s) for c, s in zip(counts, sizes, strict=True)]
        rates_by_group.append(rates)
        interval = stats.bootstrap_interval(rates) if len(rates) >= 3 else None
        rows.append({"group": name, "texts": len(texts), "f": sum(counts), "tokens": sum(sizes),
                     "pmw": round(stats.per_million(sum(counts), sum(sizes)), 1),
                     "mean_rate": round(sum(rates) / len(rates), 1), "rates": [round(r, 1) for r in rates],
                     "documents": [_label(t) for t in texts], "dates": [(dates or {}).get(t.revision_id) for t in texts],
                     "interval": [round(v, 1) for v in interval] if interval else None})
    result: dict[str, Any] = {"query": query, "groups": rows, "methods": ["log_ratio", "text_test"]}
    if len(rows) == 2:
        a, b = rows
        result["log_ratio"] = round(stats.log_ratio(a["f"], b["f"], a["tokens"], b["tokens"]), 2)
        result["g2"] = round(stats.log_likelihood(a["f"], b["f"], a["tokens"], b["tokens"]), 2)
        if min(len(rates_by_group[0]), len(rates_by_group[1])) >= 3:
            test = stats.mann_whitney(*rates_by_group)
            result["text_test"] = {"u": test["u"], "p": round(test["p"], 4), "cliffs_delta": round(test["cliffs_delta"], 2),
                                   "permutation_p": round(stats.permutation_test(*rates_by_group), 4),
                                   "least": _least(len(rates_by_group[0]), len(rates_by_group[1]))}
    return result


# Rates per thousand words of forms that the grammar layer locates.
FEATURES: dict[str, tuple[str, str]] = {
    "passive": ("agency", "passive"), "passive_no_agent": ("agency", "passive_no_agent"),
    "se_passive": ("agency", "se_passive"), "impersonal": ("agency", "impersonal"),
    "nominalization": ("agency", "nominalization"), "we": ("person", "we"), "i": ("person", "i"),
    "they": ("person", "they"), "you": ("person", "you"), "obligation": ("modality", "obligation"),
    "possibility": ("modality", "possibility"), "certainty": ("modality", "certainty"),
    "volition": ("modality", "volition"), "negation": ("polarity", "negation"),
    "reported": ("evidentiality", "reported"), "reporting_verb": ("evidentiality", "reporting_verb"),
    "absolute": ("intensification", "absolute"), "booster": ("intensification", "booster"),
    "hedge": ("mitigation", "hedge"), "cause": ("connectives", "cause"), "contrast": ("connectives", "contrast"),
    "consequence": ("connectives", "consequence"), "concession": ("connectives", "concession"),
    "condition": ("connectives", "condition"), "change_of_state": ("presupposition", "change_of_state"),
}


def feature_table(groups: Mapping[str, Sequence[AnnotatedText]]) -> dict[str, Any]:
    """Discourse features per thousand words, comparable across texts.

    How much the texts differ is described, never tested, because the words of a text depend on
    each other. Two groups of texts are tested, with one value per text.
    """
    rows, rates = [], {}
    for group, texts in groups.items():
        _require(texts)
        rates[group] = {name: [] for name in FEATURES}
        for text in texts:
            found = Counter((m.layer, m.type) for m in discourse_marks(text))
            size = len(text.words)
            counts = {name: found[key] for name, key in FEATURES.items()}
            for name, n in counts.items():
                rates[group][name].append(1000 * n / size if size else 0.0)
            rows.append({"document": _label(text), "revision_id": text.revision_id, "group": group, "tokens": size, "counts": counts,
                         "rates": {name: round(rates[group][name][-1], 2) for name in FEATURES}})
    differences = {}
    if len(rows) >= 2:
        for name in FEATURES:
            table: dict[str, Any] = stats.chi_square([[r["counts"][name], r["tokens"] - r["counts"][name]] for r in rows if r["tokens"]])
            differences[name] = {"cramers_v": round(float(table["cramers_v"]), 3), "valid": table["valid"]}
    result: dict[str, Any] = {"features": list(FEATURES), "groups": [], "differences": differences, "methods": ["cramers_v"],
                              "parsed": all(t.parsed for texts in groups.values() for t in texts)}
    if len(groups) > 1:
        result["groups"] = [{"group": group, "texts": len(texts), "means": {name: round(sum(v) / len(v), 2) for name, v in rates[group].items()}}
                            for group, texts in groups.items()]
    if len(groups) == 2 and min(len(texts) for texts in groups.values()) >= 3:
        left, right = rates.values()
        tests = {name: stats.mann_whitney(left[name], right[name]) for name in FEATURES}
        adjusted = stats.holm([t["p"] for t in tests.values()])
        first, second = map(len, groups.values())
        result["text_test"] = {"least": _least(first, second, len(FEATURES)),
                               "features": {name: {"p": round(t["p"], 4), "p_adjusted": round(p, 4), "cliffs_delta": round(t["cliffs_delta"], 2)}
                                            for (name, t), p in zip(tests.items(), adjusted, strict=True)}}
        result["methods"].append("text_test")
    return result | {"rows": rows}


def stylometry(texts: Sequence[AnnotatedText], *, words: int = 150) -> dict[str, Any]:
    """Distances between texts by their most frequent words, with a cluster tree and a map."""
    if len(texts) < 3:
        raise LocalizedError("lab.three_texts")
    if len({t.language for t in texts}) != 1:
        raise LocalizedError("lab.same_language")
    names = []
    for text in texts:
        name = _label(text)
        while name in names:
            name += " ·"
        names.append(name)
    counts = [Counter(t.norm for t in text.words) for text in texts]
    sizes = [sum(c.values()) for c in counts]
    if min(sizes) < 300:
        raise LocalizedError("lab.short_texts", n=300)
    total = sum(counts, Counter())
    features = [w for w, _ in total.most_common(words) if sum(1 for c in counts if c[w]) >= 2]
    profiles = {name: {w: c[w] / n for w in features} for name, c, n in zip(names, counts, sizes, strict=True)}
    distances = stats.burrows_delta(profiles, features, cosine=True)
    top = features[:40]
    table = [[c[w] for w in top] for c in counts]
    ca = stats.correspondence_analysis(table)
    return {"texts": names, "sizes": sizes, "features": len(features),
            "distances": [{"a": a, "b": b, "delta": round(v, 3)} for (a, b), v in sorted(distances.items(), key=lambda x: x[1])],
            "tree": stats.average_linkage(names, distances), "correspondence": ca, "correspondence_words": top,
            "short_texts": [n for n, s in zip(names, sizes, strict=True) if s < 2_000], "methods": ["delta", "ca"]}


def agreement(units: Sequence[Sequence[str | float | None]], level: str = "nominal") -> dict[str, Any]:
    """Agreement between two or more coders over the same units."""
    complete = [u for u in units if len([v for v in u if v is not None]) >= 2]
    if len(complete) < 2:
        raise LocalizedError("lab.two_coders")
    alpha = stats.krippendorff_alpha(complete, level)
    result: dict[str, Any] = {"units": len(complete), "level": level, "alpha": _round(alpha)}
    if all(len(u) == 2 and None not in u for u in complete) and level == "nominal":
        first, second = [u[0] for u in complete], [u[1] for u in complete]
        result |= {"percent": round(stats.percent_agreement(first, second), 3),
                   "kappa": _round(stats.cohen_kappa(first, second)), "ac1": _round(stats.gwet_ac1(first, second)),
                   "confusion": [{"first": a, "second": b, "n": n}
                                 for (a, b), n in Counter(zip(first, second, strict=True)).most_common()]}
    result["reading"] = (
        "none" if alpha is None else "reliable" if alpha >= 0.8 else "tentative" if alpha >= 0.667 else "insufficient"
    )
    return result
