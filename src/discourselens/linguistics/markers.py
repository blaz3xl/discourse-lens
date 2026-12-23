"""Ten markers of a text, each tied to one phenomenon, with the laboratory's own reference ranges.

A marker is a proportion that anyone can recount: so many cases out of so many occasions.
It says that something is frequent, never why, and it is not a diagnosis. The usual values
depend on the genre, so they come from reference texts that the researcher chooses.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..locales import LocalizedError
from . import stats
from .annotate import AnnotatedText, Token
from .grammar import (
    actor_kind,
    children_of,
    clauses,
    discourse_marks,
    lexicon,
    name_query,
    word_sets,
)

MARKERS = (
    "hidden_agent", "actions_as_nouns", "qualified_groups", "blanket_groups", "dehumanising", "negative_company",
    "we_and_they", "named_actors", "loaded_words", "unsourced_certainty",
)
MIN_CASES = 10  # occasions needed before a proportion is compared
MIN_REFERENCE = 20  # texts needed before talking of a usual range
SOLID_REFERENCE = 120  # reference individuals that clinical laboratories ask for
_NO_AGENT = {"passive_no_agent", "se_passive", "impersonal"}
_NAMED = {"named_person", "named_organisation", "institution"}
_MIN_QUOTE = 5  # shorter quotations are the author's own scare quotes
_EXAMPLES = 6


@dataclass
class _Count:
    cases: list[int] = field(default_factory=list)  # tokens where the phenomenon is
    base: int = 0
    harm: set[int] = field(default_factory=set)  # cases that name a harm: the first to read


def quoted_tokens(annotated: AnnotatedText) -> set[int]:
    """Tokens inside quotation marks: words of others, not of the author."""
    result: set[int] = set()
    opened: tuple[int, str] | None = None
    paragraph = 0
    for token in annotated.tokens:
        while paragraph < len(annotated.paragraphs) and token.start >= annotated.paragraphs[paragraph][1]:
            paragraph += 1
            opened = None  # a quotation that never closes is not trusted
        if opened is None:
            if token.text in {"«", "“", "„", '"', "‹"}:
                opened = token.i, {"«": "»", "“": "”", "„": "“”", '"': '"', "‹": "›"}[token.text]
        elif token.text in opened[1] and token.text:
            inside = range(opened[0] + 1, token.i)
            if sum(annotated.tokens[i].is_word for i in inside) >= _MIN_QUOTE:
                result.update(inside)
            opened = None
    return result


def _groups(annotated: AnnotatedText, focus: Sequence[str], own: Callable[[int], bool]) -> set[int]:
    if focus:
        found: set[int] = set()
        for name in focus:
            for first, last in name_query(name).find(annotated.tokens, annotated.sentences, annotated.index):
                found.update(i for i in range(first, last) if own(i))
        return found
    sets = word_sets(annotated.language)
    return {t.i for t in annotated.tokens if own(t.i) and actor_kind(t, sets) in {"collective", "category"}}


def _blanket(annotated: AnnotatedText, kids: Sequence[Token]) -> bool:
    """"Los extranjeros", "immigrants": the whole group, with nothing that says which ones or how many."""
    if any(k.pos in {"ADJ", "NUM", "VERB", "NOUN", "PROPN"} and not k.dep.startswith(("conj", "cc")) for k in kids):
        return False
    determiners = [k for k in kids if k.pos == "DET"]
    return all(k.feature("Definite") == "Def" for k in determiners) and (annotated.language != "en" or not determiners)


def count(annotated: AnnotatedText, focus: Sequence[str] = (), *, quotations: bool = False) -> dict[str, _Count]:
    """Cases and occasions of every marker in one text."""
    if not annotated.parsed or lexicon(annotated.language) is None:
        raise LocalizedError("lab.needs_parser")
    tokens = annotated.tokens
    children = children_of(tokens)
    sets = word_sets(annotated.language)
    outside = set() if quotations else quoted_tokens(annotated)

    def own(index: int) -> bool:
        return index not in outside

    result = {key: _Count() for key in MARKERS}

    def add(key: str, index: int, case: bool) -> None:
        result[key].base += 1
        if case:
            result[key].cases.append(index)

    harm_verbs, harm_nouns, creatures = sets["harm_verbs"], sets["harm_nouns"], sets["dehumanising"]
    groups = _groups(annotated, focus, own)
    group_sentences = {tokens[i].sentence for i in groups}
    described: set[int] = set()

    for clause in clauses(annotated):
        if own(clause.predicate):
            if clause.process == "material":
                add("actions_as_nouns", clause.predicate, False)
                if clause.voice in _NO_AGENT or clause.voice == "passive" or (clause.voice == "active" and clause.objects):
                    add("hidden_agent", clause.predicate, clause.voice in _NO_AGENT)
            if clause.voice == "copular" and clause.subject is not None:
                described.add(clause.subject)
    nouns = {m.first for m in discourse_marks(annotated, ("agency",)) if m.type == "nominalization"}
    for token in tokens:
        if not own(token.i) or not token.is_word:
            continue
        result["loaded_words"].base += 1
        lemma = token.lemma.casefold()
        if token.i in nouns or (token.pos == "NOUN" and lemma in harm_nouns):
            add("actions_as_nouns", token.i, True)
        kind = actor_kind(token, sets)
        before = tokens[token.i - 1] if token.i else None
        if kind and not (before and before.pos == token.pos == "PROPN" and before.ent == token.ent):  # "Ana Ruiz" is one person
            add("named_actors", token.i, kind in _NAMED)
        if token.i in groups:
            kids = [tokens[i] for i in children[token.i]]
            add("qualified_groups", token.i, token.i in described or any(
                k.pos == "ADJ" and not k.feature("NumType") and not k.feature("PronType") for k in kids))
            if token.feature("Number") == "Plur":
                add("blanket_groups", token.i, _blanket(annotated, kids))
    for key in ("hidden_agent", "actions_as_nouns"):
        result[key].cases.sort()
        result[key].harm = {i for i in result[key].cases if tokens[i].lemma.casefold() in harm_verbs | harm_nouns}

    persons: dict[int, int] = {}
    marks = discourse_marks(annotated, ("person", "evaluation", "intensification", "mitigation", "modality", "evidentiality"))
    for mark in marks:
        if not own(mark.first):
            continue
        if mark.layer == "person":
            if mark.type in {"we", "they"}:
                persons.setdefault(mark.sentence, mark.first)
        elif mark.layer == "evaluation" or (mark.layer == "intensification" and mark.type in {"absolute", "superlative", "booster"}):
            result["loaded_words"].cases.append(mark.first)
            if mark.layer == "evaluation" and mark.sentence in group_sentences and not groups & set(range(mark.first, mark.last)):
                add("negative_company", mark.first, mark.type == "negative")
        elif mark.type in {"certainty", "common_knowledge"}:
            add("unsourced_certainty", mark.first, True)
        elif mark.type in {"probability", "possibility", "hedge", "reported", "evidence", "reporting_verb"}:
            add("unsourced_certainty", mark.first, False)
    images: dict[int, int] = {}
    for token in tokens:
        if token.i not in groups and own(token.i) and token.sentence in group_sentences and token.lemma.casefold() in creatures:
            images.setdefault(token.sentence, token.i)
    result["dehumanising"] = _Count(sorted(images.values()), len(group_sentences))
    spoken = {t.sentence for t in tokens if t.is_word and own(t.i)}
    result["we_and_they"] = _Count(sorted(persons.values()), len(spoken))
    return result


def markers(
    texts: Sequence[AnnotatedText], reference: Sequence[AnnotatedText] = (), focus: Sequence[str] = (), *, quotations: bool = False,
) -> dict[str, Any]:
    """The markers of each text and, with reference texts, how unusual each value is among them."""
    chosen = {t.revision_id for t in texts}
    usual: dict[str, list[float]] = {key: [] for key in MARKERS}
    others = [t for t in reference if t.revision_id not in chosen]
    for annotated in others:
        for key, found in count(annotated, focus, quotations=quotations).items():
            if found.base >= MIN_CASES:
                usual[key].append(len(found.cases) / found.base)
    ranges = {}
    for key, values in usual.items():
        values.sort()
        if values:
            enough = len(values) >= MIN_REFERENCE
            ranges[key] = {"texts": len(values), "median": _round(_quantile(values, 0.5)),
                           "low": _round(_quantile(values, 0.05)) if enough else None, "high": _round(_quantile(values, 0.95)) if enough else None}
    documents = []
    for annotated in texts:
        rows = []
        for key, found in count(annotated, focus, quotations=quotations).items():
            cases = len(found.cases)
            low, high = stats.wilson_interval(cases, found.base)
            value = cases / found.base if found.base else None
            row: dict[str, Any] = {"marker": key, "cases": cases, "base": found.base, "value": _round(value),
                                   "low": _round(low) if found.base else None, "high": _round(high) if found.base else None,
                                   "status": _status(value, found.base, ranges.get(key)), "percentile": None,
                                   "harm": len(found.harm) if key in {"hidden_agent", "actions_as_nouns"} else None,
                                   "examples": [_example(annotated, index) for index in _spread(sorted(found.harm)) or _spread(found.cases)]}
            if value is not None and row["status"] in {"below", "within", "above"}:
                known = usual[key]
                row["percentile"] = round(100 * (bisect_left(known, value) + bisect_right(known, value)) / (2 * len(known)))
            rows.append(row)
        documents.append({"document": annotated.name, "revision_id": annotated.revision_id, "language": annotated.language,
                          "words": len(annotated.words), "quoted": sum(annotated.tokens[i].is_word for i in quoted_tokens(annotated)),
                          "markers": rows})
    warnings = ["marker_not_diagnosis"]
    if others and len(others) < SOLID_REFERENCE:
        warnings.append("small_reference")
    if len({t.language for t in [*texts, *others]}) > 1:
        warnings.append("mixed_languages")
    return {"documents": documents, "reference": ranges, "reference_texts": len(others), "min_cases": MIN_CASES,
            "warnings": warnings, "methods": ["wilson", "reference_range"]}


def _status(value: float | None, base: int, usual: dict[str, Any] | None) -> str:
    if value is None or base < MIN_CASES:
        return "few"
    if usual is None or usual["low"] is None:
        return "no_reference"
    return "below" if value < usual["low"] else "above" if value > usual["high"] else "within"


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _spread(cases: Sequence[int]) -> list[int]:
    """A few cases from the whole text, not only from its beginning."""
    if len(cases) <= _EXAMPLES:
        return list(cases)
    return [cases[i * (len(cases) - 1) // (_EXAMPLES - 1)] for i in range(_EXAMPLES)]


def _example(annotated: AnnotatedText, index: int) -> dict[str, Any]:
    token = annotated.tokens[index]
    return {"form": token.text, "location": annotated.location(token.start), "start": token.start, "end": token.end,
            "sentence": annotated.sentence_text(token.sentence)}
