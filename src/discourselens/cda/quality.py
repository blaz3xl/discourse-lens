"""Deterministic checks that reject the habits of a weak analysis.

They follow the shortcomings listed by Antaki, Billig, Edwards and Potter (2003):
summary, side-taking, isolated quotation, circularity, false survey and spotting.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

from ..locales import catalog
from ..locales import text as message

CITATION = r"P\d+\.\d+"
_BRACKET = re.compile(r"\[[^\]]*P\d+\.\d+[^\]]*\]")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])")


class _Rules(NamedTuple):
    formulas: tuple[str, ...]
    hedges: re.Pattern[str]
    spotting: re.Pattern[str]
    not_ideologies: re.Pattern[str]
    unestablished: re.Pattern[str]


@lru_cache(maxsize=8)
def _rules(language: str) -> _Rules:
    rules = catalog(language, "quality")
    spotting = rf"\b(?:{rules['spotting_verbs']})\b[^.]{{0,60}}\b(?:{rules['spotting_devices']})\b[^.]{{0,40}}\."
    return _Rules(tuple(rules["empty_formulas"]), *(re.compile(pattern, re.IGNORECASE) for pattern in (
        rf"\b(?:{rules['hedges']})\b", spotting, rules["not_ideologies"], rules["unestablished"])))


def citations(text: str) -> list[str]:
    return re.findall(CITATION, text)


def check_section(
    text: str, *, known: Collection[str], numbers: Collection[str], minimum_words: int, minimum_citations: int,
    language: str,
) -> list[str]:
    """Problems of one essay section, worded as instructions to fix them."""
    rules = _rules(language)
    problems: list[str] = []
    cited = citations(text)
    unknown = sorted({c for c in cited if c not in known})
    if unknown:
        problems.append(message(language, "quality.unknown_ids", ids=", ".join(unknown)))
    if len(set(cited) - set(unknown)) < minimum_citations:
        problems.append(message(language, "quality.few_citations", n=minimum_citations))
    plain = _BRACKET.sub("", text)
    words = re.findall(r"\w+", plain)
    if len(words) < minimum_words:
        problems.append(message(language, "quality.short", n=len(words), minimum=minimum_words))
    foreign = sorted({n for n in _NUMBER.findall(plain) if _canonical(n) not in numbers and len(n) > 1})
    if foreign:
        problems.append(message(language, "quality.numbers", numbers=", ".join(foreign)))
    lowered = plain.casefold()
    formulas = [f for f in rules.formulas if f in lowered]
    if formulas:
        problems.append(message(language, "quality.formulas", items="; ".join(formulas)))
    hedges = rules.hedges.findall(plain)
    if words and len(hedges) / len(words) > 0.012:
        problems.append(message(language, "quality.hedges", n=len(hedges),
                                items=", ".join(sorted({h.casefold() for h in hedges})[:6])))
    spotted = [m.group(0) for m in rules.spotting.finditer(plain)]
    if spotted:
        problems.append(message(language, "quality.spotting", item=spotted[0].strip()))
    for paragraph in [p for p in text.split("\n\n") if p.strip() and not p.lstrip().startswith("#")]:
        count = len(citations(paragraph))
        size = len(re.findall(r"\w+", _BRACKET.sub("", paragraph)))
        if count and size < 22 * min(count, 4):
            problems.append(message(language, "quality.quote_pile", item=" ".join(paragraph.split()[:12])))
            break
    return problems


def _canonical(number: str) -> str:
    return number.replace(",", ".").rstrip("0").rstrip(".") if re.search(r"[.,]", number) else number


def allowed_numbers(*sources: str) -> set[str]:
    return {_canonical(n) for source in sources for n in _NUMBER.findall(source)}


def established(power: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The known relations of power. What the text says about who is in charge is what it represents, not a fact."""
    return [g for g in power["groups"] if g["power"] != "unclear" and g["basis"] != "text"]


def check_power(power: Mapping[str, Any], *, language: str) -> list[str]:
    if not power["groups"] and not power["why"]:
        return [message(language, "quality.no_power")]
    problems = [message(language, "quality.power_from_text", item=g["who"])
                for g in power["groups"] if g["power"] != "unclear" and g["basis"] == "text"]
    if power["orientation"] != "unclear" and not established(power):
        problems.append(message(language, "quality.no_orientation"))
    return problems


def check_findings(
    findings: Sequence[Mapping[str, object]], *, positions: Mapping[str, float], actors: Collection[str], language: str,
) -> list[str]:
    """A finding explains a form in three steps: the other forms, the reader and society. A label takes none."""
    problems = []
    named = re.compile("|".join(rf"(?<!\w){re.escape(name)}(?!\w)" for name in actors) or r"(?!)", re.IGNORECASE)
    if len(findings) < 5:
        problems.append(message(language, "quality.few_findings"))
    if len({f.get("level") for f in findings}) < 3 and len(findings) >= 5:
        problems.append(message(language, "quality.few_levels"))
    for number, finding in enumerate(findings, 1):
        evidence = [e for e in finding.get("evidence", ()) if isinstance(e, str)]  # type: ignore[union-attr]
        relation, society = str(finding.get("relation") or ""), str(finding.get("society") or "")
        missing = [e for e in dict.fromkeys([*evidence, *citations(relation)]) if e not in positions]
        label = f"F{number} ({finding.get('title')})"
        if missing:
            problems.append(message(language, "quality.missing_ids", item=label, ids=", ".join(missing)))
        valid = [e for e in evidence if e in positions]
        if len(valid) < 2:
            problems.append(message(language, "quality.two_propositions", item=label))
        if len(str(finding.get("alternative") or "")) < 15:
            problems.append(message(language, "quality.no_alternative", item=label))
        if not {c for c in citations(relation) if c in positions} - set(evidence):
            problems.append(message(language, "quality.no_relation", item=label))
        if len(str(finding.get("model") or "")) < 15:
            problems.append(message(language, "quality.no_model", item=label))
        if not named.search(society) and not _rules(language).unestablished.search(society):
            problems.append(message(language, "quality.no_society", item=label))
        if len(str(finding.get("rival") or "")) < 15:
            problems.append(message(language, "quality.no_rival", item=label))
    return problems


def check_ideology(model: Mapping[str, object], *, positions: Mapping[str, float], language: str) -> list[str]:
    problems: list[str] = []
    not_ideology = _rules(language).not_ideologies
    slots = {s["category"] for s in model.get("schema", ())}  # type: ignore[union-attr,index]
    absent = {"identity", "activities", "goals", "norms_values", "group_relations", "resources"} - slots
    if absent:
        problems.append(message(language, "quality.schema", items=", ".join(sorted(absent))))
    cells = {s["cell"] for s in model.get("square", ())}  # type: ignore[union-attr,index]
    empty = {"us_good", "them_bad", "us_bad_mitigated", "them_good_mitigated"} - cells
    if empty:
        problems.append(message(language, "quality.square", items=", ".join(sorted(empty))))
    ideologies = model.get("ideologies", ())
    if not ideologies:
        problems.append(message(language, "quality.no_ideology"))
    for item in ideologies:  # type: ignore[union-attr]
        evidence = [e for e in item["evidence"] if e in positions]
        name = item["name"]
        if not_ideology.search(name):
            problems.append(message(language, "quality.not_ideology", item=name))
        if item["strength"] == "central":
            spread = {int(positions[e] * 3) for e in evidence}
            if len(evidence) < 4 or len(spread) < 2:
                problems.append(message(language, "quality.not_central", item=name))
        if len(item.get("rival") or "") < 15:
            problems.append(message(language, "quality.ideology_rival", item=name))
    if len(ideologies) > 1 and not model.get("configuration"):  # type: ignore[arg-type]
        problems.append(message(language, "quality.no_configuration"))
    unknown = sorted({e for e in evidence_of(model) if e not in positions})
    if unknown:
        problems.append(message(language, "quality.unknown_ids", ids=", ".join(unknown[:15])))
    return problems


def evidence_of(value: object) -> list[str]:
    """Every proposition identifier used as evidence inside a nested result."""
    if isinstance(value, Mapping):
        own = [e for e in value.get("evidence") or () if isinstance(e, str)]
        return own + [e for v in value.values() if isinstance(v, (Mapping, list)) for e in evidence_of(v)]
    if isinstance(value, list):
        return [e for item in value for e in evidence_of(item)]
    return []
