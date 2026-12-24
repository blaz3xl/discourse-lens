"""Deterministic checks that reject the habits of a weak analysis.

They follow the shortcomings listed by Antaki, Billig, Edwards and Potter (2003):
summary, side-taking, isolated quotation, circularity, false survey and spotting.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

from ..locales import catalog
from ..locales import text as message

CITATION = r"P\d+\.\d+"
_BRACKET = re.compile(r"\[[^\]]*P\d+\.\d+[^\]]*\]")
_QUOTED = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"]*\"")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?![\w])")
REPEATED = 3  # propositions with the same code: fewer may be chance
FULL = 40  # propositions, some two segments, from which everything is asked. A judgement, not a measurement


class _Rules(NamedTuple):
    formulas: tuple[str, ...]
    hedges: re.Pattern[str]
    spotting: re.Pattern[str]
    not_ideologies: re.Pattern[str]
    unestablished: re.Pattern[str]
    manipulation: re.Pattern[str]


@lru_cache(maxsize=8)
def _rules(language: str) -> _Rules:
    rules = catalog(language, "quality")
    spotting = rf"\b(?:{rules['spotting_verbs']})\b[^.]{{0,60}}\b(?:{rules['spotting_devices']})\b[^.]{{0,40}}\."
    return _Rules(tuple(rules["empty_formulas"]), *(re.compile(pattern, re.IGNORECASE) for pattern in (
        rf"\b(?:{rules['hedges']})\b", spotting, rules["not_ideologies"], rules["unestablished"], rules["manipulation"])))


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


def names_manipulation(text: str, language: str) -> bool:
    """Whether the writer uses the word, not a quotation."""
    return bool(_rules(language).manipulation.search(_QUOTED.sub("", text)))


def check_manipulation(text: str, answers: Mapping[str, Any] | None, *, known: Collection[str], language: str) -> list[str]:
    """Persuasion becomes manipulation in a situation, so whoever uses the word has to describe it (van Dijk, 2006)."""
    if not names_manipulation(text, language):
        return []
    answers = answers or {}
    left = [k for k in ("speaker", "recipients", "interests", "event", "defence") if len(answers.get(k, "")) < 15]
    if not set(answers.get("evidence", ())) & set(known):
        left.append("evidence")
    return [message(language, "quality.manipulation", items=", ".join(left))] if left else []


def _canonical(number: str) -> str:
    return number.replace(",", ".").rstrip("0").rstrip(".") if re.search(r"[.,]", number) else number


def allowed_numbers(*sources: str) -> set[str]:
    return {_canonical(n) for source in sources for n in _NUMBER.findall(source)}


def established(power: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The known relations of power. What the text says about who is in charge is what it represents, not a fact."""
    return [g for g in power["groups"] if g["power"] != "unclear" and g["basis"] != "text"]


def share(propositions: int) -> float:
    """How much of the full extent a text can give: never less than a quarter."""
    return max(0.25, min(1.0, propositions / FULL))


def check_power(power: Mapping[str, Any], *, language: str) -> list[str]:
    if not power["groups"] and not power["why"]:
        return [message(language, "quality.no_power")]
    problems = [message(language, "quality.power_from_text", item=g["who"])
                for g in power["groups"] if g["power"] != "unclear" and g["basis"] == "text"]
    if power["orientation"] != "unclear" and not established(power):
        problems.append(message(language, "quality.no_orientation"))
    return problems


def check_derivation(derivation: Sequence[Mapping[str, Any]], *, positions: Mapping[str, float], language: str) -> list[str]:
    """The global idea has to say what became of every segment read."""
    segment = {pid: int(pid[1:].partition(".")[0]) for pid in positions}
    left = sorted(set(segment.values()) - {segment[e] for step in derivation for e in step["evidence"] if e in segment})
    return [message(language, "quality.derivation", items=", ".join(map(str, left[:15])))] if left else []


def check_findings(
    findings: Sequence[Mapping[str, Any]], *, positions: Mapping[str, float], actors: Collection[str], language: str,
) -> list[str]:
    """A finding explains a form in three steps: the other forms, the reader and society. A label takes none."""
    problems = []
    named = re.compile("|".join(rf"(?<!\w){re.escape(name)}(?!\w)" for name in actors) or r"(?!)", re.IGNORECASE)
    wanted = min(round(5 * share(len(positions))), len(positions) // 3)  # each one takes three propositions
    if len(findings) < wanted:
        problems.append(message(language, "quality.few_findings", n=wanted))
    elif len({f.get("level") for f in findings}) < min(3, wanted):
        problems.append(message(language, "quality.few_levels"))
    for number, finding in enumerate(findings, 1):
        label = f"F{number} ({finding['title']})"
        evidence, society = finding["evidence"], finding.get("society", "")
        related = citations(finding.get("relation", ""))
        if missing := [e for e in dict.fromkeys([*evidence, *related]) if e not in positions]:
            problems.append(message(language, "quality.missing_ids", item=label, ids=", ".join(missing)))
        if len({e for e in evidence if e in positions}) < 2:
            problems.append(message(language, "quality.two_propositions", item=label))
        if not {e for e in related if e in positions} - set(evidence):
            problems.append(message(language, "quality.no_relation", item=label))
        if not named.search(society) and not _rules(language).unestablished.search(society):
            problems.append(message(language, "quality.no_society", item=label))
        problems += [message(language, f"quality.no_{key}", item=label) for key in ("model", "alternative", "rival") if len(finding.get(key, "")) < 15]
        problems += [message(language, "quality.no_source", item=label, content=k["content"])
                     for k in finding.get("knowledge", ()) if k["status"] in {"disputed", "false"} and not (k["who"] and k["evidence"])]
    return problems


def check_ideology(
    model: Mapping[str, Any], *, positions: Mapping[str, float], own: Sequence[Mapping[str, Any]], language: str,
) -> list[str]:
    """The schema and the square are a way of looking, not a form to fill in: what the text repeats has to be explained."""
    problems: list[str] = []
    not_ideology = _rules(language).not_ideologies
    for key, code, field in (("schema", "category", "category"), ("square", "cell", "square")):
        repeated = {value for value, n in Counter(p[field] for p in own).items() if n >= REPEATED} - {"none"}
        if left := repeated - {x[code] for x in model[key]}:
            problems.append(message(language, f"quality.{key}", items=", ".join(sorted(left))))
    ideologies = model["ideologies"]
    if not ideologies and len(model["no_ideology"]) < 15:
        problems.append(message(language, "quality.no_ideology"))
    issues = {a["issue"].casefold() for a in model["attitudes"]}
    for item in ideologies:
        evidence = [e for e in item["evidence"] if e in positions]
        name = item["name"]
        if not_ideology.search(name):
            problems.append(message(language, "quality.not_ideology", item=name))
        if item["strength"] == "central":
            spread = {int(positions[e] * 3) for e in evidence}
            if len(evidence) < 4 or len(spread) < 2:
                problems.append(message(language, "quality.not_central", item=name))
        if not item["group"] or not issues & {a.casefold() for a in item["attitudes"]}:
            problems.append(message(language, "quality.no_group", item=name))
        if len(item.get("rival") or "") < 15:
            problems.append(message(language, "quality.ideology_rival", item=name))
    if len(ideologies) > 1 and not model["configuration"]:
        problems.append(message(language, "quality.no_configuration"))
    unknown = sorted({e for e in evidence_of(model) if e not in positions})
    if unknown:
        problems.append(message(language, "quality.unknown_ids", ids=", ".join(unknown[:15])))
    return problems


def evidence_of(value: object) -> list[str]:
    """Every proposition identifier used as evidence inside a nested result."""
    if isinstance(value, Mapping):
        evidence = value.get("evidence")  # a text when it is the source of a fact
        own = [e for e in evidence if isinstance(e, str)] if isinstance(evidence, list) else []
        return own + [e for v in value.values() if isinstance(v, (Mapping, list)) for e in evidence_of(v)]
    if isinstance(value, list):
        return [e for item in value for e in evidence_of(item)]
    return []
