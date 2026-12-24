"""Clinical statistics applied to texts: odds ratios, cut-offs and time to an event.

The unit is always the text. An outcome has to be judged independently of the features that
explain it, and a hazard only exists where there is an order: words read, days, turns.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from ..locales import LocalizedError
from . import stats
from .annotate import AnnotatedText
from .query import compile_query

_CAUSES = {"separates": "separation", "collinear": "collinear", "converge": "separation"}


def _problem(error: ValueError) -> str:
    return next((code for word, code in _CAUSES.items() if word in str(error)), "separation")


def _terms(model: Mapping[str, Any], ratio: str) -> list[dict[str, Any]]:
    return [{"term": t["term"], ratio: round(t[ratio], 3), "low": round(t["low"], 3), "high": round(t["high"], 3), "p": round(t["p"], 5)}
            for t in model["terms"] if t["term"] != "(intercept)"]


def two_by_two(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Outcome yes/no by feature yes/no: a, b with the feature; c, d without it."""
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 1_000_000_000 for v in (a, b, c, d)) or not a + b or not c + d:
        raise LocalizedError("outcomes.counts")
    ratio = stats.odds_ratio(a, b, c, d)
    chi: dict[str, Any] = stats.chi_square([[a, b], [c, d]]) if a + c and b + d else {"statistic": 0.0, "p": 1.0, "valid": False, "cramers_v": 0.0}
    with_feature, without = a / (a + b), c / (c + d)
    return {"table": [[a, b], [c, d]], **{k: round(v, 3) for k, v in ratio.items()}, "fisher_p": round(stats.fisher_exact(a, b, c, d), 5),
            "chi2": round(float(chi["statistic"]), 2), "p": round(float(chi["p"]), 5), "valid": chi["valid"],
            "rate_with": round(with_feature, 4), "rate_without": round(without, 4), "difference": round(with_feature - without, 4),
            "methods": ["odds_ratio", "chi2"]}


def cutoff(scores: Sequence[float], outcomes: Sequence[int]) -> dict[str, Any]:
    """How well a score tells two kinds of text apart and where to cut it."""
    if len(scores) != len(outcomes) or set(outcomes) != {0, 1}:
        raise LocalizedError("outcomes.both")
    curve: dict[str, Any] = stats.roc_curve(scores, outcomes)
    shown = [{k: None if v is None else round(v, 4) for k, v in point.items()} for point in curve["points"]]
    return {"auc": round(curve["auc"], 3), "low": round(curve["low"], 3), "high": round(curve["high"], 3), "points": shown,
            "best": {k: None if v is None else round(v, 3) for k, v in curve["best"].items()},
            "positives": curve["positives"], "negatives": curve["negatives"], "warnings": ["in_sample"], "methods": ["roc"]}


def cutoff_keeping(scores: Sequence[float], outcomes: Sequence[int], sensitivity: float, *, iterations: int = 1_000, seed: int = 20_08) -> dict[str, Any]:
    """The highest cut, in whole points, that still finds this share of the texts looked for.

    Chosen and judged on the same texts it looks better than it is. Both figures lose their optimism (Harrell et al.
    1996): in each resample the rule picks its own cut, which is judged there and in the original texts, and the mean
    of the differences is taken off.
    """
    if len(scores) != len(outcomes) or set(outcomes) != {0, 1}:
        raise LocalizedError("outcomes.both")
    cases = list(zip(scores, outcomes, strict=True))

    def pick(sample: Sequence[tuple[float, int]]) -> int:
        found = sorted((s for s, y in sample if y), reverse=True)
        return math.floor(found[math.ceil(sensitivity * len(found) - 1e-9) - 1])

    def judge(cut: int, sample: Sequence[tuple[float, int]]) -> tuple[float, float]:
        right = [[s >= cut for s, y in sample if y], [s < cut for s, y in sample if not y]]
        return sum(right[0]) / len(right[0]), sum(right[1]) / len(right[1])

    cut = pick(cases)
    seen = judge(cut, cases)
    rng = random.Random(seed)
    optimism = [0.0, 0.0]
    for _ in range(iterations):
        sample = rng.choices(cases, k=len(cases))
        while len({y for _, y in sample}) < 2:
            sample = rng.choices(cases, k=len(cases))
        other = pick(sample)
        for i, (inside, outside) in enumerate(zip(judge(other, sample), judge(other, cases), strict=True)):
            optimism[i] += (inside - outside) / iterations
    corrected = [round(min(1.0, max(0.0, value - extra)), 3) for value, extra in zip(seen, optimism, strict=True)]
    return {"cut": cut, "wanted": sensitivity, "sensitivity": round(seen[0], 3), "specificity": round(seen[1], 3),
            "corrected_sensitivity": corrected[0], "corrected_specificity": corrected[1],
            "positives": sum(outcomes), "negatives": len(outcomes) - sum(outcomes)}


def outcome_model(
    texts: Sequence[AnnotatedText], outcomes: Sequence[int], features: Mapping[str, str], minimum_words: int = 1,
) -> dict[str, Any]:
    """Which features go with an outcome judged beforehand, text by text (logistic regression).

    Texts under minimum_words are left out: a single case would move their rate too much.
    """
    if len(texts) != len(outcomes) or set(outcomes) != {0, 1}:
        raise LocalizedError("outcomes.both")
    if not 1 <= len(features) <= 8:
        raise LocalizedError("outcomes.features")
    short = [t.name for t in texts if len(t.words) < minimum_words]
    kept = [(t, y) for t, y in zip(texts, outcomes, strict=True) if len(t.words) >= minimum_words]
    texts, outcomes = [t for t, _ in kept], [y for _, y in kept]
    if set(outcomes) != {0, 1}:
        raise LocalizedError("outcomes.short", minimum=minimum_words)
    names = list(features)
    compiled = [compile_query(source) for source in features.values()]
    rates = [[1000 * sum(1 for _ in query.find(t.tokens, t.sentences, t.index)) / max(1, len(t.words)) for query in compiled] for t in texts]
    warnings: list[str] = []
    single = []
    for index, name in enumerate(names):
        column = [row[index] for row in rates]
        entry: dict[str, Any] = {"term": name, "query": features[name],
                                 "mean_with": round(_mean([v for v, y in zip(column, outcomes, strict=True) if y]), 2),
                                 "mean_without": round(_mean([v for v, y in zip(column, outcomes, strict=True) if not y]), 2),
                                 "auc": round(stats.roc_curve(column, outcomes)["auc"], 3)}  # type: ignore[call-overload]
        try:
            model = _logistic([[v] for v in column], outcomes, [name])
            entry |= {**_terms(model, "odds_ratio")[0], "corrected": model["corrected"]}
        except ValueError as error:
            entry["problem"] = _problem(error)
        single.append(entry)
    joint = None
    probabilities = None
    corrected = any(entry.get("corrected") for entry in single)
    if len(names) > 1:
        try:
            model = _logistic(rates, outcomes, names)
            joint = _terms(model, "odds_ratio")
            probabilities = [round(p, 4) for p in model["fitted"]]
            corrected = corrected or model["corrected"]
        except ValueError as error:
            warnings.append(_problem(error))
    for terms in (single, joint or []):
        tested = [t for t in terms if "p" in t]
        for term, p in zip(tested, stats.holm([t["p"] for t in tested]), strict=True):
            term["p_adjusted"] = round(p, 5)
    if corrected:
        warnings.append("corrected")
    if min(sum(outcomes), len(outcomes) - sum(outcomes)) / len(names) < 10:
        warnings.append("few_events")
    rows = [{"document": t.name, "revision_id": t.revision_id, "outcome": y, "rates": [round(v, 2) for v in row],
             **({"probability": probabilities[i]} if probabilities else {})}
            for i, (t, y, row) in enumerate(zip(texts, outcomes, rates, strict=True))]
    return {"n": len(texts), "events": sum(outcomes), "features": names, "single": single, "joint": joint, "rows": rows,
            "minimum_words": minimum_words, "short_texts": short, "warnings": warnings, "methods": ["odds_ratio", "roc"]}


def _logistic(predictors: Sequence[Sequence[float]], outcomes: Sequence[int], names: Sequence[str]) -> dict[str, Any]:
    """The plain model or, when a feature separates the outcomes and leaves it without a solution, the corrected one."""
    try:
        return stats.logistic_regression(predictors, outcomes, names) | {"corrected": False}
    except ValueError:
        return stats.logistic_regression(predictors, outcomes, names, firth=True) | {"corrected": True}


def survival(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> dict[str, Any]:
    """Kaplan-Meier per group, log-rank and hazard ratio against the first group."""
    if not times or not len(times) == len(events) == len(groups) or min(times) < 0 or not set(events) <= {0, 1}:
        raise LocalizedError("outcomes.length")
    curves = []
    for name, (t, e) in _samples(times, events, groups).items():
        curve: dict[str, Any] = stats.kaplan_meier(t, e)
        curves.append({"group": name, "n": curve["n"], "events": curve["events"], "censored": curve["censored"], "median": curve["median"],
                       "last": max(t), "censored_at": sorted(v for v, happened in zip(t, e, strict=True) if not happened),
                       "steps": _rounded(curve["steps"])})
    rates = _rates(times, events, groups)
    return {"groups": curves, **rates, "methods": ["kaplan_meier", *rates["methods"]]}


def _samples(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> dict[str, tuple[list[float], list[int]]]:
    return {name: ([v for v, g in zip(times, groups, strict=True) if g == name], [v for v, g in zip(events, groups, strict=True) if g == name])
            for name in dict.fromkeys(groups)}


def _rounded(steps: Sequence[Mapping[str, float]]) -> list[dict[str, float]]:
    return [{k: round(v, 4) for k, v in step.items()} for step in steps]


def _rates(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> dict[str, Any]:
    """How fast the event comes among the units still running: log-rank and hazard ratio against the first group."""
    samples = _samples(times, events, groups)
    names = list(samples)
    warnings: list[str] = [] if sum(events) else ["no_event"]
    result: dict[str, Any] = {"log_rank": None, "hazard": None, "warnings": warnings, "methods": []}
    if len(names) > 1 and min(len(t) for t, _ in samples.values()) < 5:
        warnings.append("small_group")
    if len(names) == 2 and sum(events):
        test = stats.log_rank(list(samples.values()))
        result["log_rank"] = {"statistic": round(test["statistic"], 3), "p": round(test["p"], 5)}
        result["methods"].append("log_rank")
    if len(names) > 1 and sum(events):
        try:
            model = stats.cox_regression(times, events, [[float(g == name) for name in names[1:]] for g in groups], names[1:])
            result["hazard"] = {"reference": names[0], "terms": _terms(model, "hazard_ratio")}
            result["methods"].append("hazard_ratio")
        except ValueError as error:
            warnings.append(_problem(error))
    return result


def first_occurrence(groups: Mapping[str, Sequence[AnnotatedText]], query: str, axis: str = "words") -> dict[str, Any]:
    """Share of all the texts where something has already appeared, by words read or by position in the text.

    A finished text without it never has it, so it stays in the count to the end.
    """
    if axis not in {"words", "position"}:
        raise LocalizedError("outcomes.axis")
    compiled = compile_query(query)
    rows = []
    for name, texts in groups.items():
        for text in texts:
            hit = next(iter(compiled.find(text.tokens, text.sentences, text.index)), None)
            size = len(text.words)
            before = size if hit is None else sum(1 for token in text.tokens[: hit[0]] if token.is_word)
            rows.append({"document": text.name, "revision_id": text.revision_id, "group": name, "event": int(hit is not None),
                         "words": before, "position": round(100 * before / max(1, size), 1), "length": size,
                         "location": text.location(text.tokens[hit[0]].start) if hit is not None else ""})
    if not rows:
        raise LocalizedError("lab.no_texts")
    times, events, names = [r[axis] for r in rows], [r["event"] for r in rows], [r["group"] for r in rows]
    curves = []
    for name, (t, e) in _samples(times, events, names).items():
        curve: dict[str, Any] = stats.cumulative_incidence(t, e)
        curves.append({"group": name, "n": curve["n"], "events": curve["events"], "never": curve["n"] - curve["events"],
                       "share": round(curve["events"] / curve["n"], 4), "half": curve["half"],
                       "last": 100 if axis == "position" else max(r["length"] for r in rows if r["group"] == name),
                       "ended_at": sorted(v for v, happened in zip(t, e, strict=True) if not happened), "steps": _rounded(curve["steps"])})
    rates = _rates(times, events, names)
    if max(r["length"] for r in rows) > 3 * max(1, min(r["length"] for r in rows)):
        rates["warnings"].append("lengths_differ")
    return {"groups": curves, **rates, "methods": ["incidence", *rates["methods"]], "rows": rows, "query": query, "axis": axis}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
