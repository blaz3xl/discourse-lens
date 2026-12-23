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


def outcome_model(texts: Sequence[AnnotatedText], outcomes: Sequence[int], features: Mapping[str, str]) -> dict[str, Any]:
    """Which features go with an outcome judged beforehand, text by text (logistic regression)."""
    if len(texts) != len(outcomes) or set(outcomes) != {0, 1}:
        raise LocalizedError("outcomes.both")
    if not 1 <= len(features) <= 8:
        raise LocalizedError("outcomes.features")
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
            entry |= _terms(stats.logistic_regression([[v] for v in column], outcomes, [name]), "odds_ratio")[0]
        except ValueError as error:
            entry["problem"] = _problem(error)
        single.append(entry)
    joint = None
    probabilities = None
    if len(names) > 1:
        try:
            model: dict[str, Any] = stats.logistic_regression(rates, outcomes, names)
            joint = _terms(model, "odds_ratio")
            probabilities = [round(p, 4) for p in model["fitted"]]
        except ValueError as error:
            warnings.append(_problem(error))
    if min(sum(outcomes), len(outcomes) - sum(outcomes)) / len(names) < 10:
        warnings.append("few_events")
    rows = [{"document": t.name, "revision_id": t.revision_id, "outcome": y, "rates": [round(v, 2) for v in row],
             **({"probability": probabilities[i]} if probabilities else {})}
            for i, (t, y, row) in enumerate(zip(texts, outcomes, rates, strict=True))]
    return {"n": len(texts), "events": sum(outcomes), "features": names, "single": single, "joint": joint, "rows": rows,
            "warnings": warnings, "methods": ["odds_ratio", "roc"]}


def survival(times: Sequence[float], events: Sequence[int], groups: Sequence[str]) -> dict[str, Any]:
    """Kaplan-Meier per group, log-rank and hazard ratio against the first group."""
    if not times or not len(times) == len(events) == len(groups) or min(times) < 0 or not set(events) <= {0, 1}:
        raise LocalizedError("outcomes.length")
    names = list(dict.fromkeys(groups))
    warnings: list[str] = [] if sum(events) else ["no_event"]
    curves, samples = [], []
    for name in names:
        t = [v for v, g in zip(times, groups, strict=True) if g == name]
        e = [v for v, g in zip(events, groups, strict=True) if g == name]
        samples.append((t, e))
        curve: dict[str, Any] = stats.kaplan_meier(t, e)
        curves.append({"group": name, "n": curve["n"], "events": curve["events"], "censored": curve["censored"], "median": curve["median"],
                       "last": max(t), "censored_at": sorted(v for v, happened in zip(t, e, strict=True) if not happened),
                       "steps": [{k: round(v, 4) for k, v in step.items()} for step in curve["steps"]]})
    result: dict[str, Any] = {"groups": curves, "log_rank": None, "hazard": None, "warnings": warnings, "methods": ["kaplan_meier"]}
    if len(names) > 1 and min(len(t) for t, _ in samples) < 5:
        warnings.append("small_group")
    if len(names) == 2 and sum(events):
        test = stats.log_rank(samples)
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


def first_occurrence(groups: Mapping[str, Sequence[AnnotatedText]], query: str) -> dict[str, Any]:
    """Words read until something first appears; texts where it never does are censored at their end."""
    compiled = compile_query(query)
    rows = []
    for name, texts in groups.items():
        for text in texts:
            before = 0
            hit = next(iter(compiled.find(text.tokens, text.sentences, text.index)), None)
            if hit is not None:
                before = sum(1 for token in text.tokens[: hit[0]] if token.is_word)
            rows.append({"document": text.name, "revision_id": text.revision_id, "group": name, "event": int(hit is not None),
                         "time": before if hit is not None else len(text.words),
                         "location": text.location(text.tokens[hit[0]].start) if hit is not None else ""})
    if not rows:
        raise LocalizedError("lab.no_texts")
    result = survival([r["time"] for r in rows], [r["event"] for r in rows], [r["group"] for r in rows])
    sizes = [len(t.words) for texts in groups.values() for t in texts]
    if max(sizes) > 3 * max(1, min(sizes)):
        result["warnings"].append("lengths_differ")
    return result | {"rows": rows, "query": query}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
