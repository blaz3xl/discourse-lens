"""Tables computed from the coded propositions and from the parser. No model writes a number."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from ..errors import DocumentError
from ..linguistics import corpus_lab, stats
from ..linguistics.annotate import AnnotatedText
from ..linguistics.grammar import actor_roles, grammar_profile
from ..linguistics.query import is_query
from ..locales import labels, text
from .schema import ACTS, CATEGORIES, SQUARE, VOICES

# Voices that count as the position of the text itself.
OWN_VOICES = {"author", "endorsed"}


def consolidate(actors: Mapping[str, Any] | None) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Maps from the names used while coding to actor labels, sides and issue labels."""
    label: dict[str, str] = {}
    side: dict[str, str] = {}
    issue: dict[str, str] = {}
    for group in (actors or {}).get("actors", ()):
        for name in [group["label"], *group["members"]]:
            label[name.casefold()] = group["label"]
        side[group["label"]] = group["side"]
    for group in (actors or {}).get("issues", ()):
        for name in [group["label"], *group["members"]]:
            issue[name.casefold()] = group["label"]
    return label, side, issue


def proposition_tables(propositions: Sequence[Mapping[str, Any]], consolidation: Mapping[str, Any] | None) -> dict[str, Any]:
    label_of, side_of, issue_of = consolidate(consolidation)
    own = [p for p in propositions if p["voice"] in OWN_VOICES]
    actors: dict[str, dict[str, Any]] = {}
    categories: dict[str, Counter[str]] = {c: Counter() for c in CATEGORIES if c != "none"}
    device_side: dict[str, Counter[str]] = defaultdict(Counter)
    device_ids: dict[str, list[str]] = defaultdict(list)
    issues: dict[str, dict[str, Any]] = {}
    us_values: list[int] = []
    them_values: list[int] = []
    contradictions: list[str] = []
    for p in own:
        sides = set()
        judged: list[tuple[str, int]] = []
        for actor in p["actors"]:
            name = label_of.get(str(actor["name"]).casefold(), str(actor["name"]))
            side = side_of[name] if name in side_of else actor["side"]
            sides.add(side)
            judged.append((side, actor["evaluation"]))
            row = actors.setdefault(name, {"actor": name, "side": side, "propositions": 0, "values": [], "roles": Counter(), "ids": []})
            row["propositions"] += 1
            row["values"].append(actor["evaluation"])
            row["roles"][actor["role"]] += 1
            row["ids"].append(p["id"])
            if side == "us":
                us_values.append(actor["evaluation"])
            elif side == "them":
                them_values.append(actor["evaluation"])
        if not p["review"] and not _fits(p["square"], judged):
            contradictions.append(p["id"])
        if p["category"] in categories:
            for side in sides or {"unclear"}:
                categories[p["category"]][side] += 1
        for device in p["devices"]:
            device_ids[device["code"]].append(p["id"])
            for side in sides & {"us", "them"}:
                device_side[device["code"]][side] += 1
        if p["issue"]:
            name = issue_of.get(str(p["issue"]).casefold(), str(p["issue"]))
            row = issues.setdefault(name, {"issue": name, "propositions": 0, "stances": [], "ids": []})
            row["propositions"] += 1
            row["ids"].append(p["id"])
            if p["stance"] and p["stance"] not in row["stances"]:
                row["stances"].append(p["stance"])
    actor_rows = []
    for row in actors.values():
        values = row.pop("values")
        actor_rows.append(row | {
            "mean": round(sum(values) / len(values), 2), "positive": sum(v > 0 for v in values),
            "negative": sum(v < 0 for v in values), "neutral": values.count(0), "roles": dict(row["roles"].most_common()),
        })
    actor_rows.sort(key=lambda r: -r["propositions"])
    top = [d for d, _ in Counter({k: sum(v.values()) for k, v in device_side.items()}).most_common(12) if sum(device_side[d].values()) >= 5]
    contrast = None
    if len(top) >= 2:
        result: dict[str, Any] = stats.chi_square([[device_side[d]["us"], device_side[d]["them"]] for d in top])
        contrast = {"devices": top, "table": [[device_side[d]["us"], device_side[d]["them"]] for d in top],
                    "residuals": [[round(v, 2) for v in r] for r in result["residuals"]] if result["residuals"] else [],
                    "chi2": round(float(result["statistic"]), 2), "df": result["df"], "p": round(float(result["p"]), 4),
                    "cramers_v": round(float(result["cramers_v"]), 2), "valid": result["valid"]}
    polarization = None
    if us_values and them_values:
        polarization = {"us": round(sum(us_values) / len(us_values), 2), "them": round(sum(them_values) / len(them_values), 2),
                        "gap": round(sum(us_values) / len(us_values) - sum(them_values) / len(them_values), 2),
                        "n_us": len(us_values), "n_them": len(them_values)}
    return {
        "propositions": len(propositions), "own_voice": len(own),
        "voices": _counts(propositions, "voice", VOICES), "acts": _counts(own, "act", ACTS),
        "square": _counts(own, "square", SQUARE), "categories": {c: dict(v) for c, v in categories.items()},
        "actors": actor_rows, "issues": sorted(issues.values(), key=lambda r: -r["propositions"]),
        "devices": [{"device": d, "count": len(ids), "ids": ids} for d, ids in sorted(device_ids.items(), key=lambda x: -len(x[1]))],
        "device_contrast": contrast, "polarization": polarization,
        "topoi": [{"topos": t, "count": n} for t, n in Counter(p["topos"]["name"] for p in own if p.get("topos")).most_common()],
        "implicit": dict(Counter(i["kind"] for p in own for i in p["implicit"])), "contradictions": contradictions,
    }


def _fits(move: str, judged: Sequence[tuple[str, int]]) -> bool:
    """Whether an actor of that side is judged that way. A softened move leaves no judgement to see: the actor is enough."""
    if move == "none":
        return True
    side, tone, *softened = move.split("_")
    return any(who == side and (softened or (value > 0 if tone == "good" else value < 0)) for who, value in judged)


def _counts(rows: Sequence[Mapping[str, Any]], field: str, codes: Sequence[str]) -> dict[str, int]:
    counter = Counter(row[field] for row in rows)
    return {code: counter[code] for code in codes if counter[code]}


def language_tables(
    texts: Sequence[AnnotatedText], consolidation: Mapping[str, Any] | None, reference: Sequence[AnnotatedText] = (),
) -> dict[str, Any]:
    """What the parser and the frequency lists say, independently of the coding."""
    queries: dict[str, list[str]] = {}
    for group in (consolidation or {}).get("actors", ()):
        valid = [query for query in group["queries"] if is_query(query)]
        if valid:
            queries[group["label"]] = valid
    parsed = all(text.parsed for text in texts)
    keyness: dict[str, Any] | None = None
    with suppress(DocumentError):  # no frequency list for this language
        keyness = corpus_lab.keyness(texts, reference or None, minimum=3, limit=40)
    return {
        "describe": corpus_lab.describe(texts), "grammar": grammar_profile(texts) if parsed else None,
        "actor_roles": actor_roles(texts, queries) if parsed and queries else [], "keyness": keyness,
        "queries": queries,
    }


# --------------------------------------------------------------------------- #
# Plain-text rendering for the synthesis stages
# --------------------------------------------------------------------------- #


def tables_text(tables: Mapping[str, Any], language: Mapping[str, Any], locale: str) -> str:
    def say(key: str, **values: object) -> str:
        return text(locale, f"tables.{key}", **values)

    def inline(counts: Mapping[str, int], group: str) -> str:
        names = labels(locale, group)
        return "; ".join(f"{names.get(code, code)} {n}" for code, n in counts.items()) or say("none")

    sides, roles, devices = labels(locale, "sides"), labels(locale, "roles"), labels(locale, "devices")
    lines = [say("propositions", n=tables["propositions"], own=tables["own_voice"]),
             say("voices", items=inline(tables["voices"], "voices")), say("acts", items=inline(tables["acts"], "acts")),
             say("square", items=inline(tables["square"], "square"))]
    if tables["polarization"]:
        lines.append(say("polarization", **tables["polarization"]))
    lines += ["", say("actors")]
    for r in tables["actors"][:25]:
        lines.append(say("actor", actor=r["actor"], side=sides[r["side"]], n=r["propositions"], mean=r["mean"], positive=r["positive"],
                         negative=r["negative"], roles=", ".join(f"{roles[k]} {v}" for k, v in r["roles"].items())))
    if language.get("actor_roles"):
        lines += ["", say("actor_grammar")]
        for r in language["actor_roles"][:20]:
            lines.append(say("actor_grammar_row", actor=r["actor"], mentions=r["mentions"], active=r["active"], affected=r["affected"],
                             verbs=", ".join(f"{v} {n}" for v, n in r["verbs"][:6]) or "—",
                             modifiers=", ".join(f"{v} {n}" for v, n in r["modifiers"][:5]) or "—"))
    lines += ["", say("schema", items="; ".join(
        f"{c}: " + ", ".join(f"{sides[s]} {n}" for s, n in v.items()) for c, v in tables["categories"].items() if v)), "", say("issues")]
    lines += [f"- {r['issue']} ({r['propositions']}): " + " / ".join(r["stances"][:4]) for r in tables["issues"][:22]]
    lines += ["", say("devices", items="; ".join(f"{devices[r['device']]} {r['count']}" for r in tables["devices"][:20]))]
    if tables["device_contrast"]:
        c = tables["device_contrast"]
        lines.append(say("device_contrast", items="; ".join(
            f"{devices[d]} {a}/{b}" for d, (a, b) in zip(c["devices"], c["table"], strict=True))))
    if tables["topoi"]:
        lines.append(say("topoi", items=inline({r["topos"]: r["count"] for r in tables["topoi"]}, "topoi")))
    grammar = language.get("grammar")
    if grammar:
        lines += ["", say("grammar", words=grammar["words"], sentences=grammar["sentences"], clauses=grammar["clauses"], negated=grammar["negated_clauses"]),
                  say("voice", items=inline(grammar["voice"], "voice")),
                  say("person", items=", ".join(f"{k} {v}" for k, v in grammar["person"].items()))]
        for layer in ("agency", "modality", "presupposition", "intensification", "evidentiality", "mitigation"):
            if grammar["layers"].get(layer):
                lines.append(f"{labels(locale, 'layers')[layer]}: {inline(grammar['layers'][layer], 'marks')}")
    keyness = language.get("keyness")
    if keyness and keyness["rows"]:
        lines += ["", say("keyness_general" if keyness["mode"] == "general" else "keyness_reference", items=", ".join(
            f"{r['item']} ({r['f']}; {r['log_ratio']})" for r in keyness["rows"][:30]))]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Consistency between two independent codings
# --------------------------------------------------------------------------- #


def coding_consistency(pairs: Sequence[tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]]) -> dict[str, Any] | None:
    """Compare two codings of the same segments. Consistency of the method, not validity."""
    matched: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    first_total = second_total = 0
    for first, second in pairs:
        first_total += len(first)
        second_total += len(second)
        free = list(second)
        for a in first:
            best = max(free, key=lambda b: _overlap(a, b), default=None)
            if best is not None and _overlap(a, best) >= 0.25:
                matched.append((a, best))
                free.remove(best)
    if not first_total or not second_total:
        return None
    result: dict[str, Any] = {
        "segments": len(pairs), "first": first_total, "second": second_total, "matched": len(matched),
        "detection": round(2 * len(matched) / (first_total + second_total), 3), "categories": [],
    }
    # Earlier versions kept only four codes of the second coding.
    whole = [(a, b) for a, b in matched if "devices" in b]
    people = [({x["name"].casefold(): x for x in a["actors"]}, {y["name"].casefold(): y for y in b["actors"]}) for a, b in whole]
    named = [(a[name], b[name]) for a, b in people for name in a.keys() & b.keys()]
    rows = [*(_decisions(field, [(a[field], b[field]) for a, b in matched]) for field in ("voice", "act", "category", "square")),
            _decisions("topos", [((a["topos"] or {}).get("name"), (b["topos"] or {}).get("name")) for a, b in whole]),
            _shared("actors", [(list(a), list(b)) for a, b in people]),
            *(_decisions(field, [(x[field], y[field]) for x, y in named]) for field in ("side", "evaluation")),
            _shared("devices", [([d["code"] for d in a["devices"]], [d["code"] for d in b["devices"]]) for a, b in whole]),
            _shared("implicit", [([i["trigger"].casefold() or i["kind"] for i in a["implicit"]], [i["trigger"].casefold() or i["kind"] for i in b["implicit"]]) for a, b in whole])]
    result["categories"] = [row for row in rows if row["n"] >= 5]
    return result


def _decisions(field: str, units: Sequence[tuple[Any, Any]]) -> dict[str, Any]:
    """One code for each case: how often both codings chose the same."""
    if not units:
        return {"field": field, "n": 0}
    left, right = zip(*((str(a), str(b)) for a, b in units), strict=True)
    scale = field == "evaluation"  # from −2 to 2: a near miss counts less, and AC1 has no order
    alpha = stats.krippendorff_alpha(units, "ordinal") if scale else stats.krippendorff_alpha(list(zip(left, right, strict=True)))
    return {"field": field, "n": len(units), "percent": round(stats.percent_agreement(left, right), 3), "alpha": _maybe(alpha),
            "ac1": None if scale else _maybe(stats.gwet_ac1(left, right))}


def _shared(field: str, units: Sequence[tuple[Sequence[str], Sequence[str]]]) -> dict[str, Any]:
    """Several codes for each case: of all that either coding pointed out, the share that both did."""
    common = total = 0
    for first, second in units:
        free = list(second)
        for x in first:
            # The words that trigger a meaning may be quoted at different lengths.
            same = next((y for y in free if x == y or (field == "implicit" and (x in y or y in x))), None)
            if same is not None:
                free.remove(same)
                common += 1
        total += len(first) + len(free)
    return {"field": field, "n": total, "percent": round(common / total, 3) if total else 0.0, "alpha": None, "ac1": None, "shared": True}


def _maybe(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def _overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    shared = min(a["end"], b["end"]) - max(a["start"], b["start"])
    return shared / min(a["end"] - a["start"], b["end"] - b["start"]) if shared > 0 else 0.0
