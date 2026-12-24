"""Assemble a finished study into one document and render it as Markdown, HTML, DOCX or PDF."""

from __future__ import annotations

import io
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from ..locales import catalog, labels, text
from .engine import SECTIONS, StudyEngine
from .quality import CITATION, citations

FORMATS = {
    "md": "text/markdown; charset=utf-8", "html": "text/html; charset=utf-8", "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass(frozen=True)
class Block:
    kind: str  # heading, paragraph, bullet, table, evidence, verbatim
    text: str = ""
    level: int = 2
    rows: Sequence[Sequence[str]] = field(default_factory=tuple)
    anchor: str = ""


@dataclass(frozen=True)
class Report:
    title: str
    language: str
    blocks: list[Block]
    places: dict[str, str]  # proposition id -> page or paragraph


def _prose(source: str, level: int) -> Iterable[Block]:
    """The small part of Markdown that an essay needs: headings, lists and paragraphs."""
    paragraph: list[str] = []
    for line in [*source.splitlines(), ""]:
        stripped = line.strip()
        heading = re.match(r"#{1,6}\s+(.+)", stripped)
        bullet = re.match(r"[-*•]\s+(.+)", stripped)
        if not stripped or heading or bullet:
            if paragraph:
                yield Block("paragraph", " ".join(paragraph))
                paragraph = []
            if heading:
                yield Block("heading", heading[1].strip("* "), level)
            elif bullet:
                yield Block("bullet", bullet[1])
        else:
            paragraph.append(stripped)


def build(engine: StudyEngine, study_id: str) -> Report:
    study = engine.study(study_id)
    config = study["config"]
    language = config["language"]

    def say(key: str, **values: object) -> str:
        return text(language, f"report.{key}", **values)

    every = engine.propositions(study_id, rejected=True)
    propositions = {p["id"]: p for p in every}
    kept = [p for p in every if p["review"] != "rejected"]
    tables = engine.tables(study_id)
    coding = tables["coding"]
    findings, ideology = engine.stage(study_id, "findings"), engine.stage(study_id, "ideology")
    challenge = engine.stage(study_id, "challenge")
    sides, roles, devices = labels(language, "sides"), labels(language, "roles"), labels(language, "devices")
    names = [engine.document_name(rid) for rid in study["revision_ids"]]
    blocks: list[Block] = [Block("paragraph", f"**{say('texts')}:** {'; '.join(names[:12])}{'…' if len(names) > 12 else ''}")]
    if config.get("question"):
        blocks.append(Block("paragraph", f"**{say('question')}:** {config['question']}"))
    if findings:
        blocks += [Block("heading", say("summary")), Block("paragraph", findings["macroproposition"])]
    context = engine.stage(study_id, "context")
    if context and "power" in context:
        blocks += _power(context, language, say)

    for key, *_ in SECTIONS:
        if section := engine.stage(study_id, f"essay:{key}"):
            blocks += [Block("heading", text(language, f"cda.section.{key}")), *_prose(section["text"], 3)]
            if answers := section.get("manipulation"):
                blocks.append(Block("paragraph", _joined(f"**{say('manipulation')}:** {answers['speaker']}", *(answers[k] for k in ("recipients", "interests", "event", "defence")))
                                    + _refs(answers["evidence"])))

    approved = engine.approved(study_id) if challenge else None
    if approved and (explained := [i for i in approved if i["kind"] == "finding"]):
        blocks += [Block("heading", say("findings")), Block("paragraph", say("findings_help"))]
        for finding in explained:
            blocks += _finding(finding, language, say)
    if ideology:
        blocks += _ideology(ideology, approved, language, say)

    hypothesis = engine.stage(study_id, "hypothesis")
    if hypothesis:
        blocks += [Block("heading", say("hypothesis")), Block("paragraph", f"*{config['hypothesis']}*"),
                   Block("paragraph", f"**{labels(language, 'hypothesis')[hypothesis['verdict']].capitalize()}.**{_refs(hypothesis['evidence'][:6])}"),
                   *_prose(hypothesis["text"], 3)]

    if context:
        blocks += [Block("heading", say("context")), Block("paragraph", say("context_help")),
                   Block("table", rows=[[say("field"), say("content"), say("basis")], *_context(context, language)])]
    if findings and (findings.get("derivation") or findings.get("positions")):
        rules, parts = labels(language, "rules"), labels(language, "parts")
        blocks += [Block("heading", say("order")),
                   *(Block("bullet", f"**{parts[x['part']].capitalize()}**: {x['content']}{_refs(x['evidence'])}") for x in findings["positions"]),
                   *(Block("bullet", f"**{rules[x['rule']].capitalize()}**: {x['result']}{_refs(x['evidence'])}") for x in findings["derivation"])]

    blocks += [Block("heading", say("data")), Block("paragraph", say("data_intro"))]
    if coding["actors"]:
        blocks += [Block("heading", say("actors"), 3), Block("table", rows=[
            [say("actor"), say("side"), say("n"), say("mean"), say("polarity"), say("roles")],
            *([r["actor"], sides[r["side"]], str(r["propositions"]), _number(r["mean"], language), f"{r['positive']} / {r['negative']}",
               ", ".join(f"{roles[k]} {v}" for k, v in list(r["roles"].items())[:3])] for r in coding["actors"][:15])])]
    grammar = tables["language"]["actor_roles"]
    if grammar:
        blocks += [Block("heading", say("grammar"), 3), Block("table", rows=[
            [say("actor"), say("mentions"), say("active"), say("affected"), say("verbs")],
            *([r["actor"], str(r["mentions"]), str(r["active"]), str(r["affected"]), ", ".join(v for v, _ in r["verbs"][:6])]
              for r in grammar[:15])])]
    if coding["devices"]:
        blocks += [Block("heading", say("devices"), 3), Block("table", rows=[
            [say("device"), say("n"), say("examples")],
            *([devices[r["device"]], str(r["count"]), _refs(r["ids"][:3]).strip()] for r in coding["devices"][:14])])]
    keyness = tables["language"]["keyness"]
    if keyness and keyness["rows"]:
        blocks += [Block("heading", say("keywords"), 3), Block("table", rows=[
            [say("word"), say("frequency"), say("log_ratio")],
            *([r["item"], str(r["f"]), _number(r["log_ratio"], language)] for r in keyness["rows"][:20])])]

    blocks += [Block("heading", say("method")), Block("paragraph", say("framework"))]
    segments = engine.segments(study_id)
    read = sum(s["status"] == "done" for s in segments)
    total = config.get("segments_total") or len(segments)
    blocks.append(Block("paragraph", say("coverage", read=read, total=total, percent=round(100 * read / total) if total else 0, n=len(kept))))
    if unread := [s for s in segments if s["status"] == "failed"]:
        why = labels(language, "failure")
        blocks += [Block("paragraph", say("unread")), *(Block("bullet", _joined(
            f"**{engine.document_name(s['revision_id'])}, {engine.location(s)}**: {why[s.get('failure', {}).get('reason', 'unknown')]}", s.get("failure", {}).get("detail", ""))) for s in unread)]
    modified = {name: followed for name, followed in (engine.stage(study_id, "instructions") or {}).items() if any(followed)}
    titles = {name: engine.instruction(name, language)[0] + (f" ({say('partly')})" if None in followed else "") for name, followed in modified.items()}
    blocks += [Block("heading", say("who"), 3), *(Block("paragraph", p) for p in [
        *readers(engine, study_id, language), say("program"), *([say("hidden_source")] if config.get("hide_source") else ()), *_reviews(every, say),
        say("instructions", items=", ".join(titles.values())) if modified else say("instructions_own")])]
    if checks := list(_checks(engine, study_id, language, say)):
        blocks += [Block("heading", say("checks"), 3), *checks]
    if config.get("sources"):
        blocks.append(Block("heading", say("sources")))
        blocks += [Block("bullet", f"{s.get('title', '')}. {s.get('url', '')} ({s.get('retrieved', '')})") for s in config["sources"]]

    cited = dict.fromkeys(pid for b in blocks for pid in citations(" ".join([b.text, *(c for row in b.rows for c in row)])))
    used = [propositions[pid] for pid in cited if pid in propositions]
    if used:
        blocks.append(Block("heading", say("evidence")))
        several = len(names) > 1
        for p in sorted(used, key=lambda p: (p["segment"], p["start"])):
            place = f"{p['document']}, {p['location']}" if several else p["location"]
            blocks.append(Block("evidence", f"{say('quoted', quote=p['quote'])} ({place}). {p['proposition']}", anchor=p["id"]))
    if modified:
        blocks.append(Block("heading", say("annex")))
        for name, followed in modified.items():
            blocks += [Block("heading", titles[name], 3), *(Block("verbatim", body) for body in followed if body)]
    return Report(study["title"], language, blocks, {p["id"]: p["location"] for p in every})


def readers(engine: StudyEngine, study_id: str, language: str) -> list[str]:
    """Which model or assistant read the text, as a publication has to declare it: one paragraph for each."""
    def say(key: str, **values: object) -> str:
        return text(language, f"report.{key}", **values)

    paragraphs = []
    known: list[dict[str, Any]] = engine.stage(study_id, "readers") or ([{"who": {}}] if engine.stage(study_id, "context") else [])
    for r in known:
        who = r["who"]
        if not who:
            paragraphs.append(say("reader_unknown"))
        elif r["accepted"] or r["returned"]:
            first, last = r["first"][:10], r["last"][:10]
            dates = say("on", first=first) if first == last else say("between", first=first, last=last)
            identity = "undeclared" if not who.get("model") else "declared" if who["mode"] == "host" else "identity"
            settings = ", ".join(f"{k} {v}" for k, v in who.get("settings", {}).items()) or say("no_settings")
            paragraphs.append(" ".join([
                say(f"reader_{who['mode']}", dates=dates, n=r["accepted"] + r["returned"] + r["failed"], returned=r["returned"], failed=r["failed"]),
                say(identity, model=who.get("model"), provider=who.get("provider"), settings=settings), say("version", version=who["version"])]))
    return paragraphs


def _reviews(propositions: Sequence[Mapping[str, Any]], say: Callable[..., str]) -> Iterable[str]:
    """Decisions taken by a person on the page, apart from those that an assistant recorded."""
    for origin, key in (("page", "reviewed"), ("assistant", "reviewed_assistant"), (None, "reviewed_unknown")):
        if decisions := [p["review"] for p in propositions if p["review"] and p.get("review_by") == origin]:
            yield say(key, n=len(decisions), total=len(propositions), **{k: decisions.count(k) for k in ("accepted", "edited", "rejected")})
    if changed := Counter(k for p in propositions for k, value in p.get("original", {}).items() if p[k] != value):
        yield say("corrected", items="; ".join(f"{say(f'field.{k}')}, {n}" for k, n in changed.most_common()))
    if all(not p["review"] or p.get("review_by") == "assistant" for p in propositions):
        yield say("unreviewed")


def _checks(engine: StudyEngine, study_id: str, language: str, say: Callable[..., str]) -> Iterable[Block]:
    """What the program checked, what the two codings share, and what was discarded or stayed wrong."""
    if unverified := sum(s.get("unverified", 0) for s in engine.segments(study_id)):
        yield Block("paragraph", say("unverified", n=unverified))
    if replaced := Counter(k for p in engine.propositions(study_id, rejected=True) for k in p.get("replaced", ())):
        yield Block("paragraph", say("replaced", items="; ".join(f"{say(f'field.{k}')}, {n}" for k, n in replaced.most_common())))
    if contradictions := engine.tables(study_id)["coding"]["contradictions"]:
        yield Block("paragraph", say("contradictions", n=len(contradictions)) + _refs(contradictions[:12]))
    if engine.stage(study_id, "hypothesis"):
        yield Block("paragraph", say("hypothesis_blind"))
    if consistency := engine.consistency(study_id):
        yield Block("paragraph", say("consistency", segments=consistency["segments"], detection=round(100 * consistency["detection"])))
        if consistency["categories"]:
            yield Block("table", rows=[
                [say("field"), say("cases"), say("agreement"), "α", "AC1"],
                *([say(f"field.{c['field']}"), str(c["n"]), f"{round(100 * c['percent'])} %", _number(c["alpha"], language), _number(c["ac1"], language)]
                  for c in consistency["categories"])])
        if any(c.get("shared") for c in consistency["categories"]):
            yield Block("paragraph", say("consistency_shared"))
        yield Block("paragraph", say("consistency_note"))
    if challenge := engine.stage(study_id, "challenge"):
        statements = {item["id"]: item["statement"] for item in engine.items(study_id)}
        if dropped := [v for v in challenge["verdicts"] if v["verdict"] == "drop"]:
            yield Block("paragraph", say("discarded"))
            for v in dropped:
                yield Block("bullet", f"{statements[v['id']]} — {v['objection']}")
    stages = {name: text(language, f"cda.stage.{name}") for name in ("context", "findings", "ideology")} | {f"essay:{k}": text(language, f"cda.section.{k}") for k, *_ in SECTIONS}
    if problems := [f"**{title}**: {problem}" for name, title in stages.items() for problem in (engine.stage(study_id, name) or {}).get("problems", ())]:
        yield Block("paragraph", say("pending"))
        for problem in problems:
            yield Block("bullet", problem)


def _power(context: Mapping[str, Any], language: str, say: Callable[..., str]) -> list[Block]:
    """Who has power over whom, what is at stake and where the text stands: without it nothing else can be judged."""
    names = catalog(language, "studio")["context"]
    power, own = context["power"], context["power"]["speaker"]["value"]
    paragraphs = [
        _joined(f"**{context['speaker']['who']}:** {own}" if own and context["speaker"]["who"] else own, *_relations(power, language)),
        _joined(*(f"**{names[k]}:** {power[k]['value']}" for k in ("stake", "norm") if power[k]["value"])),
        _joined(f"**{names['orientation']}:** {labels(language, 'orientations')[power['orientation']]}", power["why"], names["provisional"] if power["provisional"] else "")]
    return [Block("heading", say("power")), *(Block("paragraph", p) for p in paragraphs if p)]


def _relations(power: Mapping[str, Any], language: str) -> list[str]:
    more, answers = labels(language, "power"), labels(language, "answers")
    return [f"{g['who']}: {more[g['power']]}, {answers[g['answers']]}" for g in power["groups"]]


def _context(context: Mapping[str, Any], language: str) -> Iterable[list[str]]:
    """Every fact the analysis took as given, and where it comes from."""
    names = catalog(language, "studio")["context"]
    facts = [("speaker", context["speaker"]), *(("recipient", r) for r in context["recipients"]),
             *((k, context[k]) for k in ("genre", "date", "place", "occasion", "action")),
             *((k, x) for k, field in (("goal", "goals"), ("shared", "shared_knowledge"), ("political", "sociopolitical")) for x in context[field])]
    if power := context.get("power"):
        facts += [("power", power["speaker"]), *(("relation", g | {"value": said}) for g, said in zip(power["groups"], _relations(power, language), strict=True)),
                  ("stake", power["stake"]), ("norm", power["norm"])]
    facts += [("trajectory", context["trajectory"] or {}), *(("intertext", x) for x in context["intertexts"])]
    for key, x in facts:
        if value := x.get("value") or ". ".join(filter(None, (x.get(k) for k in ("who", "roles", "relation")))):
            yield [names[key], value, _basis(x, language)]
    if context["unknown"]:
        yield [names["unknown"], _joined(*context["unknown"]), ""]


def _basis(fact: Mapping[str, Any], language: str) -> str:
    return labels(language, "basis")[fact["basis"]] + (f": {fact['evidence']}" if fact.get("evidence") else "")


def _finding(f: Mapping[str, Any], language: str, say: Callable[..., str]) -> list[Block]:
    """The thesis, how the form works, what it does to readers and in society, and what speaks against it."""
    known = labels(language, "knowledge")
    assumed = [_joined(f"**{say('assumed')}:** {k['content']}", known[k["status"]] + (f" ({k['who']})" if k["who"] else ""), _basis(k, language)) for k in f.get("knowledge", ())]
    against = [f"**{say(key)}:** {value}" for key, value in (
        ("rival", f["rival"]), ("objection", f["objection"]), ("counter", _refs(f["counterevidence"]).strip())) if value]
    paragraphs = [f"{f['statement']}{_refs(f['evidence'])}", _joined(f["form"], f.get("relation", ""), f["alternative"], f["comparison"]),
                  _joined(f.get("model", ""), f.get("society", ""), f.get("function", "")), _joined(*assumed), _joined(*against)]
    return [Block("heading", f["title"], 3), *(Block("paragraph", p) for p in paragraphs if p)]


def _ideology(model: Mapping[str, Any], approved: Sequence[Mapping[str, Any]] | None, language: str, say: Callable[..., str]) -> Iterable[Block]:
    """From the attitudes to the ideologies, and what the text does with each side: only what survived the examination."""
    def kept(kind: str, key: str) -> Sequence[Mapping[str, Any]]:
        return model[key] if approved is None else [i for i in approved if i["kind"] == kind]

    def said(item: Mapping[str, Any], otherwise: str) -> str:
        return item.get("revised") or otherwise

    strengths, relations, categories, moves = (labels(language, group) for group in ("strengths", "relations", "categories", "square"))
    yield Block("heading", say("configuration"))
    if attitudes := kept("attitude", "attitudes"):
        yield Block("heading", say("attitudes"), 3)
        for a in attitudes:
            yield Block("bullet", f"**{_capital(a['issue'])}**: {said(a, a['content'])}" + _refs(a["evidence"][:4]) + _stand(a, language))
    ideologies = kept("ideology", "ideologies")
    for i in ideologies:
        yield Block("heading", f"{_capital(i['name'])} ({strengths[i['strength']]})", 3)
        yield Block("paragraph", f"{_joined(i['definition'])} **{say('beliefs')}:** {said(i, '; '.join(i['beliefs']))}{_refs(i['evidence'][:6])}".strip())
        if i.get("group"):
            outside = i["outside"]
            yield Block("paragraph", _joined(f"**{say('group')}:** {i['group']}", f"**{say('from_attitudes')}:** {', '.join(i['attitudes'])}" if i["attitudes"] else "",
                                             f"**{say('outside')}:** {outside['value']} ({_basis(outside, language)})" if outside else say("only_text")))
        yield Block("paragraph", _joined(f"**{say('rival')}:** {i['rival']}", *([f"**{say('objection')}:** {i['objection']}"] if i.get("objection") else [])))
    if not ideologies:
        yield Block("paragraph", _joined(say("no_ideology"), model.get("no_ideology", "")))
    if links := kept("link", "configuration"):
        yield Block("heading", say("relations"), 3)
        for x in links:
            yield Block("bullet", f"**{x['source']}** {relations[x['relation']]} **{x['target']}**: {said(x, x['how'])}" + _refs(x["evidence"][:3]))
    if arguments := kept("argument", "arguments"):
        yield Block("heading", say("arguments"), 3)
        yield Block("table", rows=[[say("claim"), say("warrant"), say("weak")],
                                   *([said(a, a["claim"]) + _refs(a["evidence"][:3]) + _stand(a, language), a["warrant"], a["weak_point"]] for a in arguments)])
    if model["schema"]:
        yield Block("heading", say("field.category"), 3)
        for x in model["schema"]:
            yield Block("bullet", f"**{_name(categories[x['category']])}**: {x['content']}{_refs(x['evidence'][:4])}")
    if square := kept("move", "square"):
        yield Block("heading", say("field.square"), 3)
        for x in square:
            yield Block("bullet", f"**{_name(moves[x['cell']])}**: {_joined(said(x, x['content']), f"{say('means')}: {x['means']}" if x['means'] else '')}" + _refs(x["evidence"][:4]))
    if model["not_ideologies"]:
        yield Block("heading", say("not_ideology"), 3)
        for x in model["not_ideologies"]:
            yield Block("bullet", f"**{x['name']}**: {x['status']}{_refs(x['evidence'][:3])}")


def _stand(item: Mapping[str, Any], language: str) -> str:
    """Whether an attitude or an argument supports or resists domination, when that is known."""
    orientation = item.get("orientation", "unclear")
    return "" if orientation == "unclear" else f" *({labels(language, 'orientations')[orientation]})*"


def _capital(label: str) -> str:
    """With a capital at the start: the rest keeps its own, as Us and Them do."""
    return label[:1].upper() + label[1:]


def _name(code: str) -> str:
    """The name of a code without the explanation that follows it."""
    return _capital(code.partition(":")[0])


def _joined(*pieces: str) -> str:
    """Fields written apart, read as one paragraph: each begins with a capital and ends with a stop."""
    kept = [piece.strip() for piece in pieces if piece.strip()]
    return " ".join(piece[0].upper() + piece[1:] + ("" if piece[-1] in ".!?…" else ".") for piece in kept)


def _refs(identifiers: Sequence[str]) -> str:
    return f" [{', '.join(identifiers)}]" if identifiers else ""


def _number(value: float | None, language: str) -> str:
    if value is None:
        return "—"
    shown = f"{value:.2f}".replace("-", "−")
    return shown if language == "en" else shown.replace(".", ",")


# --------------------------------------------------------------------------- #
# Inline text: citations, bold and italics
# --------------------------------------------------------------------------- #

_INLINE = re.compile(rf"(?P<cite>\[{CITATION}(?:\s*[,;]\s*{CITATION})*\])|\*\*(?P<bold>.+?)\*\*|(?<!\w)\*(?P<italic>[^*\s][^*]*?)\*(?!\w)|(?<![\w.])(?P<bare>{CITATION})(?![\w]|\.\d)")


def _inline(source: str, plain: Callable[[str], str], cite: Callable[[list[str], bool], str], wrap: Callable[[str, str], str]) -> str:
    pieces, position = [], 0
    for match in _INLINE.finditer(source):
        pieces.append(plain(source[position : match.start()]))
        if match["cite"]:
            pieces.append(cite(re.findall(CITATION, match["cite"]), False))
        elif match["bare"]:
            pieces.append(cite([match["bare"]], True))
        else:
            style = "bold" if match["bold"] else "italic"
            pieces.append(wrap(style, _inline(match[style], plain, cite, wrap)))
        position = match.end()
    return "".join([*pieces, plain(source[position:])])


def html_inline(source: str, places: dict[str, str]) -> str:
    def cite(identifiers: list[str], bare: bool) -> str:
        links = "; ".join(f'<a class="cite" href="#{i}" data-id="{i}">{escape(places.get(i, i))}</a>' for i in identifiers)
        return links if bare else f'<span class="cites">({links})</span>'

    return _inline(source, lambda s: escape(s, quote=False), cite,
                   lambda style, body: f"<strong>{body}</strong>" if style == "bold" else f"<em>{body}</em>")


def html_blocks(report: Report) -> str:
    out: list[str] = []
    listing = False
    for block in report.blocks:
        if listing and block.kind != "bullet":
            out.append("</ul>")
            listing = False
        body = html_inline(block.text, report.places)
        if block.kind == "heading":
            out.append(f"<h{block.level}>{body}</h{block.level}>")
        elif block.kind == "bullet":
            if not listing:
                out.append("<ul>")
                listing = True
            out.append(f"<li>{body}</li>")
        elif block.kind == "table":
            head, *rows = block.rows
            out.append('<div class="table"><table><thead><tr>' + "".join(f"<th>{escape(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{html_inline(c, report.places)}</td>" for c in row) + "</tr>" for row in rows)
                       + "</tbody></table></div>")
        elif block.kind == "evidence":
            out.append(f'<p class="evidence" id="{block.anchor}">{body}</p>')
        elif block.kind == "verbatim":
            out.append(f"<pre>{escape(block.text)}</pre>")
        else:
            out.append(f"<p>{body}</p>")
    return "\n".join([*out, "</ul>"] if listing else out)


_STYLE = """body{font:17px/1.6 Georgia,serif;color:#1c2b23;max-width:46rem;margin:3rem auto;padding:0 1.25rem}
h1{font-size:2rem;line-height:1.2;margin:0 0 .25rem}h2{font-size:1.4rem;margin:2.5rem 0 .5rem}h3{font-size:1.1rem;margin:1.75rem 0 .5rem}
.kind{color:#55635a;margin:0 0 2rem}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.85rem;line-height:1.4}
th,td{text-align:left;vertical-align:top;padding:.4rem .6rem;border-bottom:1px solid #dce3da}.cites{font-size:.85em}a{color:#176b4b}
.evidence{font-size:.9rem;margin:.6rem 0}pre{white-space:pre-wrap;font-family:inherit;font-size:.85rem}"""


def render_html(report: Report) -> bytes:
    title, kind = escape(report.title), escape(text(report.language, "report.kind"))
    return (f'<!doctype html><html lang="{report.language}"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{_STYLE}</style></head><body><h1>{title}</h1>'
            f'<p class="kind">{kind}</p>\n{html_blocks(report)}\n</body></html>').encode()


def render_markdown(report: Report) -> bytes:
    def inline(source: str) -> str:
        def cite(identifiers: list[str], bare: bool) -> str:
            shown = "; ".join(f"{report.places[i]}, {i}" if i in report.places else i for i in identifiers)
            return shown if bare else f"({shown})"

        return _inline(source, lambda s: s, cite,
                       lambda style, body: f"**{body}**" if style == "bold" else f"*{body}*")

    lines = [f"# {report.title}", "", text(report.language, "report.kind"), ""]
    for block in report.blocks:
        if block.kind == "heading":
            lines += ["", f"{'#' * block.level} {inline(block.text)}", ""]
        elif block.kind == "bullet":
            lines.append(f"- {inline(block.text)}")
        elif block.kind == "table":
            head, *rows = ([inline(c).replace("|", "\\|") for c in row] for row in block.rows)
            lines += ["", f"| {' | '.join(head)} |", "|" + " --- |" * len(head), *(f"| {' | '.join(r)} |" for r in rows), ""]
        elif block.kind == "evidence":
            lines += [f"- **{block.anchor}** {inline(block.text)}"]
        elif block.kind == "verbatim":
            lines += ["", "~~~", block.text, "~~~", ""]
        else:
            lines += ["", inline(block.text), ""]
    return (re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n").encode()


# --------------------------------------------------------------------------- #
# DOCX and PDF
# --------------------------------------------------------------------------- #

_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _docx_run(body: str, properties: str = "") -> str:
    clean = escape(_ILLEGAL.sub("", body), quote=False)
    return f'<w:r>{f"<w:rPr>{properties}</w:rPr>" if properties else ""}<w:t xml:space="preserve">{clean}</w:t></w:r>' if clean else ""


def _docx_inline(source: str, places: dict[str, str], properties: str = "") -> str:
    pieces, position = [], 0
    for match in _INLINE.finditer(source):
        pieces.append(_docx_run(source[position : match.start()], properties))
        if match["cite"] or match["bare"]:
            links = [f'<w:hyperlink w:anchor="{i.replace(".", "_")}">{_docx_run(str(places.get(i, i)), "<w:color w:val=\"176B4B\"/>")}</w:hyperlink>'
                     for i in re.findall(CITATION, match[0])]
            pieces.append(_docx_run("; ").join(links) if match["bare"] else _docx_run("(") + _docx_run("; ").join(links) + _docx_run(")"))
        else:
            style = "bold" if match["bold"] else "italic"
            pieces.append(_docx_inline(match[style], places, properties + ("<w:b/>" if style == "bold" else "<w:i/>")))
        position = match.end()
    return "".join([*pieces, _docx_run(source[position:], properties)])


def _docx_paragraph(content: str, style: str = "") -> str:
    return f'<w:p>{f"<w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>" if style else ""}{content}</w:p>'


def render_docx(report: Report) -> bytes:
    body = [_docx_paragraph(_docx_run(report.title), "Title"), _docx_paragraph(_docx_run(text(report.language, "report.kind")), "Subtitle")]
    for number, block in enumerate(report.blocks):
        content = _docx_inline(block.text, report.places)
        if block.kind == "heading":
            body.append(_docx_paragraph(content, f"Heading{block.level - 1}"))
        elif block.kind == "bullet":
            body.append(_docx_paragraph(_docx_run("•  ") + content, "ListParagraph"))
        elif block.kind == "table":
            width = 9000 // len(block.rows[0])
            rows = "".join("<w:tr>" + "".join(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>'
                + _docx_paragraph(_docx_inline(cell, report.places, "<w:b/>" if not index else ""), "TableText") + "</w:tc>" for cell in row)
                + "</w:tr>" for index, row in enumerate(block.rows))
            grid = f'<w:gridCol w:w="{width}"/>' * len(block.rows[0])
            body.append('<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="9000" w:type="dxa"/></w:tblPr>'
                        f"<w:tblGrid>{grid}</w:tblGrid>{rows}</w:tbl>{_docx_paragraph('')}")
        elif block.kind == "evidence":
            mark = f'<w:bookmarkStart w:id="{number}" w:name="{block.anchor.replace(".", "_")}"/><w:bookmarkEnd w:id="{number}"/>'
            body.append(_docx_paragraph(mark + content, "TableText"))
        elif block.kind == "verbatim":
            body += [_docx_paragraph(_docx_run(line), "TableText") for line in block.text.splitlines()]
        else:
            body.append(_docx_paragraph(content))

    def style(identifier: str, name: str, size: int, *, bold: bool = False, before: int = 0, after: int = 120, extra: str = "") -> str:
        return (f'<w:style w:type="paragraph" w:styleId="{identifier}"><w:name w:val="{name}"/><w:basedOn w:val="Normal"/>'
                f'<w:pPr><w:spacing w:before="{before}" w:after="{after}"/>{extra}</w:pPr><w:rPr>{"<w:b/>" if bold else ""}'
                f'<w:sz w:val="{size}"/></w:rPr></w:style>')

    borders = "".join(f'<w:{side} w:val="single" w:sz="4" w:color="C9D3C8"/>' for side in ("top", "bottom", "insideH"))
    locale = {"es": "es-ES", "en": "en-GB"}.get(report.language, report.language)
    styles = (
        f'<w:styles {_W}><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Georgia" w:hAnsi="Georgia" w:cs="Georgia"/>'
        f'<w:sz w:val="22"/><w:lang w:val="{locale}"/></w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr>'
        '<w:spacing w:after="160" w:line="300" w:lineRule="auto"/></w:pPr></w:style>'
        + style("Title", "Title", 44, bold=True, after=60) + style("Subtitle", "Subtitle", 22, after=360)
        + style("Heading1", "heading 1", 30, bold=True, before=420, extra='<w:keepNext/><w:outlineLvl w:val="0"/>')
        + style("Heading2", "heading 2", 25, bold=True, before=280, extra='<w:keepNext/><w:outlineLvl w:val="1"/>')
        + style("ListParagraph", "List Paragraph", 22, extra='<w:ind w:left="360" w:hanging="260"/>')
        + style("TableText", "Table Text", 18, after=60)
        + f'<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>{borders}</w:tblBorders>'
        "</w:tblPr></w:style></w:styles>"
    )
    document = (f'<w:document {_W}><w:body>{"".join(body)}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1418" w:right="1418" w:bottom="1418" w:left="1418" w:header="709" w:footer="709" w:gutter="0"/>'
                "</w:sectPr></w:body></w:document>")
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    relations = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    kind = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    files = {
        "[Content_Types].xml": f'<Types xmlns="{package}/content-types"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/word/document.xml" ContentType="{kind}.document.main+xml"/>'
        f'<Override PartName="/word/styles.xml" ContentType="{kind}.styles+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{package}/relationships"><Relationship Id="r1" Type="{relations}/officeDocument" '
        'Target="word/document.xml"/></Relationships>',
        "word/_rels/document.xml.rels": f'<Relationships xmlns="{package}/relationships"><Relationship Id="r1" Type="{relations}/styles" '
        'Target="styles.xml"/></Relationships>',
        "word/document.xml": document, "word/styles.xml": styles,
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, head + content)
    return buffer.getvalue()


_PDF_STYLE = """body{font-family:serif;font-size:10.5pt;line-height:1.45;color:#1c2b23}h1{font-size:20pt;margin-bottom:2pt}
h2{font-size:14pt;margin-top:16pt}h3{font-size:11.5pt;margin-top:10pt}td,th{font-size:8pt;padding:3pt;text-align:left}
.kind{color:#55635a}.evidence{font-size:9pt}pre{white-space:pre-wrap;font-family:serif;font-size:9pt}a{color:#176b4b;text-decoration:none}"""


def render_pdf(report: Report) -> bytes:
    import pymupdf

    story = pymupdf.Story(
        f"<h1>{escape(report.title)}</h1><p class='kind'>{escape(text(report.language, 'report.kind'))}</p>{html_blocks(report)}",
        user_css=_PDF_STYLE)
    page = pymupdf.paper_rect("a4")
    area = page + (62, 62, -62, -66)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = 1
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(device)
        writer.end_page()
    writer.close()
    with pymupdf.open("pdf", buffer.getvalue()) as document:
        for number in range(document.page_count):
            document[number].insert_text((page.width / 2 - 5, page.height - 34), str(number + 1), fontsize=8, color=(0.33, 0.39, 0.35))
        document.set_metadata({"title": report.title})
        return document.tobytes(garbage=3, deflate=True)


def render(engine: StudyEngine, study_id: str, fmt: str) -> bytes:
    report = build(engine, study_id)
    return {"md": render_markdown, "html": render_html, "docx": render_docx, "pdf": render_pdf}[fmt](report)
