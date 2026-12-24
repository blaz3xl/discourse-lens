"""Compact MCP tool set for linguists. One server object serves stdio and HTTP.

An assistant connected here does the reading itself: no model key is needed. Texts live in
locales/<language>/mcp.json. Results are plain text, cut into parts a client can hold.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..cda.engine import SECTIONS, StudyConfig
from ..cda.report import build, render_markdown
from ..cda.screening import VERSION
from ..errors import ProjectError
from ..linguistics.grammar import LAYERS
from ..locales import LocalizedError, catalog, labels, resolve
from ..locales import text as message
from .service import Workspace

# Around 12,000 tokens: below the limit of every client known to cut long results.
PART_CHARS = 40_000


def build_server(
    project_root: Callable[[], Path], *, read_only: Callable[[], bool] = lambda: False, only: Callable[[], Collection[str] | None] = lambda: None,
    language: str | None = None, **server_options: Any,
) -> MCPServer:
    """Create the server. ``project_root`` and ``only`` resolve the workspace of the current caller."""
    locale = resolve(language)
    texts = catalog(locale, "mcp")
    server = MCPServer("DiscourseLens", instructions=texts["instructions"], **server_options)

    def say(key: str, **values: object) -> str:
        return texts["out"][key].format(**values)

    @contextmanager
    def opened(*, write: bool = False) -> Iterator[Workspace]:
        from ..project import Project

        if write and read_only():
            raise LocalizedError("workspace.read_only")
        root = project_root()
        try:
            project = Project.open(root, read_only=read_only())
        except ProjectError:
            Project.open(root).close()  # a workspace from an earlier version is updated first
            project = Project.open(root, read_only=read_only())
        try:
            yield Workspace(project, only())
        finally:
            project.close()

    def tool(*, writes: bool = False, open_world: bool = False) -> Callable[[Callable[..., str]], Callable[..., str]]:
        def register(function: Callable[..., str]) -> Callable[..., str]:
            @functools.wraps(function)
            def guarded(*args: Any, **kwargs: Any) -> str:
                try:
                    return function(*args, **kwargs)
                except LocalizedError as error:
                    raise ToolError(error.localized(locale)) from None
                except ProjectError as error:
                    raise ToolError(str(error)) from None

            title, description = texts["tools"][function.__name__]
            server.add_tool(guarded, name=function.__name__, title=title, description=description, structured_output=False,
                            annotations=ToolAnnotations(title=title, read_only_hint=not writes, destructive_hint=False,
                                                        idempotent_hint=not writes, open_world_hint=open_world))
            return function

        return register

    def reading(methods: Sequence[str]) -> str:
        known = catalog(locale, "methods")
        return "\n".join([f"\n{say('method')}:", *(f"- {known[m]['name']}: {known[m]['reads']} {known[m]['caution']}" for m in methods if m in known)])

    def figures(found: dict[str, Any]) -> str:
        warnings = [labels(locale, "warnings")[code] for code in found.pop("warnings", ())]
        return "\n".join([json.dumps(found, ensure_ascii=False, indent=1)[:PART_CHARS], *(f"- {w}" for w in warnings), reading(found.get("methods", ()))])

    # Documents ----------------------------------------------------------- #

    @tool()
    def workspace() -> str:
        with opened() as w:
            documents, studies = w.documents(), w.studies()
            screens = {r["revision_id"]: r for r in reversed(w.screenings.all()) if r["status"] == "complete"}
        names = labels(locale, "languages")
        lines = [f"# {say('documents')}"]
        lines += [f"- {d['id']} · {d['name']} · {names.get(d['language'] or '', '') or say('unknown_words')}"
                  + "".join(f" · {k}: {v}" for k, v in d["details"].items() if k != "language")
                  + (f" · {say('screen' if s['version'] == VERSION else 'screen_earlier', score=s['score'], maximum=s['maximum'])}" if (s := screens.get(d["revision_id"])) else "")
                  for d in documents] or [say("no_documents")]
        lines += ["", f"# {say('studies')}"]
        lines += [f"- {s['id']} · {s['title']} · {say('progress', done=s['progress']['done'], total=s['progress']['total'])}" for s in studies] or [
            say("no_studies")]
        return "\n".join(lines)

    @tool()
    def read_document(document: str, part: int = 1) -> str:
        with opened() as w:
            annotated = w.texts([document])[0]
            pieces, page = [], None
            index = 0
            for _, end in annotated.paragraphs:
                first = index
                while index < len(annotated.tokens) and annotated.tokens[index].start < end:
                    index += 1
                if index > first:
                    place = annotated.location(annotated.tokens[first].start)
                    pieces.append(f"[{place}] {annotated.render(first, index)}" if place != page else annotated.render(first, index))
                    page = place
        return _part(f"# {annotated.name}\n\n" + "\n\n".join(pieces), part, say, "more_parts")

    @tool(writes=True, open_world=True)
    def add_document(name: str, text: str = "", url: str = "", author: str = "", date: str = "", genre: str = "", group: str = "") -> str:
        with opened(write=True) as w:
            if not name.strip():
                raise LocalizedError("workspace.name")
            if bool(text.strip()) == bool(url.strip()):
                raise LocalizedError("workspace.text_or_url")
            body = text
            if url.strip():
                from ..web_context import fetch_public_text

                body = fetch_public_text(w.project, url.strip())
            document_id, revision_id = w.project.import_text(name.strip()[:200], body)
            home = w.project.list_research_projects(message(locale, "workspace.first_project"))[0]["id"]
            w.project.add_document_to_research_project(str(home), document_id)
            details = {"author": author, "date": date, "genre": genre, "group": group, "source": url}
            for key, value in details.items():
                if value.strip():
                    w.project.set_document_metadata(document_id, key, value.strip()[:500])
            annotated = w.texts([revision_id])[0]
            return say("added", id=document_id[-6:], name=annotated.name, words=len(annotated.words),
                       language=labels(locale, "languages").get(annotated.language, annotated.language))

    # Laboratory ---------------------------------------------------------- #

    @tool()
    def search_text(query: str, documents: list[str] | None = None, limit: int = 40, offset: int = 0, context: int = 12, sample: int = 0) -> str:
        with opened() as w:
            found = w.lab("concordance", documents, query=query, limit=max(1, min(max(limit, sample), 150)), offset=max(0, offset), context=context, sample=sample)
        if not found["total"]:
            return say("no_results")
        head = [say("total", n=found["total"], texts=found["range"], all=found["texts"], pmw=found["pmw"]), say("shown", n=found["shown"])]
        if found["drawn"] < found["total"]:
            head.append(say("sampled"))
        several = found["texts"] > 1
        return "\n".join([" ".join(head), "", *(f"- {r['location']}{', ' + r['document'] if several else ''}: {r['left']} **{r['node']}** {r['right']}"
                                                for r in found["rows"])])

    @tool()
    def word_profile(word: str, documents: list[str] | None = None, window: int = 5, limit: int = 25) -> str:
        with opened() as w:
            query = word if any(c in word for c in "@[*|+ ") else f"@{word}"
            company = w.lab("collocations", documents, query=query, window=window, minimum=2, limit=max(1, min(limit, 80)))
            sketch = w.lab("sketch", documents, query=query, limit=12)
        if not company["node_frequency"]:
            return say("no_results")
        relations = [f"- {name}: " + ", ".join(f"{i['item']} {i['f']}" for i in items) for name, items in sketch["relations"].items() if items]
        return "\n".join([f"{query}: {company['node_frequency']}", "", f"## {say('relations')}", *(relations or [say("no_results")]), "",
                          f"## {say('collocates')}", _table(company["rows"], ["item", "f", "left", "right", "log_dice", "mi", "delta_p"]),
                          reading(company["methods"])])

    @tool()
    def frequencies(documents: list[str] | None = None, unit: Literal["lemma", "form", "lemma_pos"] = "lemma", ngram: int = 1,
                    pos: list[str] | None = None, content_only: bool = True, limit: int = 50) -> str:
        with opened() as w:
            count = max(1, min(limit, 300))
            if ngram > 1:
                found = w.lab("ngrams", documents, n=ngram, limit=count)
                return _table(found["rows"], ["rank", "item", "f", "pmw", "range"])
            found = w.lab("frequency", documents, attribute=unit, pos=pos, content_only=content_only, limit=count)
        return _table(found["rows"], ["rank", "item", "f", "pmw", "range", "dp"]) + "\n" + reading(["dp"])

    @tool()
    def keywords(documents: list[str], reference: list[str] | None = None, limit: int = 40, spread: bool = False) -> str:
        with opened() as w:
            found = w.lab("keyness", documents, reference=reference, limit=max(1, min(limit, 200)), spread=spread)
        if not found["rows"]:
            return say("no_results")
        columns = ["item", "f", "f_ref", "pmw", "pmw_ref", "log_ratio", "low", "high", "g2", "bic", "p_adjusted", "range", "range_ref"]
        return _table(found["rows"], [c for c in columns if c in found["rows"][0]]) + "\n" + reading(found.get("methods", ()))

    @tool()
    def grammar_profile(documents: list[str] | None = None, layer: str = "", limit: int = 60) -> str:
        with opened() as w:
            if layer in LAYERS:
                marks = labels(locale, "marks")
                found = w.lab("marks", documents, layer=layer, limit=max(1, min(limit, 200)))
                counts = ", ".join(f"{marks.get(k, k)} {n}" for k, n in found["counts"].items())
                return "\n".join([counts or say("no_results"), "", *(
                    f"- {r['location']} · {marks.get(r['type'], r['type'])}{' (' + say('candidate') + ')' if r['candidate'] else ''} · "
                    f"**{r['form']}** · {r['sentence']}" for r in found["rows"])])
            found = w.lab("grammar", documents)
        return json.dumps(found, ensure_ascii=False, indent=1)[:PART_CHARS]

    @tool()
    def social_actors(documents: list[str] | None = None, actors: dict[str, list[str]] | None = None, limit: int = 25) -> str:
        with opened() as w:
            rows = w.lab("actors", documents, actors=actors, limit=max(1, min(limit, 80)))["rows"]
        shown = [r | {"verbs": ", ".join(f"{v} {n}" for v, n in r["verbs"][:8]), "modifiers": ", ".join(f"{v} {n}" for v, n in r["modifiers"][:6])}
                 for r in rows]
        return _table(shown, ["actor", "mentions", "active", "affected", "activation", "verbs", "modifiers"]) if shown else say("no_results")

    @tool()
    def compare_groups(groups: dict[str, list[str]], query: str = "") -> str:
        with opened() as w:
            return figures(w.lab("compare", None, groups=groups, query=query) if query.strip() else w.lab("features", None, groups=groups))

    @tool()
    def describe_texts(documents: list[str] | None = None, features: bool = False, style: bool = False) -> str:
        with opened() as w:
            result = {"describe": w.lab("describe", documents)}
            if features:
                result["features"] = w.lab("features", documents)
            if style:
                result["style"] = w.lab("stylometry", documents)
        methods = [m for value in result.values() for m in value.get("methods", ())]
        return json.dumps(result, ensure_ascii=False, indent=1)[:PART_CHARS] + "\n" + reading(methods)

    @tool()
    def choose_texts(documents: list[str] | None = None, lot: int = 5, typical: int = 3, odd: int = 2, high: int = 0, low: int = 0,
                     by: Literal["", "year", "month", "source", "genre", "group"] = "", reference: list[str] | None = None, seed: int = 1) -> str:
        with opened() as w:
            found = w.lab("choose", documents, reference=reference, by=by, language=locale, lot=lot, typical=typical, odd=odd, high=high, low=low, seed=seed)
            ids = {d["revision_id"]: d["id"] for d in w.documents()}
        names = labels(locale, "draws")
        rows = [r | {"id": ids[r["revision_id"]], "reasons": ", ".join(names[reason] for reason in r["reasons"])} for r in found["rows"]]
        return "\n".join([_table(rows, ["id", "document", "reasons", "stratum", "typicality", "score"]), "", found["sentence"], reading(found["methods"])])

    @tool()
    def statistics(kind: Literal["two_by_two", "outcome", "cutoff", "first_occurrence", "survival", "agreement"], data: dict[str, Any],
                   documents: list[str] | None = None) -> str:
        with opened() as w:
            return figures(w.lab(kind, documents, **data))

    # Critical analysis --------------------------------------------------- #

    @tool(writes=True)
    def start_critical_analysis(documents: list[str], title: str = "", question: str = "", context_notes: str = "", hypothesis: str = "",
                                reference: list[str] | None = None, language: str = "") -> str:
        with opened(write=True) as w:
            revisions = w.resolve(documents)
            config = StudyConfig(language=resolve(language, locale), question=question, context_notes=context_notes, hypothesis=hypothesis,
                                 reference_ids=w.resolve(reference) if reference else [])
            study = w.engine.create(title or w.engine.document_name(revisions[0]), revisions, config, mode="host")
            progress = w.engine.progress(study)
            total = w.engine.study(study)["config"]["segments_total"]
        return say("study_created", id=study, segments=progress["segments"], coverage=round(100 * progress["segments"] / total), tasks=progress["total"])

    @tool(writes=True)
    def next_analysis_task(study: str, part: int = 1, instructions: bool = False) -> str:
        with opened(write=True) as w:
            study_id = w.study_id(study)
            tasks = w.engine.tasks(study_id)
            if not tasks:
                return say("finished")
            task = tasks[0]
            family = "coding" if task.kind == "segment" else task.kind
            given = w.engine.stage(study_id, "instructions-given") or []
            role = "" if given else w.engine.role(study_id) + "\n\n"
            shown = role + task.instructions if instructions or family not in given else say("same_instructions")
            progress = w.engine.progress(study_id)
            body = f"{shown}\n\n{task.material}\n\n{task.output}"
            if family not in given and part >= _parts(body):
                w.engine.save_stage(study_id, "instructions-given", [*given, family])
        head = say("task", task=task.id, title=task.title, done=progress["done"], total=progress["total"])
        answer = f"{head}\n\n{_part(body, part, say, 'read_all_parts')}"
        return f"{answer}\n\n{say('submit_hint', study=study_id, task=task.id)}" if part >= _parts(body) else answer

    @tool(writes=True)
    def submit_analysis_task(study: str, task: str, result: dict[str, Any], model: str = "") -> str:
        with opened(write=True) as w:
            study_id = w.study_id(study)
            outcome = w.engine.submit(study_id, task, result, reader={"mode": "host", "model": " ".join(model.split())[:120]})
            following = w.engine.tasks(study_id)
        problems = [f"- {p}" for p in outcome["problems"]]
        if not outcome["accepted"]:
            return "\n".join([say("returned"), *problems])
        progress = outcome["remaining"]
        lines = [say("accepted", done=progress["done"], total=progress["total"])]
        if problems:
            lines += [say("accepted_with"), *problems]
        lines.append(say("next", task=f"{following[0].id} · {following[0].title}") if following else say("finished"))
        return "\n".join(lines)

    @tool()
    def analysis_report(study: str, section: Literal["summary", "report", "tables", "propositions"] = "summary", part: int = 1, query: str = "") -> str:
        with opened() as w:
            engine, study_id = w.engine, w.study_id(study)
            progress = engine.progress(study_id)
            if section == "propositions":
                wanted = query.casefold()
                found = [p for p in engine.propositions(study_id) if not wanted or wanted in json.dumps(p | {"original": None}, ensure_ascii=False).casefold()]
                body = "\n".join(f"- {p['id']} ({p['location']}) «{p['quote']}» → {p['proposition']}" for p in found) or say("no_results")
            elif section == "tables":
                body = engine.tables_text(study_id)
            elif section == "report" and engine.stage(study_id, f"essay:{SECTIONS[-1][0]}"):
                body = render_markdown(build(engine, study_id)).decode()
            elif section == "report":
                body = say("not_ready", done=progress["done"], total=progress["total"])
            else:
                findings = engine.stage(study_id, "findings") or {"macroproposition": "", "findings": []}
                rows = [{"statement": f["claim"], **f} for f in findings["findings"]]
                ideologies: list[dict[str, Any]] = []
                if engine.stage(study_id, "challenge"):
                    # Once examined, only what survived is reported, in its corrected wording.
                    approved = engine.approved(study_id)
                    rows, ideologies = ([i for i in approved if i["kind"] == kind] for kind in ("finding", "ideology"))
                body = "\n".join([say("progress", done=progress["done"], total=progress["total"]), "", findings["macroproposition"], "",
                                  *(f"- {f['title']}: {f['statement']} [{', '.join(f['evidence'])}]" for f in rows), "",
                                  *(f"- {i['statement']} [{', '.join(i['evidence'])}]" for i in ideologies)]).strip()
        return _part(body, part, say, "more_parts")

    @tool(writes=True)
    def review_proposition(study: str, proposition: str, decision: Literal["accepted", "edited", "rejected"],
                           changes: dict[str, Any] | None = None, note: str = "") -> str:
        with opened(write=True) as w:
            w.engine.update_proposition(w.study_id(study), proposition, by="assistant", changes=changes if decision == "edited" else None, review=decision, note=note or None)
        return say("reviewed", id=proposition, decision=decision)

    # Screening ----------------------------------------------------------- #

    @tool(writes=True)
    def screen_text(document: str, answers: list[dict[str, Any]] | None = None, relations: list[dict[str, Any]] | None = None, part: int = 1,
                    rater: str = "", blind: bool = False) -> str:
        with opened(write=answers is not None) as w:
            revision = w.resolve([document])[0]
            if answers is None:
                form = w.screenings.task(revision, locale, blind=blind)
                shown = _part(form, part, say, "read_all_parts")
                # The hint of a screen without author and name must not name the text either.
                known = next(d["id"] for d in w.documents() if d["revision_id"] == revision) if blind else document
                hint = say("screening_hint", document=known, more=", blind=true" if blind else "")
                return f"{shown}\n\n{hint}" if part >= _parts(form) else shown
            name = rater.strip() or say("assistant")
            drafts = [r["id"] for r in w.screenings.all() if (r["revision_id"], r["rater"], r["mode"], r["status"], r["version"], r["blind"])
                      == (revision, name, "host", "draft", VERSION, blind)]
            screening = drafts[0] if drafts else w.screenings.create(revision, rater=name, mode="host", language=locale, blind=blind)
            result = w.screenings.save(screening, answers, relations or [])
            problems = w.screenings.problems_text(result["problems"], locale)
        if problems:
            return "\n".join([say("returned"), *(f"- {p}" for p in problems)])
        return _screened(result, say, catalog(locale, "screening"))

    @tool()
    def discourse_markers(documents: list[str], reference: list[str] | None = None, focus: list[str] | None = None) -> str:
        with opened() as w:
            found = w.lab("markers", documents, reference=reference, focus=focus)
        names, states = catalog(locale, "screening")["markers"], labels(locale, "marker_status")
        lines = []
        for text_ in found["documents"]:
            lines += [f"## {text_['document']} · {text_['words']}"]
            for row in text_["markers"]:
                value = "" if row["value"] is None else f" = {row['value']:.1%} ({row['low']:.1%}–{row['high']:.1%})"
                lines.append(f"- {names[row['marker']]['name']}: {row['cases']}/{row['base']}{value} · {states[row['status']]}")
                lines += [f"  - {e['location']} «{e['sentence'][:240]}»" for e in row["examples"][:2]]
        notes = [f"- {n['name']}: {n['reads']} {n['caution']} {n['evidence']}" for n in names.values()]
        warnings = [f"- {labels(locale, 'warnings')[code]}" for code in found["warnings"]]
        return "\n".join([*lines, "", f"{say('method')}:", *notes, *warnings, reading(found["methods"])])

    # Prompts ------------------------------------------------------------- #

    def prompt(name: str) -> None:
        title, description, body = texts["prompts"][name]

        def fill(document: str) -> str:
            return body.format(document=document)

        server.prompt(name=name, title=title, description=description)(fill)

    for name in texts["prompts"]:
        prompt(name)
    return server


def _screened(result: Mapping[str, Any], say: Callable[..., str], texts: Mapping[str, Any]) -> str:
    """The total with its margin, what the text denounces and the profile, each form with what to look at next."""
    found, (low, high) = result["profile"], result["margin"]
    lines = [say("screened", score=result["score"], maximum=result["maximum"], low=low, high=high, central=result["central"])]
    if result["denounces"]:
        lines.append(say("screened_denounces", n=result["denounces"]))
    forms = {name: rows for name, rows in found["directions"].items() if rows}
    lines.append(say("screened_profile" if forms else "screened_nothing"))
    lines += [f"- {texts['directions'][name]}: " + "; ".join(f"{texts['forms'][r['form']]['name']} ({texts['bands'][r['band']]})" for r in rows)
              for name, rows in forms.items()]
    if found["loose"]:
        lines.append(say("screened_loose", items=", ".join(texts["items"][item]["name"] for item in found["loose"])))
    look = [f"- {texts['forms'][form]['name']}: {' '.join(texts['look'][form])}" for form in found["forms"] if form in texts["look"]]
    return "\n".join([*lines, *([say("screened_look"), *look] if look else [])])


def _parts(body: str) -> int:
    return max(1, -(-len(body) // PART_CHARS))


def _part(body: str, part: int, say: Callable[..., str], hint: str) -> str:
    """One part of a long text, cut at line ends, with what to ask for next."""
    total = _parts(body)
    if total == 1:
        return body
    cuts = [0]
    for number in range(1, total):
        target = number * len(body) // total
        line = body.rfind("\n", cuts[-1] + 1, target)
        cuts.append(line if line > cuts[-1] else target)
    cuts.append(len(body))
    part = max(1, min(part, total))
    piece = body[cuts[part - 1] : cuts[part]].strip()
    if part < total:
        note = say(hint, part=part, total=total, next=part + 1)
        return f"{say('part', part=part, total=total) + ' ' if hint == 'more_parts' else ''}{note}\n\n{piece}\n\n{note}"
    return f"{say('part', part=part, total=total)}\n\n{piece}"


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    def cell(value: object) -> str:
        return "" if value is None else str(round(value, 3)) if isinstance(value, float) else str(value).replace("\t", " ")

    return "\n".join(["\t".join(columns), *("\t".join(cell(row.get(c)) for c in columns) for row in rows)])

