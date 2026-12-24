"""A short screen: a few questions that say which texts to read in depth first.

The total is a sum of distinct features, not a measure of one hidden trait. It is always shown with its error
(``error``), and it has no cut-off until researchers compare it with their own complete analyses (``calibration``).
Every point needs its evidence, a quotation that is literally in the text or a note where the evidence is an absence,
and says who is attacked, on what ground and in whose voice (``profile``). What is quoted to be rejected adds nothing.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from itertools import combinations
from statistics import median
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BeforeValidator, Field, ValidationError

from ..errors import DocumentError, ModelProviderError
from ..linguistics import corpus_lab, stats
from ..linguistics.annotate import AnnotatedText, annotate_revision
from ..linguistics.outcomes import cutoff, cutoff_keeping
from ..locales import LocalizedError, catalog, resolve, text
from .engine import StudyEngine, _now, _paragraphs, _split, locate
from .runner import Complete, parse_json
from .schema import Model, Text, _code

if TYPE_CHECKING:
    from ..project import Project

_FIRST = (
    "groups", "opposition", "negative_traits", "dehumanisation", "agency", "abstraction",
    "loaded", "voices", "blame", "threat", "taken_for_granted", "power",
)
CANDIDATES = ("denial", "praise")  # on trial: answered and shown, never added
# A screen keeps the questionnaire it was answered with, and totals of different ones are never compared.
# 1: the power of the speaker is a question of the total. 2: it is asked about each group attacked, outside the total.
QUESTIONS = {1: _FIRST, 2: (*(q for q in _FIRST if q != "power"), *CANDIDATES)}
VERSION = 2
ITEMS = QUESTIONS[VERSION]
CONTEXTUAL = {"voices", "power"}  # their evidence is an absence or lies outside the text
# The ground of an attack, never the group that receives it. Labels and limits: locales/<language>/screening.json.
FORMS = ("racism", "sexism", "class", "religion", "sexuality", "disability", "age", "nation", "political", "none")
VOICES = ("author", "accepted", "rejected")
RELATIONS = ("less", "equal", "more", "unknown")
BANDS = ("isolated", "repeated", "organises")
NOBODY = "nobody"  # the answer points at no group in particular
MIN_ANSWERED = 8  # with fewer applicable questions the totals are not comparable
MIN_JUDGED = 10  # texts of each kind needed to look for a cut-off
MIN_MEASURED = 30  # texts with two raters before their own error is used: with 30 it is known to about a quarter
SENSITIVITY = 0.9  # what a screen must not go below: it may read too much, not miss much
LONGER = 2  # a text twice as long has twice the chances to repeat something, and level 2 often asks for repetition
# Error of a total in points of the full questionnaire. Two language models, not people, screened 59 texts in English
# with version 1; for version 2 the same answers were added again without the question it no longer has. From ``high``
# points up the error is larger. The texts in Spanish gave less, but most of them were near zero, where it always is.
STUDY = {
    1: {"limits": [-4.5, 4.8], "sem": 1.68, "difference": 5, "high": 10, "sem_high": 2.27, "difference_high": 7, "texts": 59},
    2: {"limits": [-4.2, 4.9], "sem": 1.64, "difference": 5, "high": 10, "sem_high": 2.41, "difference_high": 7, "texts": 59},
}
MODES = ("person", "api", "host")
VERDICT = "cda_verdict"
_READ_CHARS = 60_000
_PASSAGE_CHARS = 5_000
_ATTEMPTS = 3


def _score(value: object) -> object:
    if value is None or (isinstance(value, str) and value.strip().casefold() in {"", "null", "na", "n/a"}):
        return None
    return int(value) if isinstance(value, str) and value.strip().isdigit() else value


class Answer(Model):
    item: str
    score: Annotated[int | None, BeforeValidator(_score)] = Field(ge=0, le=2)
    quote: Text = Field(default="", max_length=2_000)
    note: Text = Field(default="", max_length=2_000)
    target: Text = Field(default="", max_length=200)
    form: Annotated[str, _code(FORMS, "")] = ""
    crossing: Annotated[str, _code(FORMS, "")] = ""
    voice: Annotated[str, _code(VOICES, "")] = ""


class Relation(Model):
    """How much power a group has, on the ground on which it is attacked, in a place and at a date."""

    target: Text = Field(default="", max_length=200)
    relation: Annotated[str, _code(RELATIONS, "")] = ""
    reason: Text = Field(default="", max_length=1_000)
    place: Text = Field(default="", max_length=200)
    date: Text = Field(default="", max_length=100)


def material(annotated: AnnotatedText) -> tuple[str, float]:
    """The text to read and the share of it that is shown. Long texts give a regular sample of passages."""
    passages = _split(annotated, _PASSAGE_CHARS)
    if not passages:
        raise LocalizedError("cda.no_texts")
    wanted = _READ_CHARS // _PASSAGE_CHARS
    if len(passages) <= wanted:
        return _paragraphs(annotated, passages[0][0], passages[-1][1]), 1.0
    step = len(passages) / wanted
    chosen = [passages[int(i * step)] for i in range(wanted)]
    body = "\n\n".join(f"[{annotated.location(annotated.tokens[first].start)}]\n{_paragraphs(annotated, first, last)}" for first, last in chosen)
    return body, sum(last - first for first, last in chosen) / len(annotated.tokens)


def _read[M: Model](shape: type[M], raw: Mapping[str, Any], name: object) -> M:
    try:
        return shape.model_validate(raw)
    except ValidationError as error:
        detail = "; ".join(f"{name}.{'.'.join(map(str, e['loc']))}" for e in error.errors()[:4])
        raise LocalizedError("cda.shape", detail=detail) from None


def _key(target: str) -> str:
    """The same group, whatever the capitals."""
    return target.casefold()


def points(answer: Mapping[str, Any]) -> int | None:
    """What an answer adds to the total: something quoted to be rejected adds nothing, however strong it is."""
    return 0 if answer["score"] and answer.get("voice") == "rejected" else answer["score"]


def _ground(answer: Answer) -> tuple[dict[str, str], list[str]]:
    """Who is attacked, on what ground and in whose voice, and what is missing of it."""
    if not answer.score and answer.voice != "rejected":
        return {"target": "", "form": "", "crossing": "", "voice": ""}, []
    nobody = _key(answer.target) == NOBODY
    crossing = "" if nobody or answer.crossing == "none" else answer.crossing
    row = {"target": NOBODY if nobody else answer.target, "form": "none" if nobody else answer.form, "crossing": crossing, "voice": answer.voice}
    missing = [f"no_{name}" for name in ("target", "form", "voice") if not row[name]]
    if crossing and row["form"] in ("", "none", crossing):
        missing.append("crossing")
    return row, missing


def check(
    annotated: AnnotatedText, answers: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]] = (), version: int = VERSION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Answers in the order of the questionnaire, with located quotations, the power of each target, and what is still missing."""
    questions = QUESTIONS[version]
    given: dict[str, Answer] = {}
    for raw in answers:
        answer = _read(Answer, raw, raw.get("item", ""))
        if answer.item in questions:
            given[answer.item] = answer
    stored: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    for item in questions:
        found = given.get(item)
        if found is None:
            problems.append({"item": item, "problem": "missing"})
            continue
        row: dict[str, Any] = found.model_dump() | {"start": None, "end": None, "location": None}
        ground, missing = _ground(found) if version > 1 else ({}, [])
        row = row | ground if version > 1 else {k: v for k, v in row.items() if k not in ("target", "form", "crossing", "voice")}
        problems += [{"item": item, "problem": code} for code in missing]
        place = locate(annotated, 0, len(annotated.tokens), found.quote) if found.quote else None
        if place:
            first, last = place
            start = annotated.tokens[first].start
            row |= {"start": start, "end": annotated.tokens[last - 1].end, "location": annotated.location(start)}
        elif found.quote:
            problems.append({"item": item, "problem": "quote"})
        elif found.score and item not in CONTEXTUAL:
            problems.append({"item": item, "problem": "no_quote"})
        elif not found.note and (found.score is None or found.score):
            problems.append({"item": item, "problem": "no_note"})
        stored.append(row)
    attacked: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer in stored:
        if points(answer) and answer.get("target", NOBODY) not in ("", NOBODY):
            attacked[_key(answer["target"])].append(answer)
    known = {_key(r.target): r for r in (_read(Relation, raw, raw.get("target", "")) for raw in relations)}
    power = []
    for key, found_in in attacked.items():
        relation = known.get(key) or Relation()
        target = found_in[0]["target"]
        power.append(relation.model_dump() | {"target": target})
        # Between political sides equal is what is expected: only another answer has to be explained.
        expected = relation.relation == "equal" and all(a["form"] == "political" and not a["crossing"] for a in found_in)
        wanted = ("relation",) if not relation.relation else () if relation.relation == "unknown" or expected else ("reason", "place", "date")
        problems += [{"target": target, "problem": f"no_{name}"} for name in wanted if not getattr(relation, name)]
    return stored, power, problems


def total(answers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = [value for a in answers if a["item"] not in CANDIDATES and (value := points(a)) is not None]
    return {"score": sum(scores), "maximum": 2 * len(scores), "answered": len(answers), "applicable": len(scores),
            "central": sum(s == 2 for s in scores), "comparable": len(scores) >= MIN_ANSWERED,
            "denounces": sum(a.get("voice") == "rejected" for a in answers)}


def scale(version: int) -> int:
    """Points of a questionnaire when all its questions apply: the common measure of its totals."""
    return 2 * sum(q not in CANDIDATES for q in QUESTIONS[version])


def _on_scale(row: Mapping[str, Any]) -> float:
    return scale(row["version"]) * row["score"] / row["maximum"]


def _totals(names: Sequence[str], shared: Sequence[Mapping[str, Mapping[str, Any]]]) -> list[list[float | None]]:
    """The totals of every rater, by text, all on the scale of the questionnaire."""
    return [[_on_scale(raters[name]) if name in raters and raters[name]["maximum"] else None for name in names] for raters in shared]


def margin(row: Mapping[str, Any], error: Mapping[str, Any]) -> list[int]:
    """Where the total could be with the same questions (95%), in whole points of this screen."""
    if not row["maximum"]:
        return [0, 0]
    sem = error["sem_high"] if error["high"] is not None and _on_scale(row) >= error["high"] else error["sem"]
    half = 1.96 * sem * row["maximum"] / scale(row["version"])
    return [max(0, math.ceil(row["score"] - half - 0.5)), min(row["maximum"], math.floor(row["score"] + half + 0.5))]


def pair(first: Mapping[str, Any], second: Mapping[str, Any], error: Mapping[str, Any]) -> dict[str, Any]:
    """Whether two totals of the same questionnaire are further apart than their error. None: too few questions apply to say."""
    result: dict[str, Any] = {"first": first["id"], "second": second["id"], "differ": None, "gap": None, "needed": None}
    if first["comparable"] and second["comparable"]:
        low, high = sorted((_on_scale(first), _on_scale(second)))
        needed = error["difference_high"] if error["high"] is not None and low >= error["high"] else error["difference"]
        result |= {"differ": high - low >= needed, "gap": math.floor(high - low + 1e-9), "needed": needed}
    return result


def _band(scores: Sequence[int]) -> str:
    """One question at level 1 is isolated. Two at level 2, which is the level of what is repeated or central, organise the text."""
    return "organises" if scores.count(2) > 1 else "isolated" if list(scores) == [1] else "repeated"


def profile(answers: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The forms of domination behind the points, by the power of whoever is attacked.

    A crossing stands in both of its forms, so the profile does not add up to the total. The forms keep the order of
    the list, which ranks nothing, and no direction is taken away from another.
    """
    power = {_key(r["target"]): r["relation"] for r in relations}
    found: dict[str, dict[str, list[Mapping[str, Any]]]] = {name: defaultdict(list) for name in RELATIONS}
    loose, forms = [], set()
    for answer in answers:
        if not points(answer):
            continue
        grounds = [form for form in (answer["form"], answer["crossing"]) if form not in ("", "none")]
        forms.update(grounds)
        if answer["item"] in CANDIDATES:
            continue
        if not grounds:
            loose.append(answer["item"])
        for form in grounds:
            found[power.get(_key(answer["target"])) or "unknown"][form].append(answer)
    return {"directions": {name: [{"form": form, "band": _band([a["score"] for a in groups[form]]), "items": [a["item"] for a in groups[form]]}
                                  for form in FORMS if form in groups] for name, groups in found.items()},
            "forms": [form for form in FORMS if form in forms], "loose": loose}


class Screenings:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.db = project.db
        self.engine = StudyEngine(project)

    # Forms ---------------------------------------------------------------- #

    def create(self, revision_id: str, *, rater: str, mode: str, language: str, status: str = "draft", blind: bool = False) -> str:
        """``blind``: whoever answers does not see the author, the source or the name of the document."""
        if mode not in MODES:
            raise LocalizedError("screening.mode")
        name = " ".join(rater.split())[:80]
        if not name:
            raise LocalizedError("screening.rater")
        annotate_revision(self.project, revision_id)
        screening_id = uuid.uuid4().hex[:12]
        with self.db:
            self.db.execute("INSERT INTO cda_screenings(id,revision_id,rater,mode,language,status,answers_json,error,created_at,updated_at,version,blind) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (screening_id, revision_id, name, mode, resolve(language), status, "[]", None, _now(), _now(), VERSION, int(blind)))
        return screening_id

    def _rows(self, where: str = "", values: Sequence[object] = ()) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT s.*,d.display_name,m.value_json AS verdict FROM cda_screenings s JOIN document_revisions r ON r.id=s.revision_id "
            "JOIN documents d ON d.id=r.document_id LEFT JOIN document_metadata m ON m.document_id=d.id AND m.key=? "
            f"{where} ORDER BY s.created_at DESC,s.rowid DESC", (VERDICT, *values)).fetchall()
        result = []
        for row in rows:
            answers, relations = json.loads(row["answers_json"]), json.loads(row["relations_json"])
            result.append({
                "id": row["id"], "revision_id": row["revision_id"], "document": row["display_name"], "rater": row["rater"], "mode": row["mode"],
                "language": row["language"], "status": row["status"], "version": row["version"], "items": QUESTIONS[row["version"]], "blind": bool(row["blind"]), "answers": answers,
                "relations": relations, "error": row["error"], "created_at": row["created_at"], "updated_at": row["updated_at"],
                "verdict": json.loads(row["verdict"]) if row["verdict"] else None, **total(answers),
                "profile": profile(answers, relations) if row["version"] > 1 else None})
        return result

    def get(self, screening_id: str) -> dict[str, Any]:
        rows = self._rows("WHERE s.id=?", (screening_id,))
        if not rows:
            raise LocalizedError("screening.unknown")
        row, version = rows[0], rows[0]["version"]
        problems = check(annotate_revision(self.project, row["revision_id"]), row["answers"], row["relations"], version)[2]
        error = self.error(version)
        return row | {"problems": problems, "margin": margin(row, error), "error_band": error}

    def all(self) -> list[dict[str, Any]]:
        """Complete screens first, from the highest share of points to the lowest, and the present questionnaire before earlier ones."""
        errors = {version: self.error(version) for version in QUESTIONS}
        rows = [row | {"margin": margin(row, errors[row["version"]])} for row in self._rows()]
        return sorted(rows, key=lambda r: (r["status"] != "complete", -r["version"], -(r["score"] / r["maximum"] if r["maximum"] else 0)))

    def save(self, screening_id: str, answers: Sequence[Mapping[str, Any]], relations: Sequence[Mapping[str, Any]] = (), *, by_person: bool = False) -> dict[str, Any]:
        """Keep the answers. The screen is complete when every question carries its evidence and every target its relation of power.

        Answers of a model that a person has changed are neither one's nor the other's: they are marked as revised.
        """
        current = self.get(screening_id)
        stored, power, problems = check(annotate_revision(self.project, current["revision_id"]), answers, relations, current["version"])
        changed = (stored, power) != (current["answers"], current["relations"])
        mode = "revised" if by_person and current["mode"] != "person" and changed else current["mode"]
        with self.db:
            self.db.execute("UPDATE cda_screenings SET answers_json=?,relations_json=?,status=?,mode=?,error=NULL,updated_at=? WHERE id=?",
                            (json.dumps(stored, ensure_ascii=False), json.dumps(power, ensure_ascii=False), "draft" if problems else "complete", mode, _now(), screening_id))
        return self.get(screening_id)

    def set_status(self, screening_id: str, status: str, error: str | None = None) -> None:
        with self.db:
            self.db.execute("UPDATE cda_screenings SET status=?,error=?,updated_at=? WHERE id=?", (status, error, _now(), screening_id))

    def delete(self, screening_id: str) -> None:
        self.get(screening_id)
        with self.db:
            self.db.execute("DELETE FROM cda_screenings WHERE id=?", (screening_id,))

    # The questionnaire as a task for a model or an assistant --------------- #

    def task(self, revision_id: str, language: str, *, version: int = VERSION, blind: bool = False) -> str:
        language = resolve(language)
        annotated = annotate_revision(self.project, revision_id)
        body, shown = material(annotated)
        texts = catalog(language, "screening")

        def ask(keys: Sequence[str]) -> str:
            return "\n\n".join(f"### {key}: {q['name']}\n{q['question']}\n0: {texts['zero']}\n1: {q['one']}\n2: {q['two']}\n{q['caution']}"
                               for key, q in ((k, texts["items"][k]) for k in keys))

        def choose(group: str) -> str:
            return "\n".join(f"- {key}: {option['name']}. {option['line']}" for key, option in texts[group].items())

        details = self.db.execute(
            "SELECT m.key,m.value_json FROM document_metadata m JOIN document_revisions r ON r.document_id=m.document_id WHERE r.id=? "
            "AND m.key IN ('author','date','genre','source')", (revision_id,)).fetchall()
        known = "\n".join(f"- {r['key']}: {json.loads(r['value_json'])}" for r in details
                          if json.loads(r["value_json"]) and not (blind and r["key"] in ("author", "source")))
        answer: dict[str, Any] = {"item": "groups", "score": 1, "quote": "…", "note": ""}
        shape: dict[str, Any] = {"answers": [answer, "…"]}
        parts = [self.engine.instruction("screening", language)[1], f"## {text(language, 'screening.h.questions')}\n\n{ask([q for q in QUESTIONS[version] if q not in CANDIDATES])}"]
        if version > 1:
            answer |= {"target": "…", "form": "|".join(FORMS), "crossing": "", "voice": "|".join(VOICES)}
            shape["relations"] = [{"target": "…", "relation": "|".join(RELATIONS), "reason": "…", "place": "…", "date": "…"}, "…"]
            parts += [f"## {text(language, 'screening.h.trial')}\n\n{text(language, 'screening.trial')}\n\n{ask(CANDIDATES)}",
                      (f"## {text(language, 'screening.h.ground')}\n\n{text(language, 'screening.ground', nobody=NOBODY)}\n\n"
                       f"form:\n{choose('forms')}\n\nvoice:\n{choose('speakers')}"),
                      f"## {text(language, 'screening.h.power')}\n\n{text(language, 'screening.power')}\n\nrelation:\n{choose('relations')}"]
        if shown < 1:
            parts.append(text(language, "screening.sampled", share=round(100 * shown)))
        parts.append(f"## {text(language, 'cda.h.document')}" + ("" if blind else f": {annotated.name}") + (f"\n\n{known}" if known else ""))
        parts.append(body)
        parts.append(f"{text(language, 'cda.output', language=catalog(language, 'codes')['languages'][language])}\n{json.dumps(shape, ensure_ascii=False)}")
        return "\n\n".join(parts)

    def problems_text(self, problems: Sequence[Mapping[str, Any]], language: str) -> list[str]:
        names = catalog(language, "screening")["items"]
        codes = {"forms": ", ".join(FORMS), "voices": ", ".join(VOICES), "relations": ", ".join(RELATIONS), "nobody": NOBODY}
        return [text(language, f"screening.{p['problem']}", **codes,
                     **({"target": p["target"]} if "target" in p else {"item": f"{names[p['item']]['name']} ({p['item']})"})) for p in problems]

    def run(self, screening_id: str, complete: Complete, stop: threading.Event | None = None) -> None:
        """Ask a model and return its answers to it while some evidence is missing."""
        info = self.get(screening_id)
        language = info["language"]
        prompt = task = self.task(info["revision_id"], language, version=info["version"], blind=info["blind"])
        role = self.engine.instruction("role", language)[1]
        with self.db:
            self.db.execute("UPDATE cda_screenings SET mode='api' WHERE id=?", (screening_id,))
        self.set_status(screening_id, "running")
        detail = ""
        for _ in range(_ATTEMPTS):
            if stop is not None and stop.is_set():
                self.set_status(screening_id, "draft")
                return
            answer = ""
            try:
                answer = complete(role, prompt)
                parsed = parse_json(answer)
                given = {key: parsed.get(key) or [] for key in ("answers", "relations")}
                for key, rows in given.items():
                    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                        raise LocalizedError("cda.shape", detail=key)
                result = self.save(screening_id, given["answers"], given["relations"])
                if result["status"] == "complete":
                    return
                notes = self.problems_text(result["problems"], language)
                detail = ""
            except (ModelProviderError, DocumentError) as error:
                detail = error.localized(language) if isinstance(error, LocalizedError) else str(error)
                notes = [detail]
            if answer:
                prompt = (f"{task}\n\n## {text(language, 'run.previous')}\n\n{answer[:40_000]}\n\n{text(language, 'run.retry')}\n"
                          + "\n".join(f"- {n}" for n in notes))
        # What could not be proved stays open for a person to finish.
        self.set_status(screening_id, "error" if detail else "draft", detail[:600] or None)

    # Does it work? --------------------------------------------------------- #

    def set_verdict(self, revision_id: str, worth: bool | None) -> None:
        """What the researcher concluded after the full analysis: was it worth it?"""
        row = self.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (revision_id,)).fetchone()
        if row is None:
            raise LocalizedError("workspace.unknown_document", name=revision_id[:20])
        self.project.set_document_metadata(row["document_id"], VERDICT, worth)
        self.db.commit()

    def _latest(self, version: int) -> dict[str, dict[str, dict[str, Any]]]:
        """The last complete screen of every rater with one questionnaire, by text."""
        by_text: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in self._rows("WHERE s.version=?", (version,)):
            if row["status"] == "complete":
                by_text[row["revision_id"]].setdefault(row["rater"], row)
        return by_text

    def shares(self, revisions: Collection[str]) -> dict[str, float]:
        """Mean share of the points of each text, to put these texts in order.

        It counts the last screen of every rater, and only one questionnaire: the newest that any of these texts has answered.
        """
        for version in sorted(QUESTIONS, reverse=True):
            found = {revision: [row["score"] / row["maximum"] for row in raters.values() if row["comparable"]]
                     for revision, raters in self._latest(version).items() if revision in revisions}
            if shares := {revision: sum(values) / len(values) for revision, values in found.items() if values}:
                return shares
        return {}

    def _shared(self, version: int) -> tuple[list[str], list[dict[str, dict[str, Any]]]]:
        """Texts screened by two or more raters who had not seen each other's answers. A revised screen is nobody's."""
        by_text = [{name: row for name, row in raters.items() if row["mode"] != "revised"} for raters in self._latest(version).values()]
        shared = [raters for raters in by_text if len(raters) > 1]
        return sorted({name for raters in shared for name in raters}), shared

    def agreement(self, version: int = VERSION) -> dict[str, Any] | None:
        """How far independent raters give the same answers to the same texts: question by question, and in the total."""
        names, shared = self._shared(version)
        if not shared:
            return None
        units: dict[str, list[list[int | None]]] = {item: [] for item in QUESTIONS[version]}
        for raters in shared:
            scores = {name: {a["item"]: points(a) for a in row["answers"]} for name, row in raters.items()}
            for item, rows in units.items():
                rows.append([scores.get(name, {}).get(item) for name in names])
        items = {item: _agreement(rows) if len(rows) >= 5 else None for item, rows in units.items()}
        alphas = [found["alpha"] for item, found in items.items() if found and found["alpha"] is not None and item not in CANDIDATES]
        totals = _totals(names, shared)
        gaps = [max(known) - min(known) for known in ([t for t in unit if t is not None] for unit in totals) if len(known) > 1]
        return {"texts": len(shared), "raters": names, "items": items, "scale": scale(version),
                "median": round(median(alphas), 3) if alphas else None, "lowest": min(alphas, default=None), "highest": max(alphas, default=None),
                "mean_gap": round(sum(gaps) / len(gaps), 2) if gaps else None, "total": stats.measurement_error(totals)}

    def error(self, version: int = VERSION) -> dict[str, Any]:
        """How far a total can be trusted: measured in the raters of this workspace when they share enough texts, otherwise in our study."""
        names, shared = self._shared(version)
        measured = stats.measurement_error(_totals(names, shared))
        if measured and measured["texts"] >= MIN_MEASURED:
            return {"source": "own", "sem": round(measured["sem"], 2), "difference": max(1, math.ceil(measured["difference"])), "high": None,
                    "texts": measured["texts"], "raters": names, "scale": scale(version)}
        return STUDY[version] | {"source": "study", "shared": len(shared), "needed": MIN_MEASURED, "scale": scale(version)}

    def compare(self, screening_ids: Sequence[str]) -> dict[str, Any]:
        """Finished screens of one questionnaire side by side: which totals differ, and what else could explain it."""
        rows = [self.get(screening_id) for screening_id in dict.fromkeys(screening_ids)]
        if len(rows) < 2:
            raise LocalizedError("screening.two")
        if any(row["status"] != "complete" for row in rows):
            raise LocalizedError("screening.unfinished")
        if len({row["version"] for row in rows}) > 1:
            raise LocalizedError("screening.versions")
        error = self.error(rows[0]["version"])
        texts = {row["revision_id"]: annotate_revision(self.project, row["revision_id"]) for row in rows}
        genres = {rid: (json.loads(found[0]) or "").strip() if (found := self.db.execute(
            "SELECT m.value_json FROM document_metadata m JOIN document_revisions r ON r.document_id=m.document_id WHERE r.id=? AND m.key='genre'",
            (rid,)).fetchone()) else "" for rid in texts}
        words = [len(annotated.words) for annotated in texts.values()]
        warnings = {
            "text": len(texts) < len(rows), "language": len({annotated.language for annotated in texts.values()}) > 1,
            "genre": len({g.casefold() for g in genres.values() if g}) > 1, "no_genre": not all(genres.values()),
            "length": max(words) >= LONGER * max(1, min(words)), "raters": len({row["rater"] for row in rows}) > 1}
        return {"rows": [row | {"words": len(texts[row["revision_id"]].words), "genre": genres[row["revision_id"]]} for row in rows], "error_band": error,
                "pairs": [pair(a, b, error) for a, b in combinations(rows, 2)],
                "warnings": [name for name, found in warnings.items() if found]}

    def calibration(self, version: int = VERSION) -> dict[str, Any]:
        """The score against the researcher's own verdicts: the only source of a cut-off."""
        totals: dict[str, list[float]] = defaultdict(list)
        verdicts: dict[str, bool] = {}
        for row in (r for raters in self._latest(version).values() for r in raters.values()):
            if row["comparable"] and row["verdict"] is not None:
                totals[row["revision_id"]].append(_on_scale(row))
                verdicts[row["revision_id"]] = row["verdict"]
        worth = sum(verdicts.values())
        result: dict[str, Any] = {"worth": worth, "not_worth": len(verdicts) - worth, "needed": MIN_JUDGED, "scale": scale(version), "curve": None, "careful": None}
        if min(worth, len(verdicts) - worth) >= MIN_JUDGED:
            order = list(verdicts)
            means, outcomes = [sum(totals[r]) / len(totals[r]) for r in order], [int(verdicts[r]) for r in order]
            result["curve"], result["careful"] = cutoff(means, outcomes), cutoff_keeping(means, outcomes, SENSITIVITY)
        return result


def _agreement(units: Sequence[Sequence[int | None]]) -> dict[str, Any] | None:
    try:
        return corpus_lab.agreement(units, "ordinal")
    except LocalizedError:
        return None
