"""A short screen: twelve questions that rank texts by how much they deserve a full critical analysis.

The score is a sum of distinct features, not a measure of one hidden trait, and it has no cut-off
until researchers compare it with their own complete analyses (``calibration``). Every point
needs its evidence: a quotation that is literally in the text, or a note where the evidence is an absence.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BeforeValidator, Field, ValidationError

from ..errors import DocumentError, ModelProviderError
from ..linguistics import corpus_lab
from ..linguistics.annotate import AnnotatedText, annotate_revision
from ..linguistics.outcomes import cutoff
from ..locales import LocalizedError, catalog, resolve, text
from .engine import StudyEngine, _now, _paragraphs, _split, locate
from .runner import Complete, parse_json
from .schema import Model, Text

if TYPE_CHECKING:
    from ..project import Project

ITEMS = (
    "groups", "opposition", "negative_traits", "dehumanisation", "agency", "abstraction",
    "loaded", "voices", "blame", "threat", "taken_for_granted", "power",
)
CONTEXTUAL = {"voices", "power"}  # their evidence is an absence or lies outside the text
MIN_ANSWERED = 8  # with fewer applicable questions the totals are not comparable
MIN_JUDGED = 10  # texts of each kind needed to look for a cut-off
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


def check(annotated: AnnotatedText, answers: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Answers in the order of the questionnaire, with located quotations, and what is still missing."""
    given: dict[str, Answer] = {}
    for raw in answers:
        try:
            answer = Answer.model_validate(raw)
        except ValidationError as error:
            detail = "; ".join(f"{raw.get('item', '')}.{'.'.join(map(str, e['loc']))}" for e in error.errors()[:4])
            raise LocalizedError("cda.shape", detail=detail) from None
        if answer.item in ITEMS:
            given[answer.item] = answer
    stored, problems = [], []
    for item in ITEMS:
        found = given.get(item)
        if found is None:
            problems.append({"item": item, "problem": "missing"})
            continue
        row: dict[str, Any] = found.model_dump() | {"start": None, "end": None, "location": None}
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
    return stored, problems


def total(answers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = [a["score"] for a in answers if a["score"] is not None]
    return {"score": sum(scores), "maximum": 2 * len(scores), "answered": len(answers), "applicable": len(scores),
            "central": sum(s == 2 for s in scores), "comparable": len(scores) >= MIN_ANSWERED}


class Screenings:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.db = project.db
        self.engine = StudyEngine(project)

    # Forms ---------------------------------------------------------------- #

    def create(self, revision_id: str, *, rater: str, mode: str, language: str, status: str = "draft") -> str:
        if mode not in MODES:
            raise LocalizedError("screening.mode")
        name = " ".join(rater.split())[:80]
        if not name:
            raise LocalizedError("screening.rater")
        annotate_revision(self.project, revision_id)
        screening_id = uuid.uuid4().hex[:12]
        with self.db:
            self.db.execute("INSERT INTO cda_screenings VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (screening_id, revision_id, name, mode, resolve(language), status, "[]", None, _now(), _now()))
        return screening_id

    def _rows(self, where: str = "", values: Sequence[str] = ()) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT s.*,d.display_name,m.value_json AS verdict FROM cda_screenings s JOIN document_revisions r ON r.id=s.revision_id "
            "JOIN documents d ON d.id=r.document_id LEFT JOIN document_metadata m ON m.document_id=d.id AND m.key=? "
            f"{where} ORDER BY s.created_at DESC,s.rowid DESC", (VERDICT, *values)).fetchall()
        result = []
        for row in rows:
            answers = json.loads(row["answers_json"])
            result.append({
                "id": row["id"], "revision_id": row["revision_id"], "document": row["display_name"], "rater": row["rater"], "mode": row["mode"],
                "language": row["language"], "status": row["status"], "answers": answers, "error": row["error"], "created_at": row["created_at"],
                "updated_at": row["updated_at"], "verdict": json.loads(row["verdict"]) if row["verdict"] else None, **total(answers)})
        return result

    def get(self, screening_id: str) -> dict[str, Any]:
        rows = self._rows("WHERE s.id=?", (screening_id,))
        if not rows:
            raise LocalizedError("screening.unknown")
        problems = check(annotate_revision(self.project, rows[0]["revision_id"]), rows[0]["answers"])[1]
        return rows[0] | {"problems": problems}

    def all(self) -> list[dict[str, Any]]:
        """Complete screens first, from the highest share of points to the lowest."""
        return sorted(self._rows(), key=lambda r: (r["status"] != "complete", -(r["score"] / r["maximum"] if r["maximum"] else 0)))

    def save(self, screening_id: str, answers: Sequence[Mapping[str, Any]], *, by_person: bool = False) -> dict[str, Any]:
        """Keep the answers. The screen is complete when all twelve carry their evidence.

        Answers of a model that a person has changed are neither one's nor the other's: they are marked as revised.
        """
        current = self.get(screening_id)
        stored, problems = check(annotate_revision(self.project, current["revision_id"]), answers)
        mode = "revised" if by_person and current["mode"] != "person" and stored != current["answers"] else current["mode"]
        with self.db:
            self.db.execute("UPDATE cda_screenings SET answers_json=?,status=?,mode=?,error=NULL,updated_at=? WHERE id=?",
                            (json.dumps(stored, ensure_ascii=False), "draft" if problems else "complete", mode, _now(), screening_id))
        return self.get(screening_id)

    def set_status(self, screening_id: str, status: str, error: str | None = None) -> None:
        with self.db:
            self.db.execute("UPDATE cda_screenings SET status=?,error=?,updated_at=? WHERE id=?", (status, error, _now(), screening_id))

    def delete(self, screening_id: str) -> None:
        self.get(screening_id)
        with self.db:
            self.db.execute("DELETE FROM cda_screenings WHERE id=?", (screening_id,))

    # The questionnaire as a task for a model or an assistant --------------- #

    def task(self, revision_id: str, language: str) -> str:
        language = resolve(language)
        annotated = annotate_revision(self.project, revision_id)
        body, shown = material(annotated)
        texts = catalog(language, "screening")
        questions = "\n\n".join(
            f"### {key}: {q['name']}\n{q['question']}\n0: {texts['zero']}\n1: {q['one']}\n2: {q['two']}\n{q['caution']}"
            for key, q in ((k, texts["items"][k]) for k in ITEMS))
        details = self.db.execute(
            "SELECT m.key,m.value_json FROM document_metadata m JOIN document_revisions r ON r.document_id=m.document_id WHERE r.id=? "
            "AND m.key IN ('author','date','genre','source')", (revision_id,)).fetchall()
        known = "\n".join(f"- {r['key']}: {json.loads(r['value_json'])}" for r in details if json.loads(r["value_json"]))
        shape = json.dumps({"answers": [{"item": ITEMS[0], "score": 1, "quote": "…", "note": ""}, "…"]}, ensure_ascii=False)
        parts = [self.engine.instruction("screening", language)[1], f"## {text(language, 'screening.h.questions')}\n\n{questions}"]
        if shown < 1:
            parts.append(text(language, "screening.sampled", share=round(100 * shown)))
        parts.append(f"## {text(language, 'cda.h.document')}: {annotated.name}" + (f"\n\n{known}" if known else ""))
        parts.append(body)
        parts.append(f"{text(language, 'cda.output', language=catalog(language, 'codes')['languages'][language])}\n{shape}")
        return "\n\n".join(parts)

    def problems_text(self, problems: Sequence[Mapping[str, Any]], language: str) -> list[str]:
        names = catalog(language, "screening")["items"]
        return [text(language, f"screening.{p['problem']}", item=f"{names[p['item']]['name']} ({p['item']})") for p in problems]

    def run(self, screening_id: str, complete: Complete, stop: threading.Event | None = None) -> None:
        """Ask a model and return its answers to it while some evidence is missing."""
        info = self.get(screening_id)
        language = info["language"]
        prompt = task = self.task(info["revision_id"], language)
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
                parsed = parse_json(answer).get("answers")
                if not isinstance(parsed, list) or not all(isinstance(a, dict) for a in parsed):
                    raise LocalizedError("cda.shape", detail="answers")
                result = self.save(screening_id, parsed)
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

    def _latest(self) -> dict[str, dict[str, dict[str, Any]]]:
        """The last complete screen of every rater, by text."""
        by_text: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in self._rows():
            if row["status"] == "complete":
                by_text[row["revision_id"]].setdefault(row["rater"], row)
        return by_text

    def agreement(self) -> dict[str, Any] | None:
        """How far independent raters give the same answers to the same texts."""
        by_text = {rid: {name: row for name, row in raters.items() if row["mode"] != "revised"} for rid, raters in self._latest().items()}
        shared = {rid: raters for rid, raters in by_text.items() if len(raters) > 1}
        if not shared:
            return None
        names = sorted({name for raters in shared.values() for name in raters})
        units: dict[str, list[list[int | None]]] = {item: [] for item in ITEMS}
        for raters in shared.values():
            scores = {name: {a["item"]: a["score"] for a in row["answers"]} for name, row in raters.items()}
            for item in ITEMS:
                units[item].append([scores.get(name, {}).get(item) for name in names])
        everything = [unit for rows in units.values() for unit in rows]
        gaps = [max(r["score"] for r in raters.values()) - min(r["score"] for r in raters.values()) for raters in shared.values()]
        return {"texts": len(shared), "raters": names, "overall": _agreement(everything), "mean_gap": round(sum(gaps) / len(gaps), 2),
                "items": {item: _agreement(rows) if len(rows) >= 5 else None for item, rows in units.items()}}

    def calibration(self) -> dict[str, Any]:
        """The score against the researcher's own verdicts: the only source of a cut-off."""
        points: dict[str, list[float]] = defaultdict(list)
        verdicts: dict[str, bool] = {}
        for row in (r for raters in self._latest().values() for r in raters.values()):
            if row["comparable"] and row["verdict"] is not None:
                points[row["revision_id"]].append(24 * row["score"] / row["maximum"])
                verdicts[row["revision_id"]] = row["verdict"]
        worth = sum(verdicts.values())
        result: dict[str, Any] = {"worth": worth, "not_worth": len(verdicts) - worth, "needed": MIN_JUDGED, "curve": None}
        if min(worth, len(verdicts) - worth) >= MIN_JUDGED:
            order = list(verdicts)
            result["curve"] = cutoff([sum(points[r]) / len(points[r]) for r in order], [int(verdicts[r]) for r in order])
        return result


def _agreement(units: Sequence[Sequence[int | None]]) -> dict[str, Any] | None:
    try:
        return corpus_lab.agreement(units, "ordinal")
    except LocalizedError:
        return None
