"""A study as a sequence of tasks: the engine states each one, checks the answer and stores it.

Whoever does the reading (a model provider, an assistant connected through MCP or a person)
receives the same task and passes the same checks. State lives in the project database, so a
study can stop at any point and go on later.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..linguistics.annotate import AnnotatedText, annotate_revision
from ..linguistics.grammar import discourse_marks
from ..linguistics.query import compile_query, is_query
from ..locales import LocalizedError, instruction, labels, resolve, text
from ..versioning import software_version
from . import quality
from .schema import (
    Challenge,
    Consolidation,
    ContextModel,
    Findings,
    HypothesisTest,
    IdeologyModel,
    Proposition,
    Section,
    SegmentCoding,
    Silences,
)
from .tables import OWN_VOICES, coding_consistency, language_tables, proposition_tables, tables_text
from .templates import TEMPLATES

if TYPE_CHECKING:
    from ..project import Project

INSTRUCTIONS = ("role", "context", "coding", "consolidation", "findings", "ideology", "silences", "challenge", "essay", "hypothesis", "screening")
# key, words asked for in a long text, minimum passages, levels of the findings it develops
SECTIONS: tuple[tuple[str, tuple[int, int], int, tuple[str, ...]], ...] = (
    ("planteamiento", (450, 700), 3, ("macrostructure", "superstructure")),
    ("actores", (650, 950), 6, ("actors", "syntax")),
    ("estrategias", (750, 1_100), 8, ("lexicon", "semantics", "rhetoric", "argumentation", "pragmatics")),
    ("ideologia", (700, 1_000), 6, ()),
    ("cierre", (450, 700), 2, ()),
)
_ENOUGH = 0.7  # of the words asked for: only what falls well short comes back
SYNTHESIS = ("consolidation", "findings", "ideology", "silences", "challenge")
# What the examiner and the writer see of an item besides its statement. Only studies from before the three steps have a function.
DETAIL = ("definition", "form", "relation", "model", "society", "function", "knowledge", "alternative", "comparison", "means", "circumstances", "goal", "value",
          "warrant", "weak_point", "orientation", "group", "attitudes", "outside", "rival", "basis", "consequence", "objection")
_MAX_DIGEST = 90_000


class StudyConfig(BaseModel):
    """What the researcher decides. The hypothesis is withheld until the analysis is done."""

    model_config = ConfigDict(extra="ignore")

    language: str = "es"
    question: str = Field(default="", max_length=2_000)
    hypothesis: str = Field(default="", max_length=4_000)
    context_notes: str = Field(default="", max_length=12_000)
    sources: list[dict[str, str]] = Field(default_factory=list, max_length=12)
    reference_ids: list[str] = Field(default_factory=list, max_length=200)
    segment_chars: int = Field(default=5_000, ge=1_500, le=12_000)
    max_segments: int = Field(default=80, ge=1, le=400)
    double_coding: bool = True
    hide_source: bool = False
    preset: str = ""


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    title: str
    instructions: str
    material: str
    output: str

    @property
    def prompt(self) -> str:
        return f"{self.instructions}\n\n{self.material}\n\n{self.output}"


@dataclass(frozen=True)
class Segment:
    ordinal: int
    revision_id: str
    first: int
    last: int


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _stream(annotated: AnnotatedText, first: int, last: int) -> tuple[str, list[int]]:
    """Letters and digits only, with the token each one belongs to."""
    characters: list[str] = []
    owners: list[int] = []
    for token in annotated.tokens[first:last]:
        for char in token.norm:
            if char.isalnum():
                characters.append(char)
                owners.append(token.i)
    return "".join(characters), owners


def locate(annotated: AnnotatedText, first: int, last: int, quote: str, after: int = 0) -> tuple[int, int] | None:
    """Token range of a literal quotation. Spacing and punctuation are ignored, words are not.

    A repeated sentence is taken from ``after`` onwards when it occurs again there.
    """
    needle = "".join(c for c in quote.casefold() if c.isalnum())
    if len(needle) < 6:
        return None
    haystack, owners = _stream(annotated, first, last)
    match: tuple[int, int] | None = None
    position = haystack.find(needle)
    while position >= 0:
        end = position + len(needle)
        whole = (position == 0 or owners[position - 1] != owners[position]) and (
            end == len(owners) or owners[end] != owners[end - 1]
        )
        if whole and (match is None or owners[position] >= after):
            match = owners[position], owners[end - 1] + 1
            if match[0] >= after:
                break
        position = haystack.find(needle, position + 1)
    return match


class StudyEngine:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.db = project.db

    # ----------------------------------------------------------------- #
    # Studies
    # ----------------------------------------------------------------- #

    def plan(self, revision_ids: Sequence[str], config: StudyConfig) -> tuple[list[Segment], int]:
        """Segments to read and how many the documents have in total."""
        segments: list[tuple[str, int, int]] = []
        by_document: list[int] = []
        for revision_id in revision_ids:
            annotated = annotate_revision(self.project, revision_id)
            found = _split(annotated, config.segment_chars)
            by_document.append(len(found))
            segments += [(revision_id, first, last) for first, last in found]
        total = len(segments)
        if total > config.max_segments:
            # A regular sample over the whole corpus, stated as such in the report.
            step = total / config.max_segments
            segments = [segments[math.floor(i * step)] for i in range(config.max_segments)]
        return [Segment(i, *item) for i, item in enumerate(segments)], total

    def estimate(self, revision_ids: Sequence[str], config: StudyConfig) -> dict[str, Any]:
        """Calls and approximate tokens before spending anything."""
        segments, total = self.plan(revision_ids, config)
        recoded = len(self._recoded(len(segments), config))
        calls = len(segments) + recoded + 1 + len(SYNTHESIS) + len(SECTIONS) + bool(config.hypothesis.strip())
        coding = len(segments) + recoded
        size = config.segment_chars / 3.6
        return {
            "segments": len(segments), "segments_total": total, "coverage": round(len(segments) / total, 3) if total else 0,
            "calls": calls, "input_tokens": round(coding * (size + 4_800) + (calls - coding) * (4_000 + min(_MAX_DIGEST / 3.6 + 20_000, len(segments) * 2_000))),
            # Both figures were fitted to a complete study by a reasoning model: 2.4 tokens written per character read, 11,000 per later step.
            "output_tokens": round(coding * config.segment_chars * 2.4 + (calls - coding) * 11_000),
        }

    def create(self, title: str, revision_ids: Sequence[str], config: StudyConfig, *, mode: str) -> str:
        unique = list(dict.fromkeys(revision_ids))
        config.language = resolve(config.language)
        if set(unique) & set(config.reference_ids):
            raise LocalizedError("lab.same_document")
        segments, total = self.plan(unique, config) if unique else ([], 0)
        if not segments:
            raise LocalizedError("cda.no_texts")
        study_id = uuid.uuid4().hex[:12]
        if mode == "host":
            # The assistant would see its own first coding, and has already read who speaks: neither would mean anything.
            config.double_coding = config.hide_source = False
        stored = config.model_dump() | {"segments_total": total}
        with self.db:
            self.db.execute(
                "INSERT INTO cda_studies VALUES(?,?,?,?,?,?,?,?,?)",
                (study_id, title.strip()[:200] or "—", "ready", mode, json.dumps(unique), json.dumps(stored), None, _now(), _now()),
            )
            for segment in segments:
                tokens = annotate_revision(self.project, segment.revision_id).tokens
                self.db.execute(
                    "INSERT INTO cda_segments VALUES(?,?,?,?,?,?,?)",
                    (study_id, segment.ordinal, segment.revision_id, tokens[segment.first].start,
                     tokens[segment.last - 1].end, "pending", json.dumps({"tokens": [segment.first, segment.last]})),
                )
        return study_id

    def study(self, study_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM cda_studies WHERE id=?", (study_id,)).fetchone()
        if row is None:
            raise LocalizedError("cda.unknown_study")
        return {"id": row["id"], "title": row["title"], "status": row["status"], "mode": row["mode"],
                "revision_ids": json.loads(row["revision_ids_json"]), "config": json.loads(row["config_json"]),
                "error": row["error"], "created_at": row["created_at"], "updated_at": row["updated_at"]}

    def studies(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT id FROM cda_studies ORDER BY updated_at DESC").fetchall()
        return [self.study(row["id"]) | {"progress": self.progress(row["id"])} for row in rows]

    def set_status(self, study_id: str, status: str, error: str | None = None) -> None:
        with self.db:
            self.db.execute("UPDATE cda_studies SET status=?,error=?,updated_at=? WHERE id=?", (status, error, _now(), study_id))

    def delete(self, study_id: str) -> None:
        self.study(study_id)
        with self.db:
            for table in ("cda_propositions", "cda_segments", "cda_stages"):
                self.db.execute(f"DELETE FROM {table} WHERE study_id=?", (study_id,))
            self.db.execute("DELETE FROM cda_studies WHERE id=?", (study_id,))

    def reopen(self, study_id: str, stage: str) -> None:
        """Discard a synthesis stage and everything that was built on it."""
        order = [*SYNTHESIS, *(f"essay:{key}" for key, *_ in SECTIONS), "hypothesis"]
        if stage not in order:
            raise LocalizedError("cda.unknown_task")
        start = order.index(stage)
        with self.db:
            for name in order[start:]:
                self.db.execute("DELETE FROM cda_stages WHERE study_id=? AND stage IN (?,?)", (study_id, name, f"attempt:{name}"))
        self.set_status(study_id, "ready")

    # ----------------------------------------------------------------- #
    # Stored pieces
    # ----------------------------------------------------------------- #

    def stage(self, study_id: str, name: str) -> Any:
        row = self.db.execute("SELECT payload_json FROM cda_stages WHERE study_id=? AND stage=?", (study_id, name)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_stage(self, study_id: str, name: str, payload: object) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO cda_stages VALUES(?,?,?,?) ON CONFLICT(study_id,stage) DO UPDATE SET "
                "payload_json=excluded.payload_json,updated_at=excluded.updated_at",
                (study_id, name, json.dumps(payload, ensure_ascii=False), _now()),
            )
            self.db.execute("UPDATE cda_studies SET updated_at=? WHERE id=?", (_now(), study_id))

    def segments(self, study_id: str) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM cda_segments WHERE study_id=? ORDER BY ordinal", (study_id,)).fetchall()
        return [{"ordinal": r["ordinal"], "revision_id": r["revision_id"], "status": r["status"],
                 "start": r["start_offset"], "end": r["end_offset"], **json.loads(r["payload_json"] or "{}")} for r in rows]

    def propositions(self, study_id: str, *, rejected: bool = False) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM cda_propositions WHERE study_id=? ORDER BY ordinal", (study_id,)).fetchall()
        return [json.loads(r["payload_json"]) | {"review": r["review"], "note": r["note"]}
                for r in rows if rejected or r["review"] != "rejected"]

    def update_proposition(self, study_id: str, pid: str, *, by: str, changes: Mapping[str, Any] | None = None,
                           review: str | None = None, note: str | None = None) -> dict[str, Any]:
        """A researcher's decision on one proposition, taken on the page or recorded by an assistant.

        The quotation never changes, and the first correction keeps what the analyst had coded.
        """
        ordinal = _ordinal(pid)
        row = self.db.execute("SELECT * FROM cda_propositions WHERE study_id=? AND ordinal=?", (study_id, ordinal)).fetchone()
        if row is None:
            raise LocalizedError("cda.unknown_proposition")
        payload = json.loads(row["payload_json"])
        if changes:
            allowed = {k: v for k, v in changes.items() if k in Proposition.model_fields and k != "quote"}
            corrected = Proposition.model_validate({**payload, **allowed}).model_dump(exclude={"quote", "replaced"})
            annotated, first, last, _ = self._segment(study_id, payload["segment"])
            if lost := [x for found in _unfounded(corrected, _stream(annotated, first, last)[0]).values() for x in found]:
                raise LocalizedError("cda.unfounded", items=", ".join(lost))
            if "original" not in payload and row["review"] != "edited":  # what an earlier version corrected has lost it
                payload["original"] = {k: payload[k] for k in corrected}
            payload |= corrected
            review = "edited"
        if review:
            payload["review_by"] = by
        with self.db:
            self.db.execute(
                "UPDATE cda_propositions SET payload_json=?,review=?,note=?,updated_at=? WHERE study_id=? AND ordinal=?",
                (json.dumps(payload, ensure_ascii=False), review or row["review"], row["note"] if note is None else note[:2_000],
                 _now(), study_id, ordinal),
            )
        return payload | {"review": review or row["review"], "note": note if note is not None else row["note"]}

    # ----------------------------------------------------------------- #
    # Instructions that the researcher can edit
    # ----------------------------------------------------------------- #

    def instruction(self, name: str, language: str) -> tuple[str, str]:
        title, body = instruction(language, name)
        row = self.db.execute("SELECT content FROM cda_instructions WHERE key=?", (f"{language}:{name}",)).fetchone()
        return title, row["content"] if row else body

    def instructions(self, language: str) -> list[dict[str, Any]]:
        result = []
        for name in INSTRUCTIONS:
            title, body = self.instruction(name, language)
            result.append({"key": name, "title": title, "content": body, "edited": body != instruction(language, name)[1]})
        return result

    def set_instruction(self, name: str, language: str, content: str | None) -> None:
        if name not in INSTRUCTIONS:
            raise LocalizedError("cda.unknown_instruction")
        key = f"{language}:{name}"
        with self.db:
            if content is None:
                self.db.execute("DELETE FROM cda_instructions WHERE key=?", (key,))
            elif not content.strip():
                raise LocalizedError("cda.empty_instruction")
            else:
                self.db.execute(
                    "INSERT INTO cda_instructions VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET "
                    "content=excluded.content,updated_at=excluded.updated_at", (key, content.strip()[:20_000], _now()))

    # ----------------------------------------------------------------- #
    # Progress and pending tasks
    # ----------------------------------------------------------------- #

    @staticmethod
    def _recoded(count: int, config: StudyConfig) -> list[int]:
        """One segment in five, spread over the document, is coded twice."""
        if not config.double_coding or count < 3:
            return []
        wanted = max(2, round(count / 5))
        return sorted({math.floor((i + 0.5) * count / wanted) for i in range(wanted)})

    def _twice(self, segments: Sequence[Mapping[str, Any]], config: StudyConfig) -> list[int]:
        """What could not be read once has nothing to be compared with."""
        return [n for n in self._recoded(len(segments), config) if segments[n]["status"] != "failed"]

    def pending(self, study_id: str) -> list[str]:
        """Identifiers of the tasks that can be done now; coding tasks can run in parallel."""
        config = StudyConfig.model_validate(self.study(study_id)["config"])
        if self.stage(study_id, "context") is None:
            return ["context"]
        segments = self.segments(study_id)
        pending = [f"segment:{s['ordinal']}" for s in segments if s["status"] not in {"done", "failed"}]
        pending += [f"recode:{n}" for n in self._twice(segments, config) if self.stage(study_id, f"recode:{n}") is None]
        if pending:
            return pending
        for name in SYNTHESIS:
            if self.stage(study_id, name) is None:
                return [name]
        for key, *_ in SECTIONS:
            if self.stage(study_id, f"essay:{key}") is None:
                return [f"essay:{key}"]
        if config.hypothesis.strip() and self.stage(study_id, "hypothesis") is None:
            return ["hypothesis"]
        return []

    def progress(self, study_id: str) -> dict[str, Any]:
        config = StudyConfig.model_validate(self.study(study_id)["config"])
        segments = self.segments(study_id)
        recoded = self._twice(segments, config)
        stages = ["context", *SYNTHESIS, *(f"essay:{k}" for k, *_ in SECTIONS), *(["hypothesis"] if config.hypothesis.strip() else [])]
        done = [name for name in stages if self.stage(study_id, name) is not None]
        read = sum(s["status"] in {"done", "failed"} for s in segments)
        again = sum(self.stage(study_id, f"recode:{n}") is not None for n in recoded)
        total = len(stages) + len(segments) + len(recoded)
        return {"done": len(done) + read + again, "total": total, "segments_done": read, "segments": len(segments),
                "stages": done, "next": self.pending(study_id)[:1]}

    def tasks(self, study_id: str, limit: int = 1) -> list[Task]:
        return [self.task(study_id, task_id) for task_id in self.pending(study_id)[: max(1, limit)]]

    def task(self, study_id: str, task_id: str) -> Task:
        study = self.study(study_id)
        config = StudyConfig.model_validate(study["config"])
        kind, _, detail = task_id.partition(":")
        builder = getattr(self, f"_build_{_family(kind)}", None)
        if builder is None or task_id not in self.pending(study_id):
            raise LocalizedError("cda.unknown_task")
        title, body = self.instruction(_family(kind), config.language)
        material = builder(study, config, detail)
        values: dict[str, Any] = {}
        if kind in {"segment", "recode"}:
            values = {"n": int(detail) + 1, "total": len(self.segments(study_id))}
        elif kind == "essay":
            values = {"title": text(config.language, f"cda.section.{detail}")}
        template = TEMPLATES[_family(kind)]
        output = f"{text(config.language, 'cda.output', language=labels(config.language, 'languages')[config.language])}\n{template}"
        return Task(task_id, kind, text(config.language, f"cda.stage.{kind}", **values), f"# {title}\n\n{body}", material, output)

    def document_name(self, revision_id: str) -> str:
        return annotate_revision(self.project, revision_id).name

    def location(self, segment: Mapping[str, Any]) -> str:
        return annotate_revision(self.project, segment["revision_id"]).location(segment["start"])

    def role(self, study_id: str) -> str:
        return self.instruction("role", self.study(study_id)["config"]["language"])[1]

    # ----------------------------------------------------------------- #
    # Material of each task
    # ----------------------------------------------------------------- #

    def _texts(self, study: Mapping[str, Any]) -> dict[str, AnnotatedText]:
        return {rid: annotate_revision(self.project, rid) for rid in study["revision_ids"]}

    def _build_context(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        texts = self._texts(study)
        parts = []
        listing = []
        for rid, annotated in list(texts.items())[:60]:
            row = self.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (rid,)).fetchone()
            metadata = {k: v for k, v in self.project.document_metadata(row["document_id"]).items() if isinstance(v, (str, int, float))}
            listing.append(f"- {annotated.name}" + (f" — {json.dumps(metadata, ensure_ascii=False)}" if metadata else ""))
        parts.append(say.block("documents", "\n".join(listing)))
        if config.context_notes.strip():
            parts.append(say.block("notes", config.context_notes.strip()))
        if config.sources:
            parts.append(say.block("sources", "\n\n".join(
                f"[{i}] {s.get('title', '')} — {s.get('url', '')} ({s.get('retrieved', '')})\n{s.get('text', '')[:4_000]}"
                for i, s in enumerate(config.sources, 1))))
        single = len(texts) == 1
        for annotated in list(texts.values())[: 1 if single else 4]:
            head = _within(annotated, 0, 5_000 if single else 1_800)
            parts.append(say.block("opening", f"{annotated.name}\n\n{annotated.render(0, head)}"))
            if single and head < len(annotated.tokens):
                tail = max(head, len(annotated.tokens) - 300)
                parts.append(say.block("closing", annotated.render(tail, len(annotated.tokens))))
        return "\n\n".join(parts)

    def _context_line(self, study_id: str, config: StudyConfig) -> str:
        """What the coding needs: who speaks and over whom they have power. The orientation stays out, so as not to lead it."""
        context = self.stage(study_id, "context")
        if not context:
            return ""
        fields = [context["speaker"]["who"], context["speaker"]["roles"], context["genre"]["value"], context["date"]["value"],
                  context["place"]["value"], context["occasion"]["value"]]
        power, answers = labels(config.language, "power"), labels(config.language, "answers")
        relations = [f"{g['who']}: {power[g['power']]}, {answers[g['answers']]}" for g in context.get("power", {}).get("groups", ())]
        if config.hide_source:
            fields, relations = ([x for x in part if not self._names_speaker(study_id, x)] for part in (fields[1:], relations))
        return "\n- ".join(["; ".join(f for f in fields if f), *relations])

    def _names_speaker(self, study_id: str, value: str) -> bool:
        """Whether a piece of the context repeats a proper name given for whoever speaks, a party or an institution included."""
        speaker = self.stage(study_id, "context")["speaker"]
        words = re.findall(r"\w+", speaker["who"]) + re.findall(r"\w+", speaker["roles"])[1:]
        names = {w for w in words if w[0].isupper() and (len(w) > 2 or w.isupper())}
        return not names.isdisjoint(re.findall(r"\w+", value))

    def _extent(self, study_id: str, say: _Say, kind: str, **most: int) -> str:
        """How much to give in a text of this length. Asking a page for as much as a book fills it with what is not there."""
        share = quality.share(len(self.propositions(study_id)))
        return say.block("extent", text(say.language, f"cda.extent.{kind}", **{k: max(1, round(n * share)) for k, n in most.items()}))

    def _situation(self, study_id: str, say: _Say) -> str:
        return say.block("context", json.dumps(self.stage(study_id, "context"), ensure_ascii=False))

    def _segment(self, study_id: str, ordinal: int) -> tuple[AnnotatedText, int, int, dict[str, Any]]:
        row = next(s for s in self.segments(study_id) if s["ordinal"] == ordinal)
        first, last = row["tokens"]
        return annotate_revision(self.project, row["revision_id"]), first, last, row

    def _build_coding(self, study: Mapping[str, Any], config: StudyConfig, detail: str) -> str:
        say = _Say(config.language)
        annotated, first, last, _ = self._segment(study["id"], int(detail))
        total = len(self.segments(study["id"]))
        parts = [] if config.hide_source else [say.block("document", annotated.name)]
        parts.append(say.block("context", self._context_line(study["id"], config)))
        if (question := config.question.strip()) and not (config.hide_source and self._names_speaker(study["id"], question)):
            parts.append(say.block("question", question))
        if first > 0:
            sentence = annotated.tokens[first - 1].sentence
            start = annotated.sentences[max(0, sentence - 1)][0]
            parts.append(say.block("previous", annotated.render(start, first)))
        location = annotated.location(annotated.tokens[first].start)
        parts.append(f"## {text(config.language, 'cda.h.segment', n=int(detail) + 1, total=total, location=location)}\n\n"
                     f"### {say('text')}\n\n{_paragraphs(annotated, first, last)}")
        hints = _hints(annotated, first, last, config.language)
        if hints:
            parts.append(say.block("forms", hints))
        return "\n\n".join(parts)

    def _build_consolidation(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        names: Counter[str] = Counter()
        sides: dict[str, Counter[str]] = {}
        issues: Counter[str] = Counter()
        for p in self.propositions(study["id"]):
            for actor in p["actors"]:
                names[actor["name"]] += 1
                sides.setdefault(actor["name"], Counter())[actor["side"]] += 1
            if p["issue"]:
                issues[p["issue"]] += 1
        listing = "\n".join(f"- {n} ({c}): " + ", ".join(f"{s} {k}" for s, k in sides[n].most_common()) for n, c in names.most_common(220))
        return "\n\n".join([say.block("context", self._context_line(study["id"], config)), say.block("names", listing),
                            say.block("issue_names", "\n".join(f"- {n} ({c})" for n, c in issues.most_common(160)))])

    def tables(self, study_id: str) -> dict[str, Any]:
        """Computed on demand from the current state, so edits are always reflected."""
        study = self.study(study_id)
        consolidation = self.stage(study_id, "consolidation")
        texts = list(self._texts(study).values())
        # A comparison document may have been deleted since the study was created.
        kept = {row["id"] for row in self.db.execute("SELECT id FROM document_revisions")}
        reference = [annotate_revision(self.project, rid) for rid in study["config"].get("reference_ids", ()) if rid in kept]
        return {"coding": proposition_tables(self.propositions(study_id), consolidation),
                "language": language_tables(texts, consolidation, reference)}

    def tables_text(self, study_id: str) -> str:
        tables = self.tables(study_id)
        return tables_text(tables["coding"], tables["language"], self.study(study_id)["config"]["language"])

    def _digest(self, study_id: str, language: str) -> str:
        """Every proposition in one line; when they do not fit, the central ones and a regular sample."""
        propositions = self.propositions(study_id)
        lines = {p["id"]: _line(p) for p in propositions}
        chosen = [p["id"] for p in propositions]
        if sum(map(len, lines.values())) > _MAX_DIGEST:
            chosen, used = [], 0
            central = [p["id"] for p in propositions if p["salience"] == 3]
            others = [p["id"] for p in propositions if p["salience"] < 3]
            step = max(1, round(sum(len(lines[i]) for i in others) / max(1, _MAX_DIGEST - sum(len(lines[i]) for i in central))))
            for pid in [*central, *others[::step]]:
                if used + len(lines[pid]) > _MAX_DIGEST:
                    break
                used += len(lines[pid])
                chosen.append(pid)
            chosen.sort(key=_ordinal)
        body = "\n".join(lines[pid] for pid in chosen)
        if len(chosen) < len(propositions):
            body = text(language, "cda.omitted", shown=len(chosen), total=len(propositions)) + "\n" + body
        return body

    def _overview(self, study: Mapping[str, Any], config: StudyConfig) -> list[str]:
        say = _Say(config.language)
        macros = "\n".join(f"{s['ordinal'] + 1}. {s['macro']}" for s in self.segments(study["id"]) if s.get("macro"))
        parts = [self._situation(study["id"], say)]
        if config.question.strip():
            parts.append(say.block("question", config.question.strip()))
        return [*parts, say.block("macro", macros), say.block("tables", self.tables_text(study["id"]))]

    def _build_findings(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        return "\n\n".join([*self._overview(study, config), say.block("propositions", self._digest(study["id"], config.language)),
                            self._extent(study["id"], say, "findings", low=8, high=12, levels=3, topics=8)])

    def _build_ideology(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        findings = self.stage(study["id"], "findings")
        listing = "\n".join(f"F{i}. {f['claim']} [{', '.join(f['evidence'])}]" for i, f in enumerate(findings["findings"], 1))
        return "\n\n".join([*self._overview(study, config), say.block("findings", listing),
                            say.block("propositions", self._digest(study["id"], config.language)), self._extent(study["id"], say, "ideology", arguments=6)])

    def _build_silences(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        ideology = self.stage(study["id"], "ideology")
        summary = "\n".join([*(f"- {a['issue']}: {a['content']}" for a in ideology["attitudes"]),
                             *(f"- {a['claim']} ← {a['circumstances']}; {a['warrant']}" for a in ideology["arguments"])])
        return "\n\n".join([*self._overview(study, config), say.block("ideology", summary),
                            say.block("propositions", self._digest(study["id"], config.language)), self._extent(study["id"], say, "silences", silences=8, unexpected=5)])

    def items(self, study_id: str) -> list[dict[str, Any]]:
        """Everything the examiner has to judge, with a short identifier."""
        findings, ideology, silences = (self.stage(study_id, n) for n in ("findings", "ideology", "silences"))
        language = self.study(study_id)["config"]["language"]
        relations, moves = labels(language, "relations"), labels(language, "square")
        items = [{"id": f"F{i}", "kind": "finding", "statement": f["claim"], **f} for i, f in enumerate(findings["findings"], 1)]
        items += [{"id": f"A{i}", "kind": "attitude", "label": x["issue"], "statement": f"{x['issue']}: {x['content']}", **x} for i, x in enumerate(ideology["attitudes"], 1)]
        items += [{"id": f"Q{i}", "kind": "move", "label": moves[x["cell"]], "statement": f"{moves[x['cell']]}: {x['content']}", **x} for i, x in enumerate(ideology["square"], 1)]
        items += [{"id": f"R{i}", "kind": "argument", "statement": x["claim"], **x} for i, x in enumerate(ideology["arguments"], 1)]
        items += [{"id": f"I{i}", "kind": "ideology", "label": f"{x['name']} ({x['strength']})", "statement": f"{x['name']} ({x['strength']}): {'; '.join(x['beliefs'])}", **x}
                  for i, x in enumerate(ideology["ideologies"], 1)]
        items += [{"id": f"C{i}", "kind": "link", "label": (label := f"{x['source']} {relations[x['relation']]} {x['target']}"), "statement": f"{label}: {x['how']}", **x}
                  for i, x in enumerate(ideology["configuration"], 1)]
        items += [{"id": f"S{i}", "kind": "silence", "statement": x["expected"], "evidence": [], **x}
                  for i, x in enumerate(silences["silences"], 1)]
        return items

    def _quotes(self, study_id: str, identifiers: Sequence[str]) -> str:
        found = {p["id"]: p for p in self.propositions(study_id)}
        wanted = [pid for pid in dict.fromkeys(identifiers) if pid in found]
        return "\n".join(f"[{pid}] «{found[pid]['quote']}» ({found[pid]['location']}; {found[pid]['voice']}) → {found[pid]['proposition']}"
                         + "".join(f" | {i['content']} (←{i['trigger']})" for i in found[pid]["implicit"][:2])
                         + "".join(f" | {d['code']} «{d['form']}»: {d['function']}" for d in found[pid]["devices"][:3])
                         for pid in sorted(wanted, key=_ordinal))

    def _build_challenge(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        lines, used = [], []
        for item in self.items(study["id"]):
            used += _passages(item)
            lines.append(_entry(item) + (f"\n   {self._hits_text(item, config.language)}" if item["kind"] == "silence" else ""))
        return "\n\n".join([self._situation(study["id"], say), say.block("tables", self.tables_text(study["id"])),
                            say.block("examined", "\n".join(lines)), say.block("evidence", self._quotes(study["id"], used))])

    @staticmethod
    def _hits_text(silence: Mapping[str, Any], language: str) -> str:
        return "; ".join(f"{h['query']}: " + (text(language, "cda.f.missed", n=h["count"]) if h["count"] else text(language, "cda.f.absent"))
                         for h in silence.get("hits", ()))

    def approved(self, study_id: str) -> list[dict[str, Any]]:
        """Items that survived the examination, with the corrected wording when there is one."""
        verdicts = {v["id"]: v for v in (self.stage(study_id, "challenge") or {"verdicts": []})["verdicts"]}
        result = []
        dropped = set()
        for item in self.items(study_id):
            verdict = verdicts.get(item["id"], {"verdict": "keep", "objection": "", "revised": "", "counterevidence": []})
            if verdict["verdict"] == "drop":
                dropped.add(item.get("issue", "").casefold())
                continue
            if item["kind"] == "ideology":
                item["attitudes"] = [a for a in item.get("attitudes", ()) if a.casefold() not in dropped]
            if verdict["verdict"] == "revise" and verdict["revised"]:
                item["revised"] = _unlabelled(item.get("label", ""), verdict["revised"])
                item["statement"] = ": ".join(filter(None, (item.get("label"), item["revised"])))
            result.append(item | {"objection": verdict["objection"], "verdict": verdict["verdict"],
                                  "counterevidence": list(dict.fromkeys([*item.get("counterevidence", ()), *verdict["counterevidence"]]))})
        return result

    def _build_essay(self, study: Mapping[str, Any], config: StudyConfig, detail: str) -> str:
        say = _Say(config.language)
        study_id = study["id"]
        words, levels = next((words, levels) for key, words, _, levels in SECTIONS if key == detail)
        share = quality.share(len(self.propositions(study_id)))
        low, high = (round(n * share / 10) * 10 for n in words)
        approved = self.approved(study_id)
        findings = [i for i in approved if i["kind"] == "finding" and (i["level"] in levels or not levels)]
        parts = [f"## {say('section')}: {text(config.language, f'cda.section.{detail}')}\n\n{text(config.language, f'cda.guide.{detail}', low=low, high=high)}"]
        overview = self.stage(study_id, "findings")
        parts.append(self._situation(study_id, say))
        if config.question.strip():
            parts.append(say.block("question", config.question.strip()))
        parts.append(say.block("macro", overview["macroproposition"] + "\n" + "; ".join(overview["topics"])))
        kinds = {"estrategias": ("argument",), "ideologia": ("attitude", "ideology", "link", "move")}.get(detail, ())
        judged = [i for kind in kinds for i in approved if i["kind"] == kind]
        used = [e for item in [*findings, *judged] for e in _passages(item)]
        if findings:
            parts.append(say.block("approved", "\n".join(map(_entry, findings))))
        if judged:
            parts.append(say.block("ideology", "\n".join(map(_entry, judged))))
        # What the examination does not judge: the order of the text and the names given to its beliefs.
        title, whole, keys = {"planteamiento": ("order", overview, ("derivation", "positions")),
                              "ideologia": ("schema", self.stage(study_id, "ideology"), ("schema", "not_ideologies", "no_ideology"))}.get(detail, ("", {}, ()))
        if rest := {k: whole[k] for k in keys if whole.get(k)}:
            used += quality.evidence_of(rest)
            parts.append(say.block(title, json.dumps(rest, ensure_ascii=False)))
        if detail == "cierre":
            silences = [i for i in approved if i["kind"] == "silence"]
            parts.append(say.block("silences", "\n".join(
                f"- {s['statement']} ({s['basis']}). {s['consequence']} — {self._hits_text(s, config.language)}. {s['objection']}" for s in silences)))
            unexpected = self.stage(study_id, "silences")["unexpected"]
            used += [e for u in unexpected for e in u["evidence"]]
            parts.append(say.block("unexpected", "\n".join(f"- {u['observation']} {u['why']} [{', '.join(u['evidence'])}]" for u in unexpected)))
        if detail != "planteamiento":
            written = "\n\n".join(self.stage(study_id, f"essay:{k}")["text"] for k, *_ in SECTIONS if self.stage(study_id, f"essay:{k}"))
            parts.append(say.block("previous_sections", written))
        parts.append(say.block("tables", self.tables_text(study_id)))
        if len(set(used)) < 24:
            # The writer always has passages to choose from: the most central ones, spread over the text.
            propositions = self.propositions(study_id)
            for salience in (3, 2, 1):
                level = [p["id"] for p in propositions if p["salience"] == salience and p["id"] not in used]
                missing = 24 - len(set(used))
                if missing > 0:
                    used += level[:: max(1, math.ceil(len(level) / missing))]
        parts.append(say.block("evidence", self._quotes(study_id, used)))
        return "\n\n".join(parts)

    def _build_hypothesis(self, study: Mapping[str, Any], config: StudyConfig, _: str) -> str:
        say = _Say(config.language)
        essay = "\n\n".join(self.stage(study["id"], f"essay:{k}")["text"] for k, *_ in SECTIONS)
        used = quality.citations(essay)
        return "\n\n".join([say.block("hypothesis", config.hypothesis.strip()), say.block("report", essay),
                            say.block("tables", self.tables_text(study["id"])),
                            say.block("evidence", self._quotes(study["id"], used))])

    # ----------------------------------------------------------------- #
    # Answers
    # ----------------------------------------------------------------- #

    def record(self, study_id: str, task_id: str, reader: Mapping[str, Any], outcome: str) -> None:
        """Who read, with which settings and program, when, and how each request ended: what a publication has to declare."""
        readers = self.stage(study_id, "readers")
        if readers is None:
            # A study that is already under way began before this was kept.
            readers = [] if task_id == "context" else [{"who": {}}]
        who = {**reader, "version": software_version()}
        entry: dict[str, Any] | None = next((r for r in readers if r["who"] == who), None)
        if entry is None:
            entry = {"who": who, "first": _now(), "accepted": 0, "returned": 0, "failed": 0}
            readers.append(entry)
        entry[outcome] += 1
        entry["last"] = _now()
        self.save_stage(study_id, "readers", readers)

    def _keep_instructions(self, study_id: str, kind: str, language: str) -> None:
        """What was followed: the program's own instruction (null) or the text that the researcher had written."""
        used = self.stage(study_id, "instructions") or {}
        for name in ("role", _family(kind)):
            body = self.instruction(name, language)[1]
            followed = None if body == instruction(language, name)[1] else body
            if followed not in used.setdefault(name, []):
                used[name].append(followed)
        self.save_stage(study_id, "instructions", used)

    def submit(self, study_id: str, task_id: str, result: object, *, reader: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Check an answer. The first weak answer comes back with its problems; the second is final."""
        study = self.study(study_id)
        config = StudyConfig.model_validate(study["config"])
        if task_id not in self.pending(study_id):
            raise LocalizedError("cda.unknown_task")
        kind, _, detail = task_id.partition(":")
        attempt = int(self.stage(study_id, f"attempt:{task_id}") or 0) + 1
        try:
            problems, final = getattr(self, f"_accept_{kind}")(study_id, config, detail, result, attempt)
        except ValidationError as error:
            detail_text = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:6])
            problems, final = [text(config.language, "cda.shape", detail=detail_text)], False
        if not final:
            self.save_stage(study_id, f"attempt:{task_id}", attempt)
        self.record(study_id, task_id, reader or {"mode": study["mode"]}, "accepted" if final else "returned")
        self._keep_instructions(study_id, kind, config.language)
        pending = self.pending(study_id)
        if not pending:
            self.set_status(study_id, "done")
        return {"accepted": final, "problems": problems, "attempt": attempt, "remaining": self.progress(study_id), "next": pending[:1]}

    def _positions(self, study_id: str) -> dict[str, float]:
        propositions = self.propositions(study_id)
        return {p["id"]: i / max(1, len(propositions)) for i, p in enumerate(propositions)}

    def _accept_context(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = ContextModel.model_validate(result).model_dump()
        power = payload["power"]
        problems = quality.check_power(power, language=config.language)
        if problems and attempt == 1:
            return problems, False
        known = quality.established(power)
        if not known:
            power["orientation"] = "unclear"
        power["provisional"] = bool(known) and all(g["basis"] == "background" for g in known)
        payload["problems"] = problems
        self.save_stage(study_id, "context", payload)
        return problems, True

    def _accept_segment(self, study_id: str, config: StudyConfig, detail: str, result: object, attempt: int) -> tuple[list[str], bool]:
        ordinal = int(detail)
        coding = SegmentCoding.model_validate(result)
        annotated, first, last, row = self._segment(study_id, ordinal)
        stored = [p for p in self.propositions(study_id, rejected=True) if p["segment"] == ordinal]
        accepted, failed, lost = _verify(annotated, first, last, coding.propositions)
        taken = {(p["start"], p["end"]) for p in stored}
        fresh = [p for p in accepted if (p["start"], p["end"]) not in taken]
        with self.db:
            for number, payload in enumerate(fresh, len(stored) + 1):
                payload |= {"id": f"P{ordinal + 1}.{number}", "segment": ordinal, "revision_id": annotated.revision_id, "document": annotated.name}
                self.db.execute(
                    "INSERT INTO cda_propositions VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (study_id, ordinal * 1000 + number, ordinal, annotated.revision_id, payload["start"], payload["end"],
                     json.dumps(payload, ensure_ascii=False), None, None, _now()))
        problems = [text(config.language, "cda.bad_quote", n=n, quote=" ".join(quote.split()[:18])) for n, quote in failed]
        gap = _gap(annotated, first, last, [*stored, *fresh])
        if gap and attempt == 1:
            problems.append(text(config.language, "cda.uncovered", start=annotated.render(gap[0], min(gap[0] + 10, gap[1])),
                                 end=annotated.render(max(gap[0], gap[1] - 8), gap[1])))
        final = not problems or attempt >= 2
        if problems and not final:
            problems.append(text(config.language, "cda.resend_only"))
        payload = {"tokens": [first, last], "macro": coding.macro or row.get("macro", ""), "function": coding.function or row.get("function", ""),
                   "unverified": row.get("unverified", 0) + (len(failed) if final else 0),
                   "devices_dropped": row.get("devices_dropped", 0) + lost["devices"],
                   "triggers_dropped": row.get("triggers_dropped", 0) + lost["triggers"]}
        with self.db:
            self.db.execute("UPDATE cda_segments SET status=?,payload_json=? WHERE study_id=? AND ordinal=?",
                            ("done" if final else "repair", json.dumps(payload, ensure_ascii=False), study_id, ordinal))
        return problems, final

    def _accept_recode(self, study_id: str, config: StudyConfig, detail: str, result: object, attempt: int) -> tuple[list[str], bool]:
        coding = SegmentCoding.model_validate(result)
        annotated, first, last, _ = self._segment(study_id, int(detail))
        accepted, _, _ = _verify(annotated, first, last, coding.propositions)
        self.save_stage(study_id, f"recode:{detail}", [
            {k: p[k] for k in ("start", "end", "voice", "act", "category", "square", "actors", "devices", "implicit", "topos")} for p in accepted])
        return [], True

    def _accept_consolidation(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = Consolidation.model_validate(result).model_dump()
        invalid = [q for a in payload["actors"] for q in a["queries"] if not is_query(q)]
        problems = [text(config.language, "cda.bad_queries", items=", ".join(invalid))] if invalid else []
        if problems and attempt == 1:
            return problems, False
        self.save_stage(study_id, "consolidation", payload)
        return problems, True

    def _accept_findings(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = Findings.model_validate(result).model_dump()
        positions = self._positions(study_id)
        actors = {name for group in self.stage(study_id, "consolidation")["actors"] for name in (group["label"], *group["members"])}
        problems = [*quality.check_derivation(payload["derivation"], positions=positions, language=config.language),
                    *quality.check_findings(payload["findings"], positions=positions, actors=actors, language=config.language)]
        if problems and attempt == 1:
            return problems, False
        for item in [*payload["derivation"], *payload["positions"], *payload["findings"]]:
            _keep_known(item, positions)
        payload["findings"] = [f for f in payload["findings"] if len(f["evidence"]) >= 2]
        payload["problems"] = problems
        self.save_stage(study_id, "findings", payload)
        return problems, True

    def _accept_ideology(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = IdeologyModel.model_validate(result).model_dump(by_alias=True)
        positions = self._positions(study_id)
        own = [p for p in self.propositions(study_id) if p["voice"] in OWN_VOICES]
        problems = quality.check_ideology(payload, positions=positions, own=own, language=config.language)
        if problems and attempt == 1:
            return problems, False
        for item in [x for value in payload.values() if isinstance(value, list) for x in value]:
            _keep_known(item, positions)
        if not quality.established(self.stage(study_id, "context").get("power", {"groups": ()})):
            for item in [*payload["attitudes"], *payload["arguments"]]:
                item["orientation"] = "unclear"
        for item in payload["ideologies"]:
            if item["strength"] == "central" and len(item["evidence"]) < 4:
                item["strength"] = "secondary" if len(item["evidence"]) >= 2 else "underdetermined"
        payload["problems"] = problems
        self.save_stage(study_id, "ideology", payload)
        return problems, True

    def _accept_silences(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = Silences.model_validate(result).model_dump()
        invalid = [q for s in payload["silences"] for q in s["queries"] if not is_query(q)]
        if invalid and attempt == 1:
            return [text(config.language, "cda.bad_queries", items=", ".join(invalid))], False
        texts = list(self._texts(self.study(study_id)).values())
        positions = self._positions(study_id)
        for silence in payload["silences"]:
            silence["hits"] = [{"query": q, "count": sum(1 for t in texts for _ in compile_query(q).find(t.tokens, t.sentences, t.index))}
                               for q in silence["queries"] if is_query(q)]
        for item in payload["unexpected"]:
            _keep_known(item, positions)
        self.save_stage(study_id, "silences", payload)
        return [], True

    def _accept_challenge(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = Challenge.model_validate(result).model_dump()
        known = [item["id"] for item in self.items(study_id)]
        payload["verdicts"] = [v for v in payload["verdicts"] if v["id"] in known]
        missing = [i for i in known if i not in {v["id"] for v in payload["verdicts"]}]
        if missing and attempt == 1:
            return [text(config.language, "cda.missing_verdicts", items=", ".join(missing))], False
        positions = self._positions(study_id)
        for verdict in payload["verdicts"]:
            _keep_known(verdict, positions)
        self.save_stage(study_id, "challenge", payload)
        return [], True

    def _accept_essay(self, study_id: str, config: StudyConfig, detail: str, result: object, attempt: int) -> tuple[list[str], bool]:
        section = Section.model_validate(result)
        body = section.text.strip()
        manipulation = section.manipulation.model_dump() if section.manipulation and quality.names_manipulation(body, config.language) else None
        propositions = self.propositions(study_id)
        (low, _), minimum_citations = next((words, c) for key, words, c, _ in SECTIONS if key == detail)
        minimum_words = round(low * quality.share(len(propositions)) * _ENOUGH)
        available = min(minimum_citations, len(propositions), max(1, len(propositions) // 6))
        numbers = quality.allowed_numbers(
            self.tables_text(study_id), json.dumps(self.stage(study_id, "context"), ensure_ascii=False),
            " ".join(p["quote"] for p in propositions), config.context_notes, config.question)
        known = {p["id"] for p in propositions}
        problems = quality.check_section(body, known=known, numbers=numbers, minimum_words=minimum_words, minimum_citations=available, language=config.language)
        problems += quality.check_manipulation(body, manipulation, known=known, language=config.language)
        # A stronger second draft replaces the first; the remaining defects are published with it.
        if problems and attempt == 1:
            return problems, False
        self.save_stage(study_id, f"essay:{detail}", {"text": body, "problems": problems, "manipulation": manipulation})
        return problems, True

    def _accept_hypothesis(self, study_id: str, config: StudyConfig, _: str, result: object, attempt: int) -> tuple[list[str], bool]:
        payload = HypothesisTest.model_validate(result).model_dump()
        _keep_known(payload, self._positions(study_id))
        self.save_stage(study_id, "hypothesis", payload)
        return [], True

    def fail_segment(self, study_id: str, ordinal: int, reason: str, detail: str) -> None:
        """Give up on one segment after repeated errors; the report says that it was not read, and why."""
        failure = json.dumps({"reason": reason, "detail": detail[:400]}, ensure_ascii=False)
        with self.db:
            self.db.execute("UPDATE cda_segments SET status='failed',payload_json=json_set(payload_json,'$.failure',json(?)) WHERE study_id=? AND ordinal=?",
                            (failure, study_id, ordinal))

    def consistency(self, study_id: str) -> dict[str, Any] | None:
        study = self.study(study_id)
        config = StudyConfig.model_validate(study["config"])
        propositions = self.propositions(study_id, rejected=True)
        pairs = []
        for ordinal in self._twice(self.segments(study_id), config):
            second = self.stage(study_id, f"recode:{ordinal}")
            if second is not None:
                pairs.append(([p | p.get("original", {}) for p in propositions if p["segment"] == ordinal], second))
        return coding_consistency(pairs) if pairs else None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _Say:
    def __init__(self, language: str) -> None:
        self.language = language

    def __call__(self, key: str) -> str:
        return text(self.language, f"cda.h.{key}")

    def block(self, key: str, body: str) -> str:
        return f"## {self(key)}\n\n{body}"


def _family(kind: str) -> str:
    """The instruction that a kind of task follows: both codings share one."""
    return "coding" if kind in {"segment", "recode"} else kind


def _ordinal(pid: str) -> int:
    segment, _, number = pid.removeprefix("P").partition(".")
    if not segment.isdigit() or not number.isdigit():
        raise LocalizedError("cda.unknown_proposition")
    return (int(segment) - 1) * 1000 + int(number)


def _unlabelled(label: str, revised: str) -> str:
    """The corrected wording without the label it was shown with, which the answer tends to repeat."""
    names = "|".join(map(re.escape, (label, label.partition(" (")[0])))
    return re.sub(rf"^\W*(?:{names})\W*?: *", "", revised, flags=re.IGNORECASE) if label else revised


def _entry(item: Mapping[str, Any]) -> str:
    detail = "".join(f"\n   {k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" for k in DETAIL if (v := item.get(k)))
    return f"{item['id']}. {item['statement']} [{', '.join(item.get('evidence', ()))}]{detail}"


def _passages(item: Mapping[str, Any]) -> list[str]:
    """What the writer and the examiner need to see of an item: its evidence, what is against it and the other form."""
    return [*item.get("evidence", ()), *item.get("counterevidence", ()), *quality.citations(item.get("relation", ""))]


def _keep_known(item: dict[str, Any], positions: Mapping[str, float]) -> None:
    for field in ("evidence", "counterevidence"):
        if isinstance(item.get(field), list):
            item[field] = [e for e in dict.fromkeys(item[field]) if e in positions]


def _within(annotated: AnnotatedText, first: int, characters: int) -> int:
    """Last token that keeps a passage under a number of characters, at a sentence end."""
    limit = annotated.tokens[first].start + characters
    end = first
    for low, high in annotated.sentences:
        if low >= first and (annotated.tokens[high - 1].end <= limit or end == first):
            end = high
    return end


def _paragraph_ranges(annotated: AnnotatedText) -> list[tuple[int, int]]:
    ranges = []
    index = 0
    tokens = annotated.tokens
    for _, end in annotated.paragraphs:
        first = index
        while index < len(tokens) and tokens[index].start < end:
            index += 1
        if index > first:
            ranges.append((first, index))
    if index < len(tokens):
        ranges.append((index, len(tokens)))
    return ranges


def _split(annotated: AnnotatedText, size: int) -> list[tuple[int, int]]:
    """Token ranges of about ``size`` characters, cut between paragraphs, else between sentences."""
    tokens = annotated.tokens
    if not any(t.is_word for t in tokens):
        return []
    units: list[tuple[int, int]] = []
    for first, last in _paragraph_ranges(annotated):
        if tokens[last - 1].end - tokens[first].start <= size:
            units.append((first, last))
            continue
        units += [(max(low, first), min(high, last)) for low, high in annotated.sentences if low < last and high > first]
    segments: list[tuple[int, int]] = []
    for first, last in units:
        if segments and tokens[last - 1].end - tokens[segments[-1][0]].start <= size:
            segments[-1] = (segments[-1][0], last)
        else:
            segments.append((first, last))
    if len(segments) > 1:
        # A short tail is read together with what precedes it.
        low, high = segments[-1]
        if tokens[high - 1].end - tokens[low].start < size * 0.25:
            segments[-2:] = [(segments[-2][0], high)]
    return segments


def _paragraphs(annotated: AnnotatedText, first: int, last: int) -> str:
    return "\n\n".join(annotated.render(max(low, first), min(high, last))
                       for low, high in _paragraph_ranges(annotated) if low < last and high > first)


_HINT_LAYERS = ("agency", "presupposition", "disclaimer", "modality", "intensification", "evidentiality", "mitigation", "metaphor")
_HINT_SKIP = {"passive", "nominalization", "possibility", "permission"}


def _hints(annotated: AnnotatedText, first: int, last: int, language: str) -> str:
    groups: dict[tuple[str, str], list[str]] = {}
    for mark in discourse_marks(annotated):
        if mark.first < first or mark.last > last or mark.layer not in _HINT_LAYERS or mark.type in _HINT_SKIP:
            continue
        low, high = mark.first, mark.last
        if mark.layer == "agency":
            # A bare verb says little: show it with the words around it.
            low, high = max(first, low - 2), min(last, high + 3)
        form = annotated.render(low, high)
        found = groups.setdefault((mark.layer, mark.type), [])
        if form not in found and len(found) < 8:
            found.append(form)
    names, kinds = labels(language, "layers"), labels(language, "marks")
    return "\n".join(f"- {names[layer]}, {kinds.get(kind, kind)}: {'; '.join(forms)}"
                     for (layer, kind), forms in sorted(groups.items(), key=lambda x: _HINT_LAYERS.index(x[0][0])))


def _verify(annotated: AnnotatedText, first: int, last: int, propositions: Sequence[Proposition]
            ) -> tuple[list[dict[str, Any]], list[tuple[int, str]], Counter[str]]:
    """Keep what is literally in the segment; report failed quotations and count what each proposition lost."""
    accepted: list[dict[str, Any]] = []
    failed: list[tuple[int, str]] = []
    lost: Counter[str] = Counter()
    reached = first
    segment_text = _stream(annotated, first, last)[0]
    for number, item in enumerate(propositions, 1):
        found = locate(annotated, first, last, item.quote, reached)
        if found is None:
            failed.append((number, item.quote))
            continue
        reached = max(reached, found[0])
        payload = item.model_dump()
        lost.update({kind: len(items) for kind, items in _unfounded(payload, segment_text).items()})
        start, end = annotated.tokens[found[0]].start, annotated.tokens[found[1] - 1].end
        accepted.append(payload | {"quote": annotated.render(*found), "start": start, "end": end, "location": annotated.location(start)})
    accepted.sort(key=lambda p: p["start"])
    return accepted, failed, lost


def _unfounded(payload: dict[str, Any], segment_text: str) -> dict[str, list[str]]:
    """Take out of a coding what the segment does not carry: devices without their words or function, triggers, half-built arguments."""
    def literal(words: str) -> bool:
        needle = "".join(c for c in words.casefold() if c.isalnum())
        return bool(needle) and needle in segment_text

    devices = [d for d in payload["devices"] if d["code"] and d["function"] and literal(d["form"])]
    triggers = [i for i in payload["implicit"] if i["trigger"] and not literal(i["trigger"])]
    topos = payload["topos"]
    broken = topos and not (topos["name"] and topos["warrant"] and topos["conclusion"])
    lost = {"devices": [d["form"] or d["code"] for d in payload["devices"] if d not in devices], "triggers": [i["trigger"] for i in triggers],
            "topos": [topos["name"] or topos["data"]] if broken else []}
    payload["devices"] = devices
    for item in triggers:
        item["trigger"] = ""
    if broken:
        payload["topos"] = None
    return lost


def _gap(annotated: AnnotatedText, first: int, last: int, propositions: Sequence[Mapping[str, Any]]) -> tuple[int, int] | None:
    """A third or more of the segment, in one stretch, without a single proposition."""
    tokens = annotated.tokens
    if tokens[last - 1].end - tokens[first].start < 1_500:
        return None
    marks = sorted({first, last, *(i for i in range(first, last) for p in propositions if p["start"] <= tokens[i].start < p["end"])})
    low, high = max(pairwise(marks), key=lambda pair: pair[1] - pair[0], default=(first, first))
    return (low, high) if high - low > (last - first) / 3 else None


def _line(p: Mapping[str, Any]) -> str:
    actors = ", ".join(f"{a['name']}:{a['side']}:{a['role']}:{a['evaluation']:+d}" for a in p["actors"][:5])
    pieces = [f"{p['id']} {p['location']} [{p['voice']}|{p['act']}|{p['category']}|{p['square']}|{p['salience']}] {p['proposition']}",
              f"{{{actors}}}" if actors else "", f"#{p['issue']}: {p['stance']}" if p["issue"] else "",
              *(f"~{i['content']} (←{i['trigger']})" for i in p["implicit"][:2]),
              *(f"*{d['code']} «{d['form']}»" for d in p["devices"][:3]),
              f"@{p['topos']['name']}: {p['topos']['warrant']}" if p.get("topos") else ""]
    return " ".join(piece for piece in pieces if piece)
