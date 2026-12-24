"""What the web pages and the MCP tools share: finding documents and running the lab."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..cda.engine import StudyEngine
from ..cda.screening import Screenings
from ..errors import ProjectError
from ..linguistics import corpus_lab
from ..linguistics import outcomes as outcome_lab
from ..linguistics.annotate import AnnotatedText, annotate_revision
from ..linguistics.grammar import LAYERS, actor_roles, discourse_marks, grammar_profile
from ..linguistics.markers import markers
from ..locales import LocalizedError, labels, resolve, text
from ..versioning import software_version

if TYPE_CHECKING:
    from ..project import Project

_LOG = logging.getLogger(__name__)

DETAILS = ("author", "date", "genre", "group", "source", "language")


class Workspace:
    """``only`` limits everything to some revisions, for example those attached to a conversation."""

    def __init__(self, project: Project, only: Collection[str] | None = None) -> None:
        self.project = project
        self.only = only
        self.engine = StudyEngine(project)
        self.screenings = Screenings(project)

    # Documents ----------------------------------------------------------- #

    def documents(self) -> list[dict[str, Any]]:
        """Latest revision of every document, with a short identifier people can type."""
        rows = self.project.db.execute(
            "SELECT d.id AS document_id,d.display_name AS name,d.created_at,r.id AS revision_id,r.mime_type,r.extraction_status "
            "FROM documents d JOIN document_revisions r ON r.id=(SELECT c.id FROM document_revisions c WHERE c.document_id=d.id "
            "ORDER BY c.created_at DESC,c.id DESC LIMIT 1) ORDER BY d.display_name COLLATE NOCASE,d.id").fetchall()
        if self.only is not None:
            rows = self.project.db.execute(
                "SELECT d.id AS document_id,d.display_name AS name,d.created_at,r.id AS revision_id,r.mime_type,r.extraction_status "
                "FROM documents d JOIN document_revisions r ON r.document_id=d.id "
                "WHERE r.id IN (SELECT value FROM json_each(?)) ORDER BY d.display_name COLLATE NOCASE,d.id",
                (json.dumps(sorted(self.only)),)).fetchall()
        details: dict[str, dict[str, Any]] = {}
        for row in self.project.db.execute("SELECT document_id,key,value_json FROM document_metadata"):
            details.setdefault(row["document_id"], {})[row["key"]] = json.loads(row["value_json"])
        homes: dict[str, list[str]] = {}
        for row in self.project.db.execute(
                "SELECT m.document_id,p.name FROM research_project_documents m JOIN research_projects p ON p.id=m.project_id "
                "ORDER BY p.created_at,p.id"):
            homes.setdefault(row["document_id"], []).append(row["name"])
        annotated = {row["revision_id"]: row["signature"] for row in
                     self.project.db.execute("SELECT revision_id,signature FROM linguistic_annotations")}
        result = []
        for row in rows:
            known = details.get(row["document_id"], {})
            signature = str(annotated.get(row["revision_id"], "")).split(":")
            result.append({**dict(row), "id": row["document_id"][-6:], "details": {k: known[k] for k in DETAILS if known.get(k)},
                           "language": signature[1] if len(signature) > 1 else known.get("language"),
                           "projects": homes.get(row["document_id"], [])})
        return result

    def resolve(self, references: Sequence[str] | None) -> list[str]:
        """Revision ids from identifiers or names; without references, every document."""
        documents = self.documents()
        if not documents:
            raise LocalizedError("workspace.empty")
        if not references:
            return [d["revision_id"] for d in documents]
        found: list[str] = []
        for reference in references:
            wanted = str(reference).strip()
            exact = [d for d in documents if wanted in (d["id"], d["document_id"], d["revision_id"])] or [
                d for d in documents if d["name"].casefold() == wanted.casefold()]
            matches = exact or [d for d in documents if wanted and wanted.casefold() in d["name"].casefold()]
            if not matches:
                raise LocalizedError("workspace.unknown_document", name=wanted[:80])
            if len(matches) > 1:
                raise LocalizedError("workspace.ambiguous", name=wanted[:80],
                                     items=", ".join(f"{d['name']} ({d['id']})" for d in matches[:6]))
            found.append(matches[0]["revision_id"])
        return list(dict.fromkeys(found))

    def texts(self, references: Sequence[str] | None) -> list[AnnotatedText]:
        return [annotate_revision(self.project, rid) for rid in self.resolve(references)]

    def groups(self, groups: Mapping[str, Sequence[str]]) -> dict[str, list[AnnotatedText]]:
        if not groups or any(not str(name).strip() or not members for name, members in groups.items()):
            raise LocalizedError("workspace.groups")
        return {str(name).strip(): self.texts(members) for name, members in groups.items()}

    def dates(self) -> dict[str, tuple[int, int, int]]:
        """When each text was published, for those whose details say it."""
        return {d["revision_id"]: found for d in self.documents() if (found := corpus_lab.when(d["details"].get("date", "")))}

    def studies(self) -> list[dict[str, Any]]:
        return [s for s in self.engine.studies() if self.only is None or set(s["revision_ids"]) <= set(self.only)]

    def study_id(self, reference: str) -> str:
        wanted = reference.strip().casefold()
        for study in self.studies():
            if wanted == study["id"] or wanted == study["title"].casefold() or (len(wanted) >= 6 and study["id"].startswith(wanted)):
                return study["id"]
        raise LocalizedError("workspace.unknown_study", name=reference[:80])

    # Reading ------------------------------------------------------------- #

    def reading(self, reference: str, layers: Sequence[str] | None = None) -> dict[str, Any]:
        """The text as tokens in paragraphs, with the marks found in each layer."""
        annotated = self.texts([reference])[0]
        tokens = annotated.tokens
        paragraphs = []
        index = 0
        for _, end in annotated.paragraphs:
            words = []
            place = annotated.page_label(tokens[index].start) if index < len(tokens) else None
            first = index
            while index < len(tokens) and tokens[index].start < end:
                token = tokens[index]
                spaced = index > first and annotated.render(index - 1, index + 1) != annotated.render(index - 1, index) + annotated.render(index, index + 1)
                words.append([token.text, int(spaced), token.lemma if token.is_word else "", token.pos, token.start])
                index += 1
            if words:
                paragraphs.append({"first": first, "page": place, "tokens": words})
        marks = [[m.first, m.last, m.layer, m.type, m.strength] for m in discourse_marks(annotated, layers)]
        return {"name": annotated.name, "revision_id": annotated.revision_id, "language": annotated.language,
                "parsed": annotated.parsed, "paragraphs": paragraphs, "marks": marks, "layers": list(LAYERS)}

    # Laboratory ---------------------------------------------------------- #

    def lab(self, tool: str, documents: Sequence[str] | None = None, **options: Any) -> dict[str, Any]:
        """Run one analysis. The caller chooses the texts; everything else has a default."""
        runner = getattr(self, f"_lab_{tool}", None)
        if runner is None:
            raise LocalizedError("workspace.unknown_tool")
        try:
            return runner(documents, **options)
        except ProjectError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError, IndexError) as error:
            _LOG.info("tool %s refused its options", tool, exc_info=True)
            raise LocalizedError("workspace.parameters", detail=", ".join(re.findall(r"'(\w+)'", str(error))[:1]) or tool) from None

    def _lab_describe(self, documents):
        return corpus_lab.describe(self.texts(documents))

    def _lab_frequency(self, documents, **options):
        return corpus_lab.frequency(self.texts(documents), **options)

    def _lab_ngrams(self, documents, **options):
        return corpus_lab.ngrams(self.texts(documents), **options)

    def _lab_keyness(self, documents, reference=None, **options):
        return corpus_lab.keyness(self.texts(documents), self.texts(reference) if reference else None, **options)

    def _lab_concordance(self, documents, **options):
        return corpus_lab.concordance(self.texts(documents), **options)

    def _lab_collocations(self, documents, **options):
        return corpus_lab.collocations(self.texts(documents), **options)

    def _lab_sketch(self, documents, **options):
        return corpus_lab.word_sketch(self.texts(documents), **options)

    def _lab_distribution(self, documents, **options):
        return corpus_lab.distribution(self.texts(documents), **options, dates=self.dates())

    def _lab_grammar(self, documents):
        return grammar_profile(self.texts(documents))

    def _lab_marks(self, documents, layer, limit=60):
        """Every occurrence of one discourse layer, with the sentence it belongs to."""
        rows = []
        counts: dict[str, int] = {}
        texts = self.texts(documents)
        for annotated in texts:
            for mark in discourse_marks(annotated, [layer] if layer in LAYERS else None):
                if mark.layer != layer:
                    continue
                counts[mark.type] = counts.get(mark.type, 0) + 1
                if len(rows) < limit:
                    token = annotated.tokens[mark.first]
                    rows.append({"document": annotated.name, "revision_id": annotated.revision_id, "type": mark.type,
                                 "form": annotated.render(mark.first, mark.last), "location": annotated.location(token.start),
                                 "start": mark.start, "end": mark.end,
                                 "sentence": annotated.sentence_text(token.sentence), "candidate": mark.strength == "candidate"})
        return {"layer": layer, "counts": dict(sorted(counts.items(), key=lambda x: -x[1])), "rows": rows,
                "total": sum(counts.values()), "tokens": sum(len(t.words) for t in texts)}

    def _lab_actors(self, documents, actors=None, limit=30):
        texts = self.texts(documents)
        if not all(t.parsed for t in texts):
            raise LocalizedError("lab.needs_parser")
        return {"rows": actor_roles(texts, actors or None)[:limit]}

    def _lab_markers(self, documents, reference=None, focus=None, quotations=False):
        return markers(self.texts(documents), self.texts(reference) if reference else (), [str(f) for f in focus or () if str(f).strip()],
                       quotations=bool(quotations))

    def _in_time(self, found: dict[str, Any], groups: Mapping[str, Sequence[AnnotatedText]]) -> dict[str, Any]:
        """With a warning when the groups are periods: texts of nearby dates are not independent of each other."""
        if corpus_lab.consecutive(groups, self.dates()):
            found.setdefault("warnings", []).append("periods")
        return found

    def _lab_compare(self, documents, groups, query):
        found = self.groups(groups)
        return self._in_time(corpus_lab.compare_query(found, query, self.dates()), found)

    def _lab_features(self, documents, groups=None):
        found = self.groups(groups) if groups else {"": self.texts(documents)}
        return self._in_time(corpus_lab.feature_table(found), found)

    def _lab_choose(self, documents, reference=None, by="", language=None, **draws):
        """Texts to read closely, with the sentence that says how they were chosen."""
        details = {d["revision_id"]: d["details"] for d in self.documents()}
        strata = {revision: _stratum(details[revision], by) for revision in self.resolve(documents)} if by else {}
        if by and not any(strata.values()):
            raise LocalizedError("choose.no_detail")
        points: dict[str, list[float]] = {}
        for row in self.screenings.all():
            if row["status"] == "complete" and row["maximum"]:
                points.setdefault(row["revision_id"], []).append(row["score"] / row["maximum"])
        found = corpus_lab.choose(self.texts(documents), self.texts(reference) if reference else None, strata=strata,
                                  scores={revision: sum(p) / len(p) for revision, p in points.items()}, **draws)
        return found | {"by": by, "sentence": _how_chosen(found, by, len(reference or ()), resolve(language))}

    def _lab_stylometry(self, documents, **options):
        return corpus_lab.stylometry(self.texts(documents), **options)

    def _lab_agreement(self, documents, units, level="nominal"):
        return corpus_lab.agreement(units, level)

    def _lab_two_by_two(self, documents, a, b, c, d):
        return outcome_lab.two_by_two(a, b, c, d)

    def _lab_cutoff(self, documents, scores, outcomes):
        return outcome_lab.cutoff(scores, outcomes)

    def _lab_outcome(self, documents, positive, features, minimum_words=100):
        """Texts judged beforehand as having the outcome against the rest of the selection."""
        chosen = set(self.resolve(positive))
        texts = self.texts([*(documents or ()), *positive] if documents else None)
        found = outcome_lab.outcome_model(texts, [int(t.revision_id in chosen) for t in texts], features, minimum_words)
        if self._same_origin({row["revision_id"] for row in found["rows"]}):
            found["warnings"].append("same_origin")
        return found

    def _same_origin(self, revisions: Collection[str]) -> bool:
        """Several texts by one author or from one source: they resemble each other and count for less than they seem."""
        known = [d["details"] for d in self.documents() if d["revision_id"] in revisions]
        return any(n > 1 for key in ("author", "source") for value, n in Counter(d.get(key, "").casefold() for d in known).items() if value)

    def _lab_first_occurrence(self, documents, query, groups=None, axis="words"):
        found = self.groups(groups) if groups else {"": self.texts(documents)}
        return self._in_time(outcome_lab.first_occurrence(found, query, axis), found)

    def _lab_survival(self, documents, times, events, groups):
        return outcome_lab.survival(times, events, groups)


def _stratum(details: Mapping[str, str], by: str) -> str:
    """The part of the corpus a text belongs to: its year, its month or one of its details."""
    if by not in ("year", "month"):
        return details.get(by, "")
    year, month, _ = corpus_lab.when(details.get("date", "")) or (0, 0, 0)
    return f"{year}-{month:02}" if by == "month" and month else str(year or "")


def _how_chosen(found: Mapping[str, Any], by: str, reference: int, language: str) -> str:
    """How many texts, by which rules and with which seed, ready for the methods section."""
    parts = [text(language, "choose.lot_by" if by and name == "lot" else f"choose.{name}", n=n, by=labels(language, "strata").get(by, by))
             for name, n in found["draws"].items()]
    said = [text(language, "choose.sentence", chosen=len(found["rows"]), texts=found["texts"], parts="; ".join(parts))]
    if sum(found["draws"].values()) > len(found["rows"]):
        said.append(text(language, "choose.twice"))
    if found["keywords"]:
        said.append(text(language, "choose.reference", n=reference) if reference else text(language, "choose.general"))
    return " ".join([*said, text(language, "choose.seed", seed=found["seed"], version=software_version())])
