"""HTTP routes of the studio: documents, laboratory, studies, instructions and sources."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, ValidationError

from ..cda import sources
from ..cda.engine import SECTIONS, SYNTHESIS, StudyConfig
from ..cda.report import FORMATS, build, html_blocks, html_inline, readers, render
from ..cda.screening import CANDIDATES, CONTEXTUAL, ITEMS, STUDY, VERSION
from ..errors import ProjectError
from ..linguistics.annotate import installed_languages
from ..locales import LocalizedError, text
from .language import request_language
from .runs import StudyRuns
from .service import DETAILS, Workspace

Reference = Annotated[str, Field(min_length=1, max_length=300)]


class LabRequest(BaseModel):
    documents: list[Reference] | None = Field(default=None, max_length=2_000)
    options: dict[str, Any] = Field(default_factory=dict)


class StudyRequest(StudyConfig):
    title: str = Field(default="", max_length=200)
    documents: list[Reference] = Field(min_length=1, max_length=500)
    reference: list[Reference] = Field(default_factory=list, max_length=500)


class NewStudy(StudyRequest):
    mode: Literal["api", "host"] = "api"
    egress_acknowledged: bool = False


class RunRequest(BaseModel):
    preset: str = ""
    egress_acknowledged: bool = False


class PropositionReview(BaseModel):
    review: Literal["accepted", "edited", "rejected"] | None = None
    note: str | None = Field(default=None, max_length=2_000)
    changes: dict[str, Any] | None = None


class NewScreenings(BaseModel):
    documents: list[Reference] = Field(min_length=1, max_length=200)
    mode: Literal["person", "api"] = "person"
    rater: str = Field(default="", max_length=80)
    language: str = Field(default="", max_length=20)
    preset: str = ""
    egress_acknowledged: bool = False
    blind: bool = False


class ScreeningAnswers(BaseModel):
    answers: list[dict[str, Any]] = Field(max_length=40)
    relations: list[dict[str, Any]] = Field(default=[], max_length=40)


class Verdict(BaseModel):
    worth: bool | None = None


class InstructionText(BaseModel):
    content: str = Field(max_length=20_000)


def register_studio(api: APIRouter, project_root: Callable[[], Path], runs: StudyRuns) -> None:
    @contextmanager
    def opened(request: Request, *, status: int = 422) -> Iterator[Workspace]:
        from ..project import Project

        language = request_language(request)
        try:
            project = Project.open(project_root())
            try:
                yield Workspace(project)
            finally:
                project.close()
        except LocalizedError as error:
            missing = error.key in {"cda.unknown_study", "workspace.unknown_study", "cda.unknown_proposition", "screening.unknown"}
            raise HTTPException(404 if missing else status, error.localized(language)) from None
        except ValidationError as error:
            detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:4])
            raise HTTPException(422, text(language, "workspace.parameters", detail=detail)) from None
        except ProjectError as error:
            raise HTTPException(status, str(error)) from None

    def shown(w: Workspace, study_id: str) -> dict[str, Any]:
        study = w.engine.study(study_id)
        running = runs.active(project_root(), study_id)
        if study["status"] == "running" and not running:
            study["status"] = "paused"  # the server restarted while it was reading
        elif running:
            study["status"] = "running"
        return study | {"progress": w.engine.progress(study_id)}

    def idle(w: Workspace, study_id: str) -> None:
        w.engine.study(study_id)
        if runs.active(project_root(), study_id):
            raise LocalizedError("workspace.running")

    # Workspace ------------------------------------------------------------ #

    @api.get("/studio/workspace")
    def workspace(request: Request) -> dict[str, Any]:
        with opened(request) as w:
            presets = [{"name": p["name"], "provider": p["provider_id"], "model": p["model"]} for p in w.project.chat_model_presets()]
            return {"documents": w.documents(), "studies": [shown(w, s["id"]) for s in w.engine.studies()],
                    "languages": installed_languages(), "presets": presets, "default_preset": w.project.default_chat_model_preset()}

    @api.put("/studio/documents/{document_id}/details")
    def document_details(request: Request, document_id: str, details: dict[str, str]) -> dict[str, str]:
        with opened(request) as w:
            clean = {k: " ".join(v.split())[:500] for k, v in details.items() if k in DETAILS}
            for key, value in clean.items():
                w.project.set_document_metadata(document_id, key, value)
            return clean

    @api.get("/studio/documents/{reference}/reading")
    def reading(request: Request, reference: str) -> dict[str, Any]:
        with opened(request, status=404) as w:
            return w.reading(reference)

    @api.post("/studio/lab/{tool}")
    def lab(request: Request, tool: str, body: LabRequest) -> dict[str, Any]:
        with opened(request) as w:
            return w.lab(tool, body.documents, **body.options)

    # Studies -------------------------------------------------------------- #

    def configured(w: Workspace, body: StudyRequest) -> tuple[list[str], StudyConfig]:
        config = StudyConfig.model_validate(body.model_dump(include=set(StudyConfig.model_fields)))
        config.reference_ids = w.resolve(body.reference) if body.reference else []
        return w.resolve(body.documents), config

    @api.post("/studio/studies/estimate")
    def estimate(request: Request, body: StudyRequest) -> dict[str, Any]:
        with opened(request) as w:
            return w.engine.estimate(*configured(w, body))

    @api.post("/studio/studies", status_code=201)
    def create_study(request: Request, body: NewStudy) -> dict[str, Any]:
        with opened(request) as w:
            preset = body.preset or w.project.default_chat_model_preset() or ""
            if body.mode == "api" and not preset:
                raise LocalizedError("run.no_model")
            if body.mode == "api" and not body.egress_acknowledged:
                raise LocalizedError("workspace.egress")
            revisions, config = configured(w, body)
            config.preset = preset if body.mode == "api" else ""
            study_id = w.engine.create(body.title or w.engine.document_name(revisions[0]), revisions, config, mode=body.mode)
            if body.mode == "api":
                runs.start(project_root(), study_id, preset)
            return shown(w, study_id)

    @api.get("/studio/studies/{study_id}")
    def study(request: Request, study_id: str) -> dict[str, Any]:
        with opened(request) as w:
            return shown(w, study_id)

    @api.post("/studio/studies/{study_id}/run")
    def run(request: Request, study_id: str, body: RunRequest) -> dict[str, Any]:
        with opened(request) as w:
            preset = body.preset or w.engine.study(study_id)["config"]["preset"] or w.project.default_chat_model_preset() or ""
            if not preset:
                raise LocalizedError("run.no_model")
            if not body.egress_acknowledged:
                raise LocalizedError("workspace.egress")
            runs.start(project_root(), study_id, preset)
            return shown(w, study_id)

    @api.post("/studio/studies/{study_id}/pause")
    def pause(request: Request, study_id: str) -> dict[str, Any]:
        with opened(request) as w:
            w.engine.study(study_id)
            runs.stop(project_root(), study_id)
            return shown(w, study_id)

    @api.post("/studio/studies/{study_id}/reopen/{stage}")
    def reopen(request: Request, study_id: str, stage: str) -> dict[str, Any]:
        with opened(request) as w:
            idle(w, study_id)
            if stage not in SYNTHESIS and not stage.startswith("essay:"):
                raise LocalizedError("cda.unknown_task")
            w.engine.reopen(study_id, stage)
            return shown(w, study_id)

    @api.delete("/studio/studies/{study_id}", status_code=204)
    def delete_study(request: Request, study_id: str) -> None:
        with opened(request) as w:
            idle(w, study_id)
            w.engine.delete(study_id)

    @api.get("/studio/studies/{study_id}/results")
    def results(request: Request, study_id: str) -> dict[str, Any]:
        """Everything known so far, so a study can be read while it advances."""
        with opened(request) as w:
            engine = w.engine
            info = shown(w, study_id)
            propositions = engine.propositions(study_id, rejected=True)
            places = {p["id"]: p["location"] for p in propositions}
            essay = []
            for key, *_ in SECTIONS:
                section = engine.stage(study_id, f"essay:{key}")
                if section:
                    paragraphs = [p for p in re.split(r"\n\s*\n", section["text"]) if p.strip()]
                    essay.append({"key": key, "problems": section["problems"], "manipulation": section.get("manipulation"), "html": "".join(
                        f"<h3>{html_inline(p.lstrip('# '), places)}</h3>" if p.startswith("#") else f"<p>{html_inline(p, places)}</p>"
                        for p in paragraphs)})
            done = engine.stage(study_id, "challenge")
            return {
                "study": info, "context": engine.stage(study_id, "context"), "segments": engine.segments(study_id),
                "propositions": propositions, "essay": essay, "findings": engine.stage(study_id, "findings"),
                "ideology": engine.stage(study_id, "ideology"), "silences": engine.stage(study_id, "silences"),
                "challenge": done, "approved": engine.approved(study_id) if done else [],
                "hypothesis": engine.stage(study_id, "hypothesis"), "tables": engine.tables(study_id) if propositions else None,
                "consistency": engine.consistency(study_id), "readers": readers(engine, study_id, request_language(request)),
            }

    @api.get("/studio/studies/{study_id}/report")
    def report_preview(request: Request, study_id: str) -> dict[str, str]:
        with opened(request) as w:
            document = build(w.engine, study_id)
            return {"title": document.title, "language": document.language, "html": html_blocks(document)}

    @api.get("/studio/studies/{study_id}/report.{fmt}")
    def report(request: Request, study_id: str, fmt: Literal["md", "html", "docx", "pdf"]) -> Response:
        with opened(request) as w:
            title = w.engine.study(study_id)["title"]
            name = re.sub(r"[^A-Za-z0-9]+", "-", title.encode("ascii", "ignore").decode()).strip("-") or "discourselens"
            return Response(render(w.engine, study_id, fmt), media_type=FORMATS[fmt], headers={
                "Content-Disposition": f'attachment; filename="{name[:80]}.{fmt}"', "X-Content-Type-Options": "nosniff"})

    @api.patch("/studio/studies/{study_id}/propositions/{proposition_id}")
    def review(request: Request, study_id: str, proposition_id: str, body: PropositionReview) -> dict[str, Any]:
        with opened(request) as w:
            return w.engine.update_proposition(study_id, proposition_id, by="page", changes=body.changes, review=body.review, note=body.note)

    # Screens -------------------------------------------------------------- #

    def current(row: dict[str, Any]) -> dict[str, Any]:
        if runs.active(project_root(), row["id"]):
            return row | {"status": "running"}
        return row | {"status": "draft"} if row["status"] == "running" else row

    def model(w: Workspace, preset: str, acknowledged: bool) -> str:
        chosen = preset or w.project.default_chat_model_preset() or ""
        if not chosen:
            raise LocalizedError("run.no_model")
        if not acknowledged:
            raise LocalizedError("workspace.egress")
        return chosen

    @api.get("/studio/screenings")
    def screenings(request: Request) -> dict[str, Any]:
        with opened(request) as w:
            rows = w.screenings.all()
            # With no screen of the present questionnaire yet, the checks are those of the earlier one, which cannot be mixed with it.
            version = VERSION if not rows or any(r["version"] == VERSION for r in rows) else max(r["version"] for r in rows)
            return {"rows": [current(r) for r in rows], "items": ITEMS, "trial": CANDIDATES, "contextual": sorted(CONTEXTUAL), "version": version,
                    "current": VERSION, "error_band": w.screenings.error(version), "study": STUDY[version], "agreement": w.screenings.agreement(version),
                    "calibration": w.screenings.calibration(version)}

    @api.post("/studio/screenings", status_code=201)
    def create_screenings(request: Request, body: NewScreenings) -> dict[str, Any]:
        with opened(request) as w:
            preset = model(w, body.preset, body.egress_acknowledged) if body.mode == "api" else ""
            language = body.language or request_language(request)
            created = [w.screenings.create(rid, rater=preset or body.rater, mode=body.mode, language=language, blind=body.blind)
                       for rid in w.resolve(body.documents)]
            if preset:
                runs.screen(project_root(), created, preset)
            return {"rows": [current(w.screenings.get(s)) for s in created]}

    @api.get("/studio/screenings/compare")
    def compare_screenings(request: Request, ids: Annotated[str, Query(max_length=2_000)] = "") -> dict[str, Any]:
        with opened(request) as w:
            return w.screenings.compare([i for i in ids.split(",") if i])

    @api.get("/studio/screenings/{screening_id}")
    def screening(request: Request, screening_id: str) -> dict[str, Any]:
        with opened(request) as w:
            return current(w.screenings.get(screening_id))

    @api.put("/studio/screenings/{screening_id}")
    def answer_screening(request: Request, screening_id: str, body: ScreeningAnswers) -> dict[str, Any]:
        with opened(request) as w:
            if runs.active(project_root(), screening_id):
                raise LocalizedError("screening.running")
            return w.screenings.save(screening_id, body.answers, body.relations, by_person=True)

    @api.post("/studio/screenings/{screening_id}/run")
    def run_screening(request: Request, screening_id: str, body: RunRequest) -> dict[str, Any]:
        with opened(request) as w:
            row = w.screenings.get(screening_id)
            runs.screen(project_root(), [screening_id], model(w, body.preset or (row["rater"] if row["mode"] in {"api", "revised"} else ""), body.egress_acknowledged))
            return current(row)

    @api.delete("/studio/screenings/{screening_id}", status_code=204)
    def delete_screening(request: Request, screening_id: str) -> None:
        with opened(request) as w:
            if runs.active(project_root(), screening_id):
                raise LocalizedError("screening.running")
            w.screenings.delete(screening_id)

    @api.put("/studio/documents/{reference}/verdict", status_code=204)
    def verdict(request: Request, reference: str, body: Verdict) -> None:
        with opened(request) as w:
            w.screenings.set_verdict(w.resolve([reference])[0], body.worth)

    # Instructions and sources --------------------------------------------- #

    @api.get("/studio/instructions/{language}")
    def instructions(request: Request, language: str) -> dict[str, Any]:
        with opened(request) as w:
            return {"items": w.engine.instructions(language)}

    @api.put("/studio/instructions/{language}/{name}", status_code=204)
    def set_instruction(request: Request, language: str, name: str, body: InstructionText) -> None:
        with opened(request) as w:
            w.engine.set_instruction(name, language, body.content)

    @api.delete("/studio/instructions/{language}/{name}", status_code=204)
    def restore_instruction(request: Request, language: str, name: str) -> None:
        with opened(request) as w:
            w.engine.set_instruction(name, language, None)

    @api.get("/studio/sources/encyclopedia")
    def encyclopedia(request: Request, q: str, language: Literal["es", "en", "ca", "pt", "fr", "it", "de"] = "es") -> dict[str, Any]:
        with opened(request) as w:
            return {"items": sources.encyclopedia(w.project, q, language)}

    @api.get("/studio/sources/literature")
    def literature(request: Request, q: str) -> dict[str, Any]:
        with opened(request) as w:
            return {"items": sources.literature(w.project, q)}
