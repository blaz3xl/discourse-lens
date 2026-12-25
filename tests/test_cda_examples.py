"""Two short invented texts and their analyses, made with Claude, from the context to the essay: what an explanation is, and what the report makes of it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from discourselens import Project
from discourselens.cda.engine import StudyConfig, StudyEngine
from discourselens.cda.report import render

EXAMPLES = Path(__file__).parent / "examples"


def read_by_hand(root: Path, name: str) -> tuple[StudyEngine, str]:
    """Hand in each answer once: the second attempt, which admits defects, is never used."""
    example: dict[str, Any] = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    project = Project.init(root)
    project.import_text(example["name"], "\n\n".join(example["text"]))
    revision = project.db.execute("SELECT id FROM document_revisions").fetchone()["id"]
    engine = StudyEngine(project)
    study = engine.create(example["title"], [revision], StudyConfig(**example["config"]), mode="host")
    while tasks := engine.tasks(study):
        outcome = engine.submit(study, tasks[0].id, example["answers"][tasks[0].id])
        assert (outcome["accepted"], outcome["problems"]) == (True, []), tasks[0].id
    return engine, study


@pytest.fixture
def read(tmp_path):
    opened = []

    def reading(name: str) -> tuple[StudyEngine, str]:
        engine, study = read_by_hand(tmp_path / name, name)
        opened.append(engine.project)
        return engine, study

    yield reading
    for project in opened:
        project.close()


@pytest.mark.parametrize("name", ["editorial", "leaflet"])
def test_a_reading_by_hand_passes_every_check_the_first_time(read, name):
    engine, study = read(name)
    propositions = engine.propositions(study)
    assert not [p["id"] for p in propositions if p["replaced"]]
    assert engine.tables(study)["coding"]["contradictions"] == []
    assert not any(segment[key] for segment in engine.segments(study) for key in ("unverified", "devices_dropped", "triggers_dropped"))


@pytest.mark.parametrize(("name", "explanation"), [
    ("editorial", "La frase siguiente completa el borrado: lo que lamenta el Ayuntamiento ya no es una herida, es «el incidente» (§ 3, P1.8)."),
    ("leaflet", "“He chose that company” has four words, and the first is the one that was missing. Between the two stands the rector's own defence"),
])
def test_the_report_tells_a_finding_as_an_explanation(read, name, explanation):
    engine, study = read(name)
    markdown = render(engine, study, "md").decode()
    # The form and what it works with are read together, and what it does to readers and to society comes next.
    assert explanation in markdown
    for item in (i for i in engine.approved(study) if i["kind"] == "finding"):
        finding = markdown.partition(f"### {item['title']}\n")[2].partition("\n### ")[0]
        places = [finding.find(item[key][1:40]) for key in ("form", "alternative", "comparison", "model", "society", "rival")]
        assert -1 not in places
        assert places == sorted(places)


def test_two_texts_divide_alike_and_stand_on_opposite_sides(read):
    (editorial, first), (leaflet, second) = read("editorial"), read("leaflet")
    # The figures are the same for whoever defends a privilege and for whoever resists it.
    assert all(engine.tables(study)["coding"]["polarization"]["gap"] > 0 for engine, study in ((editorial, first), (leaflet, second)))
    # What tells them apart is who has power over whom, which is established outside the text.
    assert editorial.stage(first, "context")["power"]["orientation"] == "supports"
    assert leaflet.stage(second, "context")["power"]["orientation"] == "resists"
