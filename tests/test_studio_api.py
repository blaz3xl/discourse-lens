"""The studio routes, with a scripted analyst instead of a model."""

from __future__ import annotations

import json
import threading
import time

import pytest
from test_cda_engine import TEXT, Analyst

from discourselens import Project
from discourselens.cda.engine import StudyConfig, StudyEngine
from discourselens.cda.screening import CANDIDATES, ITEMS
from discourselens.locales import LocalizedError

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from discourselens.studio.api import register_studio
from discourselens.studio.runs import StudyRuns
from discourselens.studio.service import Workspace


@pytest.fixture
def root(tmp_path):
    with Project.init(tmp_path / "p") as project:
        project.import_text("barrio.txt", TEXT)
        project.import_text("otro.txt", "El alcalde defiende el nuevo mercado. Los comerciantes celebran la apertura. " * 20)
    return tmp_path / "p"


@pytest.fixture
def client(root):
    analyst = Analyst()

    def completion(where, preset):
        def complete(system, prompt):
            with Project.open(where) as project:
                engine = StudyEngine(project)
                study = engine.studies()[0]["id"]
                task = next(t for t in engine.tasks(study, 50) if prompt.startswith(t.prompt))
            return json.dumps(analyst.answer(task), ensure_ascii=False)
        return complete

    app, api = FastAPI(), APIRouter(prefix="/api")
    runs = StudyRuns(completion)
    register_studio(api, lambda: root, runs)
    app.include_router(api)
    with TestClient(app) as client:
        yield client
    runs.stop_all()


def _finished(client, study):
    for _ in range(240):
        state = client.get(f"/api/studio/studies/{study}").json()
        if state["status"] != "running":
            return state
        time.sleep(0.25)
    pytest.fail("the study does not end")


def test_a_study_runs_in_the_background_and_exports(client):
    assert len(client.get("/api/studio/workspace").json()["documents"]) == 2
    body = {"title": "Barrio", "documents": ["barrio"], "segment_chars": 1500, "preset": "modelo", "language": "es"}
    estimate = client.post("/api/studio/studies/estimate", json=body).json()
    assert estimate["calls"] > estimate["segments"]
    assert client.post("/api/studio/studies", json=body).status_code == 422
    created = client.post("/api/studio/studies", json=body | {"egress_acknowledged": True})
    assert created.status_code == 201, created.text
    study = created.json()["id"]
    assert _finished(client, study)["status"] == "done"
    results = client.get(f"/api/studio/studies/{study}/results").json()
    assert len(results["essay"]) == 5
    assert 'data-id="P' in results["essay"][0]["html"]
    assert results["tables"]["coding"]["actors"]
    assert "sin memoria de las demás" in client.get(f"/api/studio/studies/{study}/results?lang=es").json()["readers"][0]
    for fmt in ("md", "html", "docx", "pdf"):
        response = client.get(f"/api/studio/studies/{study}/report.{fmt}")
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
    pid = results["propositions"][0]["id"]
    reviewed = client.patch(f"/api/studio/studies/{study}/propositions/{pid}", json={"review": "accepted"}).json()
    assert (reviewed["review"], reviewed["review_by"]) == ("accepted", "page")
    assert client.post(f"/api/studio/studies/{study}/reopen/ideology").json()["progress"]["next"] == ["ideology"]
    assert client.delete(f"/api/studio/studies/{study}").status_code == 204
    assert client.get(f"/api/studio/studies/{study}").status_code == 404


@pytest.mark.parametrize(("tool", "options"), [
    ("describe", {}), ("frequency", {"limit": 5}), ("ngrams", {"n": 2}), ("concordance", {"query": "@barrio", "sample": 2}), ("collocations", {"query": "@barrio"}),
    ("sketch", {"query": "@barrio"}), ("distribution", {"queries": {"a": "@barrio"}}), ("grammar", {}), ("marks", {"layer": "agency"}),
    ("actors", {}), ("markers", {}), ("markers", {"focus": ["vecino"], "quotations": True}), ("compare", {"groups": {"a": ["barrio"], "b": ["otro"]}, "query": "@barrio"}), ("features", {}),
    ("features", {"groups": {"a": ["barrio"], "b": ["otro"]}}), ("keyness", {"spread": True}), ("choose", {"lot": 1, "typical": 1}),
    ("agreement", {"units": [["a", "a"], ["b", "a"], ["b", "b"]]}), ("two_by_two", {"a": 8, "b": 2, "c": 3, "d": 9}),
    ("cutoff", {"scores": [1, 2, 3, 4], "outcomes": [0, 1, 0, 1]}), ("first_occurrence", {"query": "@orden"}), ("first_occurrence", {"query": "@orden", "axis": "position", "groups": {"a": ["barrio"], "b": ["otro"]}}),
    ("survival", {"times": [3, 5, 8, 2], "events": [1, 0, 1, 1], "groups": ["a", "a", "b", "b"]}),
    ("outcome", {"positive": ["barrio"], "features": {"orden": "@orden"}}),
])
def test_every_laboratory_tool_answers(client, tool, options):
    response = client.post(f"/api/studio/lab/{tool}", json={"documents": None, "options": options})
    assert response.status_code == 200, response.text
    json.loads(response.text)


def test_mistakes_are_explained_in_the_language_of_the_page(client):
    spanish = client.post("/api/studio/lab/concordance?lang=es", json={"options": {"query": "[pos="}}).json()["detail"]
    english = client.post("/api/studio/lab/concordance?lang=en", json={"options": {"query": "[pos="}}).json()["detail"]
    assert spanish != english
    assert "consulta" in spanish.casefold()
    assert client.post("/api/studio/lab/nothing", json={}).status_code == 422
    assert client.post("/api/studio/lab/frequency", json={"options": {"wrong": 1}}).status_code == 422


def test_reading_and_details(client):
    document = next(d for d in client.get("/api/studio/workspace").json()["documents"] if d["name"] == "barrio.txt")
    saved = client.put(f"/api/studio/documents/{document['document_id']}/details", json={"author": "Vecinos", "other": "x"}).json()
    assert saved == {"author": "Vecinos"}
    reading = client.get(f"/api/studio/documents/{document['id']}/reading").json()
    first = reading["paragraphs"][0]["tokens"]
    assert "".join((" " if space else "") + word for word, space, *_ in first).startswith("Nuestro barrio siempre ha sido")
    assert client.get("/api/studio/documents/nada/reading").status_code == 404


def test_texts_of_one_origin_are_pointed_out(client):
    documents = client.get("/api/studio/workspace").json()["documents"]
    body = {"options": {"positive": ["barrio"], "features": {"orden": "@orden"}}}
    assert "same_origin" not in client.post("/api/studio/lab/outcome", json=body).json()["warnings"]
    for document, source in zip(documents, ("El Diario", "el diario"), strict=True):
        client.put(f"/api/studio/documents/{document['document_id']}/details", json={"source": source})
    assert "same_origin" in client.post("/api/studio/lab/outcome", json=body).json()["warnings"]


def test_groups_that_are_periods_come_with_their_dates_and_a_warning(client):
    documents = client.get("/api/studio/workspace").json()["documents"]
    groups = {"groups": {"a": [documents[0]["id"]], "b": [documents[1]["id"]]}, "query": "@barrio"}
    for dates, warned in ((("2019-03", "2020"), True), (("2019", "2019"), False)):
        for document, date in zip(documents, dates, strict=True):
            client.put(f"/api/studio/documents/{document['document_id']}/details", json={"date": date})
        found = client.post("/api/studio/lab/compare", json={"options": groups}).json()
        assert ("periods" in found.get("warnings", ())) is warned
        for tool, options in (("features", {"groups": groups["groups"]}), ("first_occurrence", groups)):
            assert ("periods" in client.post(f"/api/studio/lab/{tool}", json={"options": options}).json().get("warnings", ())) is warned
        spread = client.post("/api/studio/lab/distribution", json={"options": {"queries": {"a": "@barrio"}}}).json()
        assert spread["dates"] == [d for g in found["groups"] for d in g["dates"]] == ([[2019, 3, 0], [2020, 0, 0]] if warned else [[2019, 0, 0]] * 2)


def test_the_choice_of_texts_comes_with_the_sentence_that_explains_it(client, root, monkeypatch):
    def choose(**options):
        return client.post("/api/studio/lab/choose", json={"options": options})

    documents = client.get("/api/studio/workspace").json()["documents"]
    assert choose(lot=1, by="month").status_code == 422  # no text has a date yet
    for document, date in zip(documents, ("12 de marzo de 2019", "2020"), strict=True):
        client.put(f"/api/studio/documents/{document['document_id']}/details", json={"date": date})
    found = choose(lot=2, by="month", seed=3, language="es").json()
    assert {r["stratum"] for r in found["rows"]} == {"2019-03", "2020"}
    assert found["sentence"].startswith("Lectura a fondo de 2 de los 2 textos, elegidos así: 2 por sorteo, en el que cada mes entra")
    assert "Semilla del sorteo: 3." in found["sentence"]
    assert "2 by lot, with each year" in choose(lot=2, by="year", language="en").json()["sentence"]
    with Project.open(root) as project:
        workspace = Workspace(project)
        first, second = (d["revision_id"] for d in documents)
        monkeypatch.setattr(workspace.screenings, "shares", lambda revisions: {first: 0.45} if revisions == {first, second} else {})
        high = workspace.lab("choose", None, high=1, language="es")
    assert [r["score"] for r in high["rows"]] == [0.45] and high["unscored"] == 1
    assert "1 con más puntos en el cribado" in high["sentence"]


def test_instructions_are_edited_and_restored(client):
    items = client.get("/api/studio/instructions/en").json()["items"]
    assert not any(i["edited"] for i in items)
    assert client.put("/api/studio/instructions/en/coding", json={"content": "Read slowly."}).status_code == 204
    assert next(i for i in client.get("/api/studio/instructions/en").json()["items"] if i["key"] == "coding")["edited"]
    assert client.delete("/api/studio/instructions/en/coding").status_code == 204
    assert client.put("/api/studio/instructions/en/other", json={"content": "x"}).status_code == 422


@pytest.mark.parametrize(("tool", "options"), [
    ("compare", {"groups": ["barrio", "otro"], "query": "@barrio"}), ("distribution", {"queries": [1]}),
    ("first_occurrence", {"query": "@orden", "axis": "pages"}), ("agreement", {"units": [["a", "a"]], "level": "unknown"}), ("two_by_two", {"a": 10**12, "b": 1, "c": 1, "d": 1}),
])
def test_unusable_options_are_explained_and_never_break_the_server(client, tool, options):
    response = client.post(f"/api/studio/lab/{tool}", json={"options": options})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]


def test_a_study_paused_right_after_starting_makes_no_calls(root):
    ready, calls = threading.Event(), []

    def completion(where, preset):
        ready.wait(10)
        return lambda system, prompt: calls.append(prompt) or "{}"

    with Project.open(root) as project:
        engine = StudyEngine(project)
        study_id = engine.create("x", [Workspace(project).documents()[0]["revision_id"]], StudyConfig(), mode="api")
        runs = StudyRuns(completion)
        assert runs.start(root, study_id, "preset")
        runs.stop(root, study_id)
        ready.set()
        for _ in range(100):
            if not runs.active(root, study_id):
                break
            time.sleep(0.05)
        assert not calls
        assert engine.study(study_id)["status"] == "paused"
        with pytest.raises(LocalizedError):
            engine.reopen(study_id, "essay:x")


def _screen_answers(score):
    quote = "Nuestro barrio siempre ha sido"
    return [{"item": item, "score": score, "quote": quote if score else "", "note": "", "target": "nobody" if score else "", "voice": "author" if score else ""}
            for item in ITEMS]


def test_a_person_screens_a_text(client):
    assert client.post("/api/studio/screenings", json={"documents": ["barrio"]}).status_code == 422
    created = client.post("/api/studio/screenings", json={"documents": ["barrio", "otro"], "rater": "Ana"})
    assert created.status_code == 201, created.text
    first = created.json()["rows"][0]
    assert (first["status"], first["document"], len(first["problems"])) == ("draft", "barrio.txt", 13)
    assert (first["version"], first["blind"], first["items"]) == (2, False, list(ITEMS))
    path = f"/api/studio/screenings/{first['id']}"
    missing = [a | {"target": "Los vecinos", "form": "class"} for a in _screen_answers(1)]
    assert {p["problem"] for p in client.put(path, json={"answers": missing}).json()["problems"]} == {"no_relation"}
    relation = {"target": "los vecinos", "relation": "less", "reason": "Cobran menos.", "place": "Sevilla", "date": "2024"}
    assert client.put(path, json={"answers": missing, "relations": [relation]}).json()["relations"] == [relation | {"target": "Los vecinos"}]
    saved = client.put(path, json={"answers": _screen_answers(1)}).json()
    assert (saved["status"], saved["score"], saved["margin"], saved["answers"][0]["location"]) == ("complete", 11, [6, 16], "§ 1")
    assert client.put(path, json={"answers": [{"item": "groups", "score": 9}]}).status_code == 422
    assert client.put("/api/studio/documents/barrio/verdict", json={"worth": True}).status_code == 204
    everything = client.get("/api/studio/screenings").json()
    assert (everything["items"], everything["trial"], everything["version"], everything["current"]) == (list(ITEMS), list(CANDIDATES), 2, 2)
    assert everything["error_band"]["source"] == "study" and everything["study"]["texts"] == 59
    assert [r["status"] for r in everything["rows"]] == ["complete", "draft"]
    assert everything["rows"][0]["verdict"] is True
    assert everything["calibration"]["worth"] == 1
    assert everything["agreement"] is None
    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404


def test_texts_are_compared_by_their_screens(client):
    rows = client.post("/api/studio/screenings", json={"documents": ["barrio", "otro"], "rater": "Ana", "blind": True}).json()["rows"]
    assert [r["blind"] for r in rows] == [True, True]
    ids = ",".join(r["id"] for r in rows)
    assert client.get(f"/api/studio/screenings/compare?ids={ids}").status_code == 422
    for row in rows:
        assert client.put(f"/api/studio/screenings/{row['id']}", json={"answers": _screen_answers(0)}).json()["status"] == "complete"
    found = client.get(f"/api/studio/screenings/compare?ids={ids}").json()
    assert [r["id"] for r in found["rows"]] == [r["id"] for r in rows]
    assert found["pairs"][0]["differ"] is False and "no_genre" in found["warnings"]
    assert client.get("/api/studio/screenings/compare?ids=").status_code == 422


def test_the_connected_model_screens_several_texts(root):
    app, api = FastAPI(), APIRouter(prefix="/api")
    runs = StudyRuns(lambda where, preset: lambda system, prompt: json.dumps({"answers": _screen_answers(0)}))
    register_studio(api, lambda: root, runs)
    app.include_router(api)
    with TestClient(app) as client:
        body = {"documents": ["barrio", "otro"], "mode": "api", "preset": "modelo"}
        assert client.post("/api/studio/screenings", json=body).status_code == 422
        assert client.post("/api/studio/screenings", json=body | {"egress_acknowledged": True}).status_code == 201
        rows = []
        for _ in range(100):
            rows = client.get("/api/studio/screenings").json()["rows"]
            if all(r["status"] == "complete" for r in rows):
                break
            time.sleep(0.1)
        assert [(r["status"], r["rater"], r["score"]) for r in rows] == [("complete", "modelo", 0)] * 2
