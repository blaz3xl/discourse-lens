"""The compact MCP tool set, called through a real client in memory."""

from __future__ import annotations

import json
import re

import pytest
from test_cda_engine import TEXT, Analyst

from discourselens import Project
from discourselens.cda.engine import StudyEngine
from discourselens.cda.report import readers
from discourselens.cda.screening import ITEMS
from discourselens.locales import catalog, languages

pytest.importorskip("mcp")

from mcp import Client

from discourselens.studio import mcp_stdio, mcp_tools
from discourselens.studio.mcp_tools import build_server
from discourselens.studio.service import Workspace


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def root(tmp_path):
    with Project.init(tmp_path / "p") as project:
        project.import_text("barrio.txt", TEXT)
        project.import_text("otro.txt", "El alcalde defiende el nuevo mercado. Los comerciantes celebran la apertura. " * 20)
    return tmp_path / "p"


async def _call(client, tool, /, **arguments):
    result = await client.call_tool(tool, arguments)
    return result.is_error, "\n".join(c.text for c in result.content if c.type == "text")


@pytest.mark.anyio
@pytest.mark.parametrize("language", languages())
async def test_every_tool_is_named_described_and_annotated(root, language):
    async with Client(build_server(lambda: root, language=language)) as client:
        tools = (await client.list_tools()).tools
        prompts = (await client.list_prompts()).prompts
    assert {t.name for t in tools} == set(catalog(language, "mcp")["tools"])
    assert len(tools) <= 20
    for tool in tools:
        assert re.fullmatch(r"[a-z_]{3,64}", tool.name)
        assert tool.title
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is not None
    assert len(json.dumps([t.model_dump(mode="json") for t in tools])) < 40_000
    assert prompts


@pytest.mark.anyio
async def test_laboratory_tools_answer_with_text(root):
    async with Client(build_server(lambda: root, language="es")) as client:
        calls = [
            ("workspace", {}), ("read_document", {"document": "barrio"}), ("search_text", {"query": "@vecino", "sample": 1}),
            ("word_profile", {"word": "barrio"}), ("frequencies", {"documents": ["barrio.txt"]}), ("frequencies", {"ngram": 3}),
            ("keywords", {"documents": ["barrio"], "reference": ["otro"]}), ("keywords", {"documents": ["barrio"]}),
            ("grammar_profile", {}), ("grammar_profile", {"layer": "presupposition"}), ("social_actors", {"actors": {"vecinos": ["@vecino"]}}),
            ("compare_groups", {"groups": {"a": ["barrio"], "b": ["otro"]}, "query": "@barrio"}),
            ("compare_groups", {"groups": {"a": ["barrio"], "b": ["otro"]}}), ("describe_texts", {"features": True}), ("choose_texts", {"lot": 1, "typical": 1}),
            ("discourse_markers", {"documents": ["barrio"], "reference": ["otro"], "focus": ["vecino"]}),
            ("statistics", {"kind": "two_by_two", "data": {"a": 8, "b": 2, "c": 3, "d": 9}}),
            ("statistics", {"kind": "first_occurrence", "data": {"query": "@orden", "groups": {"a": ["barrio"], "b": ["otro"]}}}),
        ]
        for name, arguments in calls:
            failed, body = await _call(client, name, **arguments)
            assert not failed, (name, body)
            assert body.strip()


@pytest.mark.anyio
async def test_groups_that_are_periods_are_explained(root):
    with Project.open(root) as project:
        for document, date in zip(Workspace(project).documents(), ("2019", "2020"), strict=True):
            project.set_document_metadata(document["document_id"], "date", date)
    async with Client(build_server(lambda: root, language="en")) as client:
        for query in ("@barrio", ""):
            _, body = await _call(client, "compare_groups", groups={"a": ["barrio"], "b": ["otro"]}, query=query)
            assert catalog("en", "codes")["warnings"]["periods"] in body


@pytest.mark.anyio
async def test_mistakes_come_back_as_readable_errors(root):
    async with Client(build_server(lambda: root, language="es")) as client:
        failed, body = await _call(client, "read_document", document="no existe")
        assert failed
        assert "No encuentro el documento" in body
        failed, body = await _call(client, "search_text", query="[pos=")
        assert failed
        failed, body = await _call(client, "statistics", kind="cutoff", data={"wrong": 1})
        assert failed
        assert "Revisa los datos" in body


@pytest.mark.anyio
async def test_a_read_only_connection_cannot_write(root):
    async with Client(build_server(lambda: root, read_only=lambda: True, language="es")) as client:
        failed, body = await _call(client, "add_document", name="x", text="Uno dos tres.")
        assert failed
        assert "solo permite leer" in body
        failed, _ = await _call(client, "workspace")
        assert not failed


@pytest.mark.anyio
@pytest.mark.parametrize("size", [40_000, 6_000])
async def test_an_assistant_completes_a_study(root, monkeypatch, size):
    monkeypatch.setattr(mcp_tools, "PART_CHARS", size)
    analyst = Analyst()
    async with Client(build_server(lambda: root, language="es")) as client:
        failed, body = await _call(client, "start_critical_analysis", documents=["barrio"], hypothesis="Es clasista")
        assert not failed, body
        study = re.findall(r"Estudio (\w+)", body)[0]
        for _ in range(40):
            failed, body = await _call(client, "next_analysis_task", study=study)
            assert not failed, body
            if "terminado" in body:
                break
            pieces = [body]
            while match := re.search(r"pide part=(\d+)", pieces[-1]):
                pieces.append((await _call(client, "next_analysis_task", study=study, part=int(match[1])))[1])
            assert all(len(p) < size + 600 for p in pieces)
            with Project.open(root) as project:
                task = StudyEngine(project).tasks(study)[0]
            shown = re.sub(r"\W+", "", " ".join(re.sub(r"Parte \d+ de \d+\.[^\n]*", "", p) for p in pieces))
            assert re.sub(r"\W+", "", task.output) in shown
            failed, body = await _call(client, "submit_analysis_task", study=study, task=task.id, result=analyst.answer(task))
            assert not failed, body
            assert "Aceptada" in body, body
        else:
            pytest.fail("the study does not end")
        with Project.open(root) as project:
            engine = StudyEngine(project)
            titles = [f["title"] for f in engine.stage(study, "findings")["findings"]]
        _, summary = await _call(client, "analysis_report", study=study)
        shown_titles = re.findall(r"^- ([^:]+): ", summary, re.MULTILINE)
        assert titles[0] in shown_titles
        assert titles[1] not in shown_titles, "a finding the examination rejected is still reported"
        for section in ("summary", "report", "tables", "propositions"):
            failed, body = await _call(client, "analysis_report", study=study, section=section)
            assert not failed
            assert body.strip()
        failed, body = await _call(client, "review_proposition", study=study, proposition="P1.1", decision="edited", changes={"issue": "vivienda"})
        assert not failed
        _, found = await _call(client, "analysis_report", study=study, section="propositions", query="convivencia")
        assert "P1.2 " in found
        assert "P1.1 " not in found, "a corrected code still finds the proposition"


@pytest.mark.anyio
async def test_an_assistant_declares_its_model_and_its_reviews_say_so(root):
    analyst = Analyst()
    async with Client(build_server(lambda: root, language="es")) as client:
        _, body = await _call(client, "start_critical_analysis", documents=["otro"])
        study = re.findall(r"Estudio (\w+)", body)[0]
        for declared in ({"model": "Modelo 9"}, {}):
            _, body = await _call(client, "next_analysis_task", study=study)
            assert 'model="…"' in body
            with Project.open(root) as project:
                task = StudyEngine(project).tasks(study)[0]
            await _call(client, "submit_analysis_task", study=study, task=task.id, result=analyst.answer(task), **declared)
        await _call(client, "review_proposition", study=study, proposition="P1.1", decision="accepted")
    with Project.open(root) as project:
        engine = StudyEngine(project)
        named, silent = readers(engine, study, "es")
        assert "Dijo ser Modelo 9: el programa no puede comprobarlo." in named
        assert "No consta qué modelo era." in silent
        assert engine.propositions(study)[0]["review_by"] == "assistant"


@pytest.mark.parametrize("arguments, expected", [
    (["--project", "p", "--toolset", "full", "--verbose"], ["--project", "p", "--verbose"]),
    (["--project", "p", "--toolset=full"], ["--project", "p"]),
    (["--project", "full", "--import-root", "x"], ["--project", "full", "--import-root", "x"]),
])
def test_options_of_the_previous_server_still_start_it(monkeypatch, arguments, expected):
    received = []
    monkeypatch.setattr(mcp_stdio, "_legacy", received.extend)
    monkeypatch.setattr("sys.argv", ["discourselens-mcp", *arguments])
    mcp_stdio.main()
    assert received == expected


@pytest.mark.anyio
async def test_a_workspace_on_read_only_storage_can_be_read(root, monkeypatch):
    opened = []
    original = Project.open

    def remember(path, *, read_only=False):
        opened.append(read_only)
        return original(path, read_only=read_only)

    monkeypatch.setattr(Project, "open", remember)
    async with Client(build_server(lambda: root, read_only=lambda: True, language="es")) as client:
        failed, body = await _call(client, "social_actors")
        assert not failed, body
    assert opened == [True]


@pytest.mark.anyio
async def test_a_text_added_by_an_assistant_belongs_to_the_first_project(root):
    async with Client(build_server(lambda: root, language="en")) as client:
        failed, _ = await _call(client, "add_document", name="note", text="The council closed the library. Nobody explained why.")
    assert not failed
    with Project.open(root) as project:
        documents = {d["name"]: d["projects"] for d in Workspace(project).documents()}
        assert documents["note"] == documents["barrio.txt"] == ["My first project"]


@pytest.mark.anyio
async def test_an_assistant_screens_a_text(root):
    async with Client(build_server(lambda: root, language="es")) as client:
        error, form = await _call(client, "screen_text", document="barrio")
        assert not error
        assert all(item in form for item in ITEMS)
        assert "screen_text(" in form
        answers = [{"item": item, "score": 0, "quote": "", "note": ""} for item in ITEMS]
        answers[0] |= {"score": 2, "quote": "esto no lo dice nadie", "target": "los del barrio", "form": "class", "voice": "author"}
        answers[-1] |= {"score": 1, "quote": "Nuestro barrio siempre ha sido", "voice": "rejected", "target": "los mayores", "form": "age"}
        _, returned = await _call(client, "screen_text", document="barrio", answers=answers)
        assert "groups" in returned and "los del barrio: di cuánto poder" in returned
        answers[0]["quote"] = "Nuestro barrio siempre ha sido"
        relation = {"target": "los del barrio", "relation": "less", "reason": "No se les consulta.", "place": "Sevilla", "date": "2024"}
        _, saved = await _call(client, "screen_text", document="barrio", answers=answers, relations=[relation])
        assert "2 de 22 puntos; con el margen de error, entre 0 y 5" in saved
        assert "cita para rechazarlo: 1" in saved and "Contra grupos con menos poder: Clase social (repetido)" in saved
        assert "Clase social: ¿Explica la pobreza" in saved
        _, listed = await _call(client, "workspace")
        assert "cribado 2/22" in listed
        _, hidden = await _call(client, "screen_text", document="barrio", blind=True)
        assert "blind=true" in hidden and "barrio.txt" not in hidden
    with Project.open(root) as project:
        assert len(Workspace(project).screenings.all()) == 1
    async with Client(build_server(lambda: root, read_only=lambda: True, language="es")) as client:
        assert not (await _call(client, "screen_text", document="barrio"))[0]
        assert (await _call(client, "screen_text", document="barrio", answers=answers))[0]
