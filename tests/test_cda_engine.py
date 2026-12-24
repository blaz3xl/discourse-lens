"""The study engine with a scripted analyst: no model, no network."""

from __future__ import annotations

import io
import json
import re
from typing import Any
from zipfile import ZipFile

import pymupdf
import pytest
from defusedxml.ElementTree import fromstring

from discourselens import Project, execution
from discourselens.cda.engine import SECTIONS, StudyConfig, StudyEngine, Task, locate
from discourselens.cda.quality import check_findings, check_manipulation
from discourselens.cda.report import render
from discourselens.cda.runner import ProviderCompletion, StudyRunner, parse_json
from discourselens.cda.tables import coding_consistency
from discourselens.errors import ModelProviderError, ModelResponseError
from discourselens.linguistics.annotate import annotate_text
from discourselens.locales import LocalizedError
from discourselens.models import CredentialReference, ModelPreset

PARAGRAPHS = [
    ("Nuestro barrio siempre ha sido un lugar de gente trabajadora. Los vecinos de toda la vida "
    "levantaron estas calles con su esfuerzo y hoy vuelven a sentirse abandonados por el ayuntamiento."),
    ("En los últimos años se han cerrado tres comercios y se ha perdido la tranquilidad. No tenemos nada "
    "contra los recién llegados, pero hay que poner orden antes de que sea demasiado tarde."),
    ("El gobierno municipal permitió la ocupación de los locales vacíos. Nadie explicó por qué. "
    "Los técnicos avisaron del riesgo y fueron ignorados."),
    ("Proponemos recuperar la convivencia con más policía de proximidad y ayudas para el comercio local. "
    "Si defendemos lo nuestro, el barrio volverá a ser lo que fue."),
]
TEXT = "\n\n".join(PARAGRAPHS * 6)
RECIPE = ("Pele las patatas y córtelas en láminas finas. Caliente el aceite a fuego medio en una sartén honda. "
          "Fría las patatas con la cebolla durante veinte minutos. Bata seis huevos con una pizca de sal. "
          "Mezcle los huevos con las patatas escurridas. Cuaje la tortilla por los dos lados y sírvala templada.")


@pytest.fixture
def project(tmp_path):
    project = Project.init(tmp_path / "project")
    yield project
    project.close()


@pytest.fixture
def revision(project):
    project.import_text("barrio.txt", TEXT)
    return project.db.execute("SELECT id FROM document_revisions").fetchone()["id"]


def _sentences(task: Task) -> list[str]:
    body = task.material.rpartition("###")[2].partition("\n\n")[2].partition("\n## ")[0]
    return [s.strip() for s in re.split(r"(?<=\.)\s+", body) if len(s.split()) > 4]


def _proposition(quote: str, number: int) -> dict[str, object]:
    us = number % 2 == 0
    return {
        "quote": quote, "proposition": f"Se afirma que {quote[:60]}", "voice": "author", "act": "assertion",
        "actors": [{"name": "los vecinos" if us else "el gobierno municipal", "side": "us" if us else "them",
                    "role": "affected" if us else "agent", "evaluation": 1 if us else -2}],
        "category": "group_relations", "square": "us_good" if us else "them_bad", "issue": "convivencia",
        "stance": "recuperar el orden", "implicit": [],
        "devices": [{"code": "lexicalization", "form": quote.split()[0], "function": "marca la pertenencia"},
                    {"code": "metaphor", "form": "palabra que no está", "function": "inventada"}],
        "topos": {"name": "danger", "data": "d", "warrant": "g", "conclusion": "c"}, "alternative": "", "salience": 2,
    }


class Analyst:
    """Answers each task correctly, using only what the task shows."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def answer(self, task: Task) -> dict[str, Any]:
        self.seen.append(task.id)
        return getattr(self, f"_{task.kind}")(task)

    def _ids(self, task: Task) -> list[str]:
        return list(dict.fromkeys(re.findall(r"\bP\d+\.\d+\b", task.material)))

    def _context(self, task):
        item = {"value": "manifiesto vecinal", "basis": "text", "evidence": "Nuestro barrio"}
        party = {"who": "asociación de vecinos", "roles": "portavoz", "relation": "representa", "basis": "text"}
        fact = {"value": "habla en nombre del barrio", "basis": "researcher", "evidence": "notas"}
        return {"genre": item, "date": item, "place": item, "occasion": item, "action": item, "speaker": party,
                "recipients": [party], "goals": [item], "shared_knowledge": [], "sociopolitical": [],
                "trajectory": item, "intertexts": [], "unknown": [],
                "power": {"speaker": fact, "groups": [{"who": "los recién llegados", "power": "less", "answers": "no", "basis": "researcher", "evidence": "notas"}],
                          "stake": fact, "norm": fact, "orientation": "supports", "why": "habla de quien no puede contestar"}}

    def _segment(self, task):
        return {"macro": "El barrio está en peligro", "function": "alarma",
                "propositions": [_proposition(s, i) for i, s in enumerate(_sentences(task))]}

    _recode = _segment

    def _consolidation(self, task):
        return {"actors": [{"label": "vecinos", "members": ["los vecinos"], "side": "us", "why": "", "queries": ["@vecino"]},
                           {"label": "gobierno", "members": ["el gobierno municipal"], "side": "them", "why": "", "queries": ["@gobierno"]}],
                "issues": [{"label": "convivencia", "members": ["convivencia"]}]}

    def _findings(self, task):
        ids = self._ids(task)
        levels = ["macrostructure", "actors", "syntax", "lexicon", "argumentation", "pragmatics"]
        opening = {pid.partition(".")[0]: pid for pid in reversed(ids)}
        return {"macroproposition": "Hay que recuperar el barrio", "topics": ["convivencia"],
                "derivation": [{"evidence": list(opening.values()), "rule": "construct", "result": "quejas y propuestas forman una llamada"}],
                "positions": [{"part": "conclusion", "content": "el barrio volverá a ser lo que fue", "evidence": [ids[-1]]}], "findings": [
            {"title": f"Hallazgo {i}", "level": level, "claim": f"El texto presenta el barrio como víctima ({i})", "evidence": [ids[i], ids[-i - 1]],
             "form": "sujeto colectivo", "alternative": "Decir «la asociación» habría limitado la voz a sus socios.",
             "relation": f"El sujeto colectivo se opone al responsable con nombre de [{ids[len(ids) // 2]}].",
             "model": "Quien lee da por sabido que todo el barrio piensa lo mismo.",
             "society": "Ganan los vecinos que hablan en nombre de todos; pierden los recién llegados, que no pueden contestar.",
             "knowledge": [{"content": "la tranquilidad se ha perdido", "status": "disputed", "who": "la policía local", "basis": "source", "evidence": "memoria anual"}],
             "comparison": "Los afectados se nombran y los recién llegados no.", "rival": "Puede ser costumbre del género vecinal.", "counterevidence": []}
            for i, level in enumerate(levels)]}

    def _ideology(self, task):
        ids = self._ids(task)
        spread = ids[:: max(1, len(ids) // 6)]
        categories = ["identity", "activities", "goals", "norms_values", "group_relations", "resources"]
        return {
            "schema": [{"category": c, "content": "x", "evidence": spread[:2]} for c in categories],
            "square": [{"cell": c, "content": "x", "means": "m", "evidence": spread[:1]} for c in
                       ("us_good", "them_bad", "us_bad_mitigated", "them_good_mitigated")],
            "attitudes": [{"issue": "convivencia", "content": "orden", "evidence": spread[:2]}],
            "ideologies": [{"name": "comunitarismo", "definition": "d", "group": "vecinos asociados", "attitudes": ["convivencia"], "outside": {"value": ""},
                            "beliefs": ["b"], "evidence": spread,
                            "strength": "central", "rival": "El clasismo explicaría la queja, pero no la defensa del territorio.", "counterevidence": []}],
            "configuration": [], "not_ideologies": [], "arguments": []}

    def _silences(self, task):
        return {"silences": [{"expected": "causas económicas", "basis": "género", "queries": ["@alquiler", "@comercio"],
                              "consequence": "oculta la causa"}],
                "unexpected": [{"observation": "o", "why": "p", "evidence": self._ids(task)[:1]}]}

    def _challenge(self, task):
        ids = re.findall(r"^([A-Z]\d+)\. ", task.material, re.MULTILINE)
        return {"verdicts": [{"id": i, "verdict": "drop" if i == "F2" else "keep", "objection": "o", "revised": "", "counterevidence": []}
                             for i in ids]}

    def _essay(self, task):
        ids = self._ids(task)
        sentence = "La agrupación convierte una queja administrativa en defensa del territorio frente a otros vecinos"
        return {"text": "\n\n".join(" ".join([f"{sentence}."] * 3 + [f"{sentence} [{ids[n % len(ids)]}]."]) for n in range(11))}

    def _hypothesis(self, task):
        return {"verdict": "partly", "text": "Se sostiene en parte.", "evidence": self._ids(task)[:2]}


class Cook(Analyst):
    """Reads a text without sides, interests or beliefs, and says so."""

    def _context(self, task):
        context = super()._context(task)
        return context | {"power": context["power"] | {"groups": [], "orientation": "unclear", "why": "No hay grupos enfrentados."}}

    def _segment(self, task):
        return {"macro": "Cómo se hace una tortilla", "function": "da los pasos", "propositions": [
            _proposition(s, i) | {"act": "recommendation", "actors": [], "category": "none", "square": "none", "issue": "", "devices": [], "topos": None}
            for i, s in enumerate(_sentences(task))]}

    def _consolidation(self, task):
        return {"actors": [], "issues": []}

    def _findings(self, task):
        ids = self._ids(task)
        return {"macroproposition": "Una tortilla se hace en seis pasos", "topics": ["cocina"],
                "derivation": [{"evidence": ids, "rule": "construct", "result": "los pasos forman una receta"}], "findings": [
            {"title": "Órdenes sin autoridad", "level": "pragmatics", "claim": "El imperativo guía a quien cocina y no le manda", "evidence": ids[:2],
             "form": "imperativos en cada frase", "relation": f"Se apoya en la medida exacta de [{ids[3]}].", "model": "Quien lee se imagina dando cada paso.",
             "society": "No se puede establecer: no hay grupos que ganen o pierdan.", "alternative": "«Se pelan las patatas» contaría el proceso.",
             "rival": "Es lo habitual en el género."}]}

    def _ideology(self, task):
        return {"schema": [], "square": [], "attitudes": [], "ideologies": [], "no_ideology": "Solo explica cómo se cocina un plato."}

    def _silences(self, task):
        return {"silences": [], "unexpected": []}

    def _essay(self, task):
        return {"text": "\n\n".join(super()._essay(task)["text"].split("\n\n")[:3])}


def _complete(engine, study, analyst, limit=80):
    for _ in range(limit):
        tasks = engine.tasks(study)
        if not tasks:
            return
        outcome = engine.submit(study, tasks[0].id, analyst.answer(tasks[0]))
        assert outcome["accepted"], (tasks[0].id, outcome["problems"])
    pytest.fail("the study does not end")


def _until(engine, study, analyst, kind):
    while (task := engine.tasks(study)[0]).kind != kind:
        engine.submit(study, task.id, analyst.answer(task))
    return task


def test_a_study_runs_from_context_to_hypothesis(project, revision):
    engine = StudyEngine(project)
    config = StudyConfig(segment_chars=1_500, hypothesis="Es un texto clasista")
    study = engine.create("Barrio", [revision], config, mode="api")
    analyst = Analyst()
    _complete(engine, study, analyst)

    assert engine.study(study)["status"] == "done"
    assert analyst.seen[0] == "context"
    assert analyst.seen[-1] == "hypothesis"
    segments = engine.segments(study)
    assert len(segments) >= 2
    propositions = engine.propositions(study)
    assert all(p["quote"] in TEXT.replace("\n", " ") for p in propositions)
    # The invented metaphor never reaches the results.
    assert {d["code"] for p in propositions for d in p["devices"]} == {"lexicalization"}
    tables = engine.tables(study)
    actors = {row["actor"]: row for row in tables["coding"]["actors"]}
    assert actors["vecinos"]["side"] == "us"
    assert actors["gobierno"]["mean"] == -2
    silence = engine.stage(study, "silences")["silences"][0]
    assert [hit["count"] for hit in silence["hits"]] == [0, 12]
    assert "F2" not in {item["id"] for item in engine.approved(study)}


def test_the_hypothesis_is_hidden_until_the_analysis_is_written(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=1_500, hypothesis="ZARZAMORA"), mode="host")
    analyst = Analyst()
    while (task := engine.tasks(study)[0]).kind != "hypothesis":
        assert "ZARZAMORA" not in task.prompt
        engine.submit(study, task.id, analyst.answer(task))
    assert "ZARZAMORA" in task.prompt


def test_invented_quotations_come_back_once_and_are_then_counted(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    engine.submit(study, "context", analyst.answer(engine.tasks(study)[0]))
    task = engine.tasks(study)[0]
    good = analyst.answer(task)
    false = _proposition("Los vecinos quieren expulsar a todos los extranjeros del barrio", 1)
    first = engine.submit(study, task.id, good | {"propositions": [*good["propositions"], false]})
    assert not first["accepted"]
    assert "expulsar" in first["problems"][0]
    stored = len(engine.propositions(study))
    second = engine.submit(study, task.id, {"macro": "", "function": "", "propositions": [false]})
    assert second["accepted"]
    assert len(engine.propositions(study)) == stored
    assert engine.segments(study)[0]["unverified"] == 1
    assert engine.segments(study)[0]["macro"] == "El barrio está en peligro"


def test_a_voice_nobody_gave_is_not_the_authors(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, study, analyst, "segment")
    assert '"voice": "author|endorsed|quoted|denied|hypothetical|unclear"' in task.output
    answer = analyst.answer(task)
    first, second, third = answer["propositions"][:3]
    del first["voice"]
    second["voice"] = "narrator"
    third["actors"][0] |= {"side": "ours", "evaluation": None}
    third["voice"] = "Quoted"  # a matter of spelling, not an unknown code
    engine.submit(study, task.id, answer)
    propositions = engine.propositions(study)
    assert [p["voice"] for p in propositions[:4]] == ["unclear", "unclear", "quoted", "author"]
    assert [p["replaced"] for p in propositions[:4]] == [["voice"], ["voice"], ["side", "evaluation"], []]
    assert engine.tables(study)["coding"]["own_voice"] == len(propositions) - 3
    # A correction gives the voice, but does not hide that the analyst had not given it.
    assert engine.update_proposition(study, "P1.1", by="page", changes={"voice": "author"})["replaced"] == ["voice"]
    assert "quedaron en el valor neutro: Voz, 2; Lado, 1; Evaluación, 1." in render(engine, study, "md").decode()


def test_a_square_that_contradicts_its_actors_is_listed_for_review(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, study, analyst, "segment")
    answer = analyst.answer(task)
    first, second, third, fourth, fifth = answer["propositions"][:5]
    first["actors"][0]["evaluation"] = 0  # our good things, and nobody of ours judged well
    second["square"] = "us_bad"  # our bad things, and nobody of ours
    third |= {"square": "us_bad_mitigated"}  # softened: no judgement left to compare
    fourth |= {"square": "us_good", "voice": "quoted"}  # not what the text itself does
    fifth["actors"][0]["side"] = "unclear"
    engine.submit(study, task.id, answer)

    def listed():
        return engine.tables(study)["coding"]["contradictions"]

    assert listed() == ["P1.1", "P1.2", "P1.5"]
    # Once the names are put together, the side is the one given to the actor.
    engine.submit(study, "consolidation", analyst.answer(engine.tasks(study)[0]))
    assert listed() == ["P1.1", "P1.2"]
    # Whoever reviews it decides, and it is no longer pending.
    engine.update_proposition(study, "P1.1", by="page", review="accepted")
    assert listed() == ["P1.2"]
    assert "no encaja con el lado o la evaluación de los actores: 1." in render(engine, study, "md").decode()


def test_unread_stretches_are_pointed_out(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    engine.submit(study, "context", analyst.answer(engine.tasks(study)[0]))
    task = engine.tasks(study)[0]
    answer = analyst.answer(task)
    outcome = engine.submit(study, task.id, answer | {"propositions": answer["propositions"][:4]})
    assert not outcome["accepted"]
    assert any("«" in problem for problem in outcome["problems"])


def test_weak_findings_are_returned_and_unknown_evidence_is_removed(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    while (task := engine.tasks(study)[0]).kind != "findings":
        engine.submit(study, task.id, analyst.answer(task))
    weak = analyst.answer(task)
    weak["findings"][0]["evidence"] = ["P99.9", "P98.1"]
    first = engine.submit(study, "findings", weak)
    assert not first["accepted"]
    assert "P99.9" in " ".join(first["problems"])
    assert engine.submit(study, "findings", weak)["accepted"]
    assert len(engine.stage(study, "findings")["findings"]) == 5


def test_a_recipe_ends_without_ideology_and_without_defects(project, revision):
    engine = StudyEngine(project)
    project.import_text("receta.txt", RECIPE)
    short = project.db.execute("SELECT id FROM document_revisions WHERE id<>?", (revision,)).fetchone()["id"]
    study = engine.create("Tortilla", [short], StudyConfig(), mode="host")
    cook = Cook()
    # What is asked for follows the length: six propositions here.
    assert "hallazgos, de 2 a 3; niveles distintos, al menos 1; temas, hasta 2." in _until(engine, study, cook, "findings").material
    assert "silencios, hasta 2; observaciones inesperadas, hasta 1." in _until(engine, study, cook, "silences").material
    assert "Entre 110 y 180 palabras." in _until(engine, study, cook, "essay").material
    _complete(engine, study, cook)
    assert not [p for name in ("context", "findings", "ideology", *(f"essay:{key}" for key, *_ in SECTIONS)) for p in engine.stage(study, name)["problems"]]
    markdown = render(engine, study, "md").decode()
    assert "no se puede establecer ninguna ideología. Solo explica cómo se cocina un plato." in markdown
    assert "Defectos que la revisión automática señaló" not in markdown
    # A long text still has to give more than one finding.
    long = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, long, analyst, "findings")
    assert "hallazgos, de 8 a 12;" in task.material
    answer = analyst.answer(task)
    assert not engine.submit(long, "findings", answer | {"findings": answer["findings"][:3]})["accepted"]


def test_power_is_established_outside_the_text(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    answer = Analyst().answer(engine.tasks(study)[0])
    power = answer["power"]
    relation = power["groups"][0]
    # What the text says about who is in charge proves nothing, so neither does an orientation that rests on it.
    from_text = answer | {"power": power | {"groups": [relation | {"basis": "text"}]}}
    first = engine.submit(study, "context", from_text)
    assert not first["accepted"]
    assert len(first["problems"]) == 2
    assert engine.submit(study, "context", from_text)["accepted"]
    stored = engine.stage(study, "context")
    assert (stored["power"]["orientation"], stored["power"]["provisional"], len(stored["problems"])) == ("unclear", False, 2)

    def check(**changes):
        other = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
        outcome = engine.submit(other, "context", answer | {"power": power | changes})
        return outcome["accepted"], (engine.stage(other, "context") or {}).get("power")

    assert check(groups=[], why="") == (False, None)
    # Not knowing is an answer, and so is a text without groups.
    assert check(groups=[relation | {"power": "unclear"}], orientation="unclear")[0]
    assert check(groups=[], orientation="unclear", why="No hay grupos enfrentados.")[0]
    for basis, provisional in (("source", False), ("background", True)):
        accepted, kept = check(groups=[relation | {"basis": basis}])
        assert accepted and kept
        assert (kept["orientation"], kept["provisional"]) == ("supports", provisional)


def test_coding_knows_who_has_power_and_only_the_interpretation_knows_the_orientation(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    relation = "los recién llegados: menos poder que quien habla, sin posibilidad de responder en el mismo sitio"
    for kind in ("segment", "consolidation"):
        material = _until(engine, study, analyst, kind).material
        assert relation in material
        assert "supports" not in material
    for kind in ("findings", "challenge", "essay"):
        assert '"orientation": "supports"' in _until(engine, study, analyst, kind).material


def test_the_coding_can_be_done_without_knowing_who_speaks(project, revision):
    engine = StudyEngine(project)
    config = StudyConfig(segment_chars=12_000, double_coding=False, hide_source=True, question="¿Qué defiende Quintana?")
    study = engine.create("Barrio", [revision], config, mode="api")
    analyst = Analyst()
    context = analyst.answer(engine.tasks(study)[0])
    context["speaker"] |= {"who": "Elvira Quintana", "roles": "Portavoz de Barrio Unido"}
    context["place"] = context["place"] | {"value": "plaza mayor"}
    context["occasion"] = context["occasion"] | {"value": "mitin de Barrio Unido"}
    engine.submit(study, "context", context)
    for kind in ("segment", "consolidation"):
        material = _until(engine, study, analyst, kind).material
        assert "manifiesto vecinal; plaza mayor" in material
        assert "los recién llegados: menos poder que quien habla" in material
        assert not re.search(r"Quintana|Unido|barrio\.txt", material)
    assert "Elvira Quintana" in _until(engine, study, analyst, "findings").material
    assert "sin dar el nombre del documento ni el de quien habla" in render(engine, study, "md").decode()
    # It is off unless asked for, and an assistant that has read the context cannot forget it.
    assert not StudyConfig().hide_source
    assert not engine.study(engine.create("Barrio", [revision], config, mode="host"))["config"]["hide_source"]


def test_a_context_from_before_the_power_block_still_works(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    engine.submit(study, "context", analyst.answer(engine.tasks(study)[0]))
    engine.save_stage(study, "context", {k: v for k, v in engine.stage(study, "context").items() if k not in {"power", "problems"}})
    _complete(engine, study, analyst)
    markdown = render(engine, study, "md").decode()
    assert "Contexto usado" in markdown
    assert "Quién tiene poder sobre quién" not in markdown


def test_the_square_is_not_a_form_to_fill_in(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, study, analyst, "segment")
    answer = analyst.answer(task)
    for proposition in answer["propositions"][:4]:
        proposition["square"] = "us_good_mitigated"
    engine.submit(study, task.id, answer)
    coded = engine.tables(study)["coding"]["square"]
    assert coded["us_good_mitigated"] == 4
    ideology = analyst.answer(_until(engine, study, analyst, "ideology"))
    group = [s for s in ideology["schema"] if s["category"] == "group_relations"]
    cell = ideology["square"][0]
    used = ideology | {"schema": group, "square": [cell | {"cell": c} for c in coded if c != "none"]}
    # What the text repeats has to be explained; what it does not use is not asked for.
    left_out = engine.submit(study, "ideology", used | {"square": [cell | {"cell": "us_good"}, cell | {"cell": "them_bad"}]})
    assert not left_out["accepted"]
    assert len(left_out["problems"]) == 1
    assert "us_good_mitigated" in left_out["problems"][0]
    assert "us_bad_mitigated" not in left_out["problems"][0]
    engine.db.execute("DELETE FROM cda_stages WHERE stage='attempt:ideology'")
    assert engine.submit(study, "ideology", used)["accepted"]


@pytest.mark.parametrize(("known", "orientation"), [("less", "resists"), ("unclear", "unclear")])
def test_attitudes_resist_or_support_only_when_power_is_known(project, revision, known, orientation):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    context = analyst.answer(engine.tasks(study)[0])
    context["power"]["groups"][0]["power"] = known
    context["power"]["orientation"] = orientation
    assert engine.submit(study, "context", context)["accepted"]
    ideology = analyst.answer(_until(engine, study, analyst, "ideology"))
    ideology["attitudes"][0]["orientation"] = "resists"
    ideology["arguments"] = [{"claim": "recuperar el orden", "warrant": "si hay peligro, hay que actuar", "orientation": "resists", "evidence": ideology["attitudes"][0]["evidence"]}]
    assert engine.submit(study, "ideology", ideology)["accepted"]
    stored = engine.stage(study, "ideology")
    assert {stored["attitudes"][0]["orientation"], stored["arguments"][0]["orientation"]} == {orientation}
    _complete(engine, study, analyst)
    assert ("*(resiste una dominación)*" in render(engine, study, "md").decode()) == (orientation == "resists")


def test_a_text_may_end_without_ideology_when_the_reason_is_given(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    answer = analyst.answer(_until(engine, study, analyst, "ideology")) | {"ideologies": []}
    assert not engine.submit(study, "ideology", answer)["accepted"]
    engine.db.execute("DELETE FROM cda_stages WHERE stage='attempt:ideology'")
    reason = "Un solo escrito no muestra qué más cree la asociación."
    assert engine.submit(study, "ideology", answer | {"no_ideology": reason})["accepted"]
    while (task := engine.tasks(study)[0]).id != "essay:ideologia":
        engine.submit(study, task.id, analyst.answer(task))
    assert reason in task.material
    _complete(engine, study, analyst)
    assert f"Con este texto no se puede establecer ninguna ideología. {reason}" in render(engine, study, "md").decode()


def test_an_ideology_belongs_to_a_group_and_rests_on_attitudes_that_survive(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    answer = analyst.answer(_until(engine, study, analyst, "ideology"))
    alone = [answer["ideologies"][0] | {"attitudes": ["otro asunto"]}]
    assert "comunitarismo" in engine.submit(study, "ideology", answer | {"ideologies": alone})["problems"][0]
    second = {"issue": "comercio", "content": "hay que ayudar a las tiendas", "evidence": answer["attitudes"][0]["evidence"]}
    answer["attitudes"].append(second)
    answer["ideologies"][0]["attitudes"].append("comercio")
    assert engine.submit(study, "ideology", answer)["accepted"]

    verdicts = analyst.answer(_until(engine, study, analyst, "challenge"))
    assert {"A1", "A2", "Q1", "Q4", "I1"} <= {v["id"] for v in verdicts["verdicts"]}
    for verdict in verdicts["verdicts"]:
        if verdict["id"] == "A1":
            verdict |= {"verdict": "revise", "revised": "convivencia: el orden ha de ser de todos"}
        elif verdict["id"] in {"A2", "Q4"}:
            verdict["verdict"] = "drop"
    assert engine.submit(study, "challenge", verdicts)["accepted"]
    kept = {item["id"]: item for item in engine.approved(study)}
    assert kept["I1"]["attitudes"] == ["convivencia"]
    while (task := engine.tasks(study)[0]).id != "essay:ideologia":
        engine.submit(study, task.id, analyst.answer(task))
    assert "el orden ha de ser de todos" in task.material
    assert "hay que ayudar a las tiendas" not in task.material
    _complete(engine, study, analyst)
    markdown = render(engine, study, "md").decode()
    assert "**La comparte:** vecinos asociados. **Se apoya en las actitudes sobre:** convivencia. Fuera de este texto no consta nada de ese grupo" in markdown
    assert "comercio: hay que ayudar a las tiendas — o" in markdown  # among the discarded, with its objection
    assert "- **Convivencia**: el orden ha de ser de todos" in markdown  # the corrected wording, under its label and without repeating it


def test_what_is_taken_as_known_and_the_way_to_the_global_idea_can_be_checked(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=1_500), mode="host")
    analyst = Analyst()
    answer = analyst.answer(_until(engine, study, analyst, "findings"))
    finding = answer["findings"][0]
    unsourced = finding | {"knowledge": [finding["knowledge"][0] | {"evidence": ""}]}
    first = answer["derivation"][0] | {"evidence": answer["derivation"][0]["evidence"][:1]}
    outcome = engine.submit(study, "findings", answer | {"derivation": [first], "findings": [unsourced, *answer["findings"][1:]]})
    assert not outcome["accepted"]
    assert len(outcome["problems"]) == 2
    assert "la tranquilidad se ha perdido" in outcome["problems"][1]
    assert engine.submit(study, "findings", answer)["accepted"]
    _complete(engine, study, analyst)
    markdown = render(engine, study, "md").decode()
    assert "**Da por sabido:** la tranquilidad se ha perdido. Se discute (la policía local). Fuente consultada: memoria anual." in markdown
    assert "- **Se integra en una acción mayor**: quejas y propuestas forman una llamada" in markdown
    assert "- **Conclusión**: el barrio volverá a ser lo que fue" in markdown


def test_manipulation_is_said_of_a_situation_that_has_been_described(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, study, analyst, "essay")
    answer = analyst.answer(task)
    accused = answer | {"text": answer["text"] + "\n\nEl texto manipula a quien lo lee."}
    assert "manipulation" in engine.submit(study, task.id, accused)["problems"][0]
    engine.db.execute("DELETE FROM cda_stages WHERE stage=?", (f"attempt:{task.id}",))
    described = {"speaker": "La asociación decide qué se publica.", "recipients": "Los vecinos no conocen los informes.", "interests": "Gana la asociación y pierden los recién llegados.",
                 "event": "La campaña contra el albergue.", "defence": "Haría falta conocer los informes técnicos.", "evidence": analyst._ids(task)[:1]}
    assert engine.submit(study, task.id, accused | {"manipulation": described})["accepted"]
    _complete(engine, study, analyst)
    assert "**Por qué se habla de manipulación:** La asociación decide qué se publica. Los vecinos no conocen los informes." in render(engine, study, "md").decode()
    # The word inside a quotation is not the writer's.
    assert not check_manipulation("El texto dice «manipulan».", None, known=set(), language="es")


def test_a_label_comes_back_and_an_explanation_passes(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    answer = analyst.answer(_until(engine, study, analyst, "findings"))
    explained, others = answer["findings"][0], answer["findings"][1:]

    def problems(**changes):
        return check_findings([explained | changes, *others], positions=engine._positions(study), actors={"los vecinos"}, language="es")

    assert not problems()
    label = {"relation": "Se refuerza con otros recursos.", "model": "Convence.", "society": "Favorece a unos y perjudica a otros."}
    assert len(problems(**label)) == 3
    # The other form is in another passage, and it exists.
    assert len(problems(relation=f"Se refuerza en [{explained['evidence'][0]}].")) == 1
    assert "P99.9" in problems(relation="Se refuerza en [P99.9].")[0]
    # Saying that no effect can be established is an answer too.
    assert not problems(society="No se puede establecer: el texto no dice a quién afecta.")
    assert not engine.submit(study, "findings", answer | {"findings": [explained | label, *others]})["accepted"]
    assert engine.submit(study, "findings", answer)["accepted"]


def test_the_examiner_and_the_writer_receive_the_whole_explanation(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    for kind in ("challenge", "essay"):
        material = _until(engine, study, analyst, kind).material
        finding = engine.stage(study, "findings")["findings"][0]
        assert all(finding[step] in material for step in ("relation", "model", "society"))
        other = re.search(r"P\d+\.\d+", finding["relation"])
        assert other and f"[{other[0]}] «" in material


def test_studies_from_before_the_three_steps_still_open(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    _until(engine, study, analyst, "ideology")
    old = engine.stage(study, "findings")
    for finding in old["findings"]:
        for step in ("relation", "model", "society"):
            finding.pop(step)
        finding["function"] = "Convierte una queja en defensa de todos."
    engine.save_stage(study, "findings", old)
    assert "Convierte una queja" in _until(engine, study, analyst, "challenge").material
    _complete(engine, study, analyst)
    assert "Convierte una queja en defensa de todos." in render(engine, study, "md").decode()


def test_a_rejected_proposition_leaves_the_tables(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    _complete(engine, study, Analyst())
    before = engine.tables(study)["coding"]["propositions"]
    pid = engine.propositions(study)[0]["id"]
    engine.update_proposition(study, pid, by="page", review="rejected", note="No es una proposición")
    assert engine.tables(study)["coding"]["propositions"] == before - 1
    edited = engine.update_proposition(study, "P1.2", by="page", changes={"category": "goals", "quote": "cambiada"})
    assert edited["category"] == "goals"
    assert edited["quote"] != "cambiada"
    engine.reopen(study, "ideology")
    assert engine.tasks(study)[0].kind == "ideology"


def test_two_codings_that_differ_in_devices_say_so():
    def coded(i, device="irony", trigger="siempre ha sido", shift=0):
        return {"start": 10 * i, "end": 10 * i + 8, "voice": "author" if i % 2 else "quoted", "act": "assertion", "category": "goals", "square": "none",
                "actors": [{"name": "Vecinos", "side": "us" if i % 2 else "them", "evaluation": i % 3 - 1 + shift}], "devices": [{"code": "metaphor"}, {"code": device}],
                "implicit": [{"trigger": trigger, "kind": "presupposition"}], "topos": {"name": "danger"} if i % 2 else None}

    def rows(second):
        compared = coding_consistency([([coded(i) for i in range(6)], second)])
        assert compared is not None
        return {r["field"]: r for r in compared["categories"]}

    found = rows([coded(i, "irony" if i < 3 else "detail", "Siempre") for i in range(6)])
    # Nine of the fifteen devices that one coding or the other pointed out.
    assert found["devices"] == {"field": "devices", "n": 15, "percent": 0.6, "alpha": None, "ac1": None, "shared": True}
    assert {field: r["percent"] for field, r in found.items() if field != "devices"} == dict.fromkeys(
        ("voice", "act", "category", "square", "topos", "actors", "side", "evaluation", "implicit"), 1.0)
    # An evaluation one step away is a disagreement, but not as large as the opposite one.
    near, far = (rows([coded(i, shift=shift if i < 3 else 0) for i in range(6)])["evaluation"] for shift in (1, 3))
    assert near["percent"] == far["percent"] == 0.5
    assert near["alpha"] > far["alpha"]
    # Studies made before have only the first four codes of the second coding.
    old = [{k: v for k, v in coded(i).items() if k in {"start", "end", "voice", "act", "category", "square"}} for i in range(6)]
    assert list(rows(old)) == ["voice", "act", "category", "square"]


def test_a_correction_keeps_what_the_analyst_had_coded(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=1_500), mode="api")
    _until(engine, study, Analyst(), "consolidation")
    stability = engine.consistency(study)
    assert stability is not None
    segment = next(s["ordinal"] for s in engine.segments(study) if engine.stage(study, f"recode:{s['ordinal']}"))
    pid = f"P{segment + 1}.1"
    before = {p["id"]: p for p in engine.propositions(study)}[pid]
    for number in range(1, 4):
        engine.update_proposition(study, f"P{segment + 1}.{number}", by="page", changes={"devices": [], "voice": "quoted"})
    after = {p["id"]: p for p in engine.propositions(study)}[pid]
    assert (after["devices"], after["voice"], after["quote"]) == ([], "quoted", before["quote"])
    assert (after["original"]["devices"], after["original"]["voice"]) == (before["devices"], "author")
    assert engine.consistency(study) == stability
    # A second correction does not pass for the original.
    engine.update_proposition(study, pid, by="page", changes={"voice": "denied"})
    assert {p["id"]: p for p in engine.propositions(study)}[pid]["original"]["voice"] == "author"
    assert "Qué se corrigió: Voz, 3; Recursos, 3." in render(engine, study, "md").decode()
    # An earlier version corrected without keeping anything: nothing is made up.
    other = f"P{segment + 1}.5"
    engine.db.execute("UPDATE cda_propositions SET review='edited' WHERE ordinal=?", (segment * 1000 + 5,))
    assert "original" not in engine.update_proposition(study, other, by="page", changes={"voice": "denied"})


@pytest.mark.parametrize("changes", [
    {"devices": [{"code": "metaphor", "form": "marea humana", "function": "asusta"}]},
    {"devices": [{"code": "metaphor", "form": "barrio", "function": ""}]},
    {"implicit": [{"content": "Antes había orden", "trigger": "de nuevo", "kind": "presupposition"}]},
    {"topos": {"name": "danger", "data": "hay peligro", "warrant": "", "conclusion": "actuar"}},
])
def test_a_person_cannot_attribute_to_the_text_what_it_does_not_say(project, revision, changes):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    _until(engine, study, Analyst(), "consolidation")
    before = engine.propositions(study)[0]
    with pytest.raises(LocalizedError) as raised:
        engine.update_proposition(study, "P1.1", by="page", changes=changes)
    assert raised.value.key == "cda.unfounded"
    assert engine.propositions(study)[0] == before
    literal = {"devices": [{"code": "metaphor", "form": "Barrio", "function": "reúne a todos"}], "implicit": [{"content": "Antes también", "trigger": "SIEMPRE", "kind": "presupposition"}],
               "topos": {"name": "danger", "warrant": "si hay peligro, hay que actuar", "conclusion": "actuar"}}
    stored = engine.update_proposition(study, "P1.1", by="page", changes={k: literal[k] for k in changes})
    assert all(stored[k] != before[k] for k in changes)


def test_a_trigger_that_is_not_in_the_text_is_not_kept(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    task = _until(engine, study, analyst, "segment")
    answer = analyst.answer(task)
    answer["propositions"][0]["implicit"] = [{"content": "Antes también lo era", "trigger": trigger, "kind": "presupposition"} for trigger in ("siempre", "todavía", "")]
    engine.submit(study, task.id, answer)
    kept = engine.propositions(study)[0]["implicit"]
    assert [(i["content"], i["trigger"]) for i in kept] == [("Antes también lo era", trigger) for trigger in ("siempre", "", "")]
    assert engine.segments(study)[0]["triggers_dropped"] == 1


def test_studies_survive_until_they_or_their_document_are_deleted(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(), mode="host")
    assert [s["id"] for s in engine.studies()] == [study]
    engine.delete(study)
    assert engine.studies() == []
    with pytest.raises(LocalizedError):
        engine.tasks(study)


def test_instructions_can_be_edited_and_restored(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(), mode="host")
    engine.set_instruction("context", "es", "Atiende sobre todo al género.")
    assert "Atiende sobre todo al género." in engine.tasks(study)[0].instructions
    engine.set_instruction("context", "es", None)
    assert "Atiende sobre todo al género." not in engine.tasks(study)[0].instructions


def test_the_runner_completes_a_study_in_parallel_and_recovers_from_bad_answers(project, revision, monkeypatch):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=1_500), mode="api")
    analyst = Analyst()
    broken = {"left": 2}

    def complete(system: str, prompt: str) -> str:
        assert system
        if broken["left"]:
            broken["left"] -= 1
            return "no puedo"
        task = next(t for t in engine_tasks if prompt.startswith(t.prompt))
        return "```json\n" + json.dumps(analyst.answer(task), ensure_ascii=False) + "\n```"

    engine_tasks: list[Task] = []
    build = engine.task

    def remember(study_id, task_id):
        engine_tasks.append(build(study_id, task_id))
        return engine_tasks[-1]

    monkeypatch.setattr(engine, "task", remember)
    StudyRunner(engine, complete, parallel=3).run(study)
    assert engine.study(study)["status"] == "done"
    assert engine.consistency(study) is not None
    assert all(engine.stage(study, f"essay:{key}") for key, *_ in SECTIONS)


def test_a_part_that_cannot_be_read_leaves_its_reason(project, monkeypatch):
    engine = StudyEngine(project)
    project.import_text("largo.txt", "\n\n".join(PARAGRAPHS * 10))
    revision = project.db.execute("SELECT id FROM document_revisions").fetchone()["id"]
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=1_500), mode="api")
    analyst, tasks, build = Analyst(), [], engine.task
    wrong = {"segment:0": ModelResponseError("Gemini blocked the prompt under a safety policy"), "segment:1": "Lo siento, no puedo ayudar con este texto.",
             "segment:2": ModelProviderError("provider connection failed")}

    def complete(role, prompt):
        answer = wrong.get(tasks[-1].id)
        if isinstance(answer, Exception):
            raise answer
        return answer or json.dumps(analyst.answer(tasks[-1]), ensure_ascii=False)

    monkeypatch.setattr(engine, "task", lambda *where: tasks.append(build(*where)) or tasks[-1])
    StudyRunner(engine, complete, parallel=1).run(study)
    progress = engine.progress(study)
    assert (engine.study(study)["status"], progress["done"]) == ("done", progress["total"])
    failed = [s for s in engine.segments(study) if s["status"] == "failed"]
    assert [s["failure"]["reason"] for s in failed] == ["refusal", "format", "connection"]
    # The second coding would have had nothing to be compared with.
    assert [t.id for t in tasks if t.kind == "recode"] == ["recode:3"]
    markdown = render(engine, study, "md").decode()
    assert "**: el modelo se negó a responder. Gemini blocked the prompt under a safety policy." in markdown
    assert "«Lo siento, no puedo ayudar con este texto.»" in markdown
    # Studies made before do not have the reason.
    project.db.execute("UPDATE cda_segments SET payload_json=json_remove(payload_json,'$.failure')")
    assert render(engine, study, "md").decode().count("**: no consta el motivo.") == 3


def test_the_report_says_which_model_read_and_how_many_requests_it_took(project, revision, monkeypatch):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000, double_coding=False), mode="api")
    analyst, tasks, build = Analyst(), [], engine.task

    class Model:
        def __init__(self):
            self.reader = {"mode": "api", "provider": "proveedor", "model": "modelo-9", "settings": {"reasoning": "high", "max_tokens": 16_000}}
            self.bad = ["no puedo", "{}"]

        def __call__(self, system, prompt):
            return self.bad.pop(0) if self.bad else json.dumps(analyst.answer(tasks[-1]), ensure_ascii=False)

    monkeypatch.setattr(engine, "task", lambda *where: tasks.append(build(*where)) or tasks[-1])
    StudyRunner(engine, Model(), parallel=1).run(study)
    markdown = render(engine, study, "md").decode()
    # Twelve tasks, an answer that could not be read and another that came back.
    assert "Cada petición fue independiente, sin memoria de las demás. Peticiones: 14. Respuestas devueltas para corregir: 1. Peticiones sin respuesta válida: 1." in markdown
    assert "Modelo: modelo-9, de proveedor. Ajustes: reasoning high, max_tokens 16000. Versión del programa: " in markdown
    assert "Nadie ha revisado en la página las proposiciones." in markdown
    assert "Instrucciones: las que trae el programa, sin cambios." in markdown


def test_a_saved_preset_declares_the_settings_it_really_used(tmp_path, monkeypatch):
    with Project.init(tmp_path / "p") as project:
        project.save_credential_reference(CredentialReference("anthropic", "mine", "DL_TEST_KEY"))
        project.save_model_preset(ModelPreset("lector", "anthropic", "mine", "modelo-9", parameters={"max_tokens": 900}))
    monkeypatch.setattr(execution, "execute_model_preset_stream", lambda *args, **kwargs: iter(["{", "}"]))
    complete = ProviderCompletion(tmp_path / "p", "lector")
    assert complete("papel", "tarea") == "{}"
    assert complete.reader == {"mode": "api", "provider": "anthropic", "model": "modelo-9", "settings": {"max_tokens": 16_000}}


def test_a_study_from_before_this_record_says_that_there_is_none(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    _until(engine, study, analyst, "ideology")
    engine.db.execute("DELETE FROM cda_stages WHERE stage IN ('readers', 'instructions')")
    assert "de esa parte no consta" in render(engine, study, "md").decode()
    _complete(engine, study, analyst)
    markdown = render(engine, study, "md").decode()
    assert "de esa parte no consta" in markdown
    assert "Un asistente conectado leyó el texto" in markdown


def test_reviews_on_the_page_are_counted_apart_from_those_an_assistant_records(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    _until(engine, study, Analyst(), "consolidation")
    total = len(engine.propositions(study))
    engine.update_proposition(study, "P1.1", by="assistant", review="accepted")
    assert "Nadie ha revisado en la página" in render(engine, study, "md").decode()
    engine.update_proposition(study, "P1.2", by="page", changes={"category": "goals"})
    engine.update_proposition(study, "P1.3", by="page", review="rejected")
    engine.update_proposition(study, "P1.3", by="assistant", note="Una nota no es una decisión.")
    engine.db.execute("UPDATE cda_propositions SET review='accepted' WHERE ordinal=4")  # as older versions stored it
    markdown = render(engine, study, "md").decode()
    assert f"Una persona revisó 2 de {total} proposiciones en la página, con la codificación del modelo a la vista (aceptadas, 0; corregidas, 1; rechazadas, 1)." in markdown
    assert f"El asistente anotó la revisión de 1 de {total} proposiciones (aceptadas, 1;" in markdown
    assert f"De la revisión de 1 de {total} proposiciones no consta" in markdown
    assert "Nadie ha revisado en la página" not in markdown


def test_modified_instructions_are_annexed_as_they_were_when_followed(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000), mode="host")
    analyst = Analyst()
    modified = "Lee despacio.\n\n- Cita [P1.1] **sin** cambiarla."
    engine.submit(study, "context", analyst.answer(engine.tasks(study)[0]))
    engine.set_instruction("coding", "es", modified)
    engine.set_instruction("role", "es", "Eres analista.")
    _until(engine, study, analyst, "consolidation")
    for name in ("coding", "role"):
        engine.set_instruction(name, "es", None)
    _complete(engine, study, analyst)
    markdown = render(engine, study, "md").decode()
    assert "que el investigador modificó: Papel del analista (solo en una parte), Codificación del texto. Su texto completo está en el anexo." in markdown
    assert modified in markdown
    assert f"<pre>{modified}</pre>" in render(engine, study, "html").decode()
    with ZipFile(io.BytesIO(render(engine, study, "docx"))) as archive:
        assert "- Cita [P1.1] **sin** cambiarla." in "".join(fromstring(archive.read("word/document.xml")).itertext())
    with pymupdf.open("pdf", render(engine, study, "pdf")) as document:
        assert "Lee despacio." in "".join(str(sheet.get_text()) for sheet in document)


@pytest.mark.parametrize("answer", ['{"a": 1}', 'Aquí está:\n```json\n{"a": 1}\n```', '{"a":\n 1} gracias'])
def test_json_is_found_inside_an_answer(answer):
    assert parse_json(answer) == {"a": 1}


def test_quotations_ignore_spacing_but_not_words():
    annotated = annotate_text("El pro-\ngrama defiende la  libertad de\nelegir. Nada más.", language="es")
    size = len(annotated.tokens)
    assert locate(annotated, 0, size, "defiende la libertad de elegir") is not None
    assert locate(annotated, 0, size, "defiende la libertad de elegi") is None
    assert locate(annotated, 0, size, "defiende la igualdad de elegir") is None


def test_a_repeated_sentence_is_found_where_the_reader_is():
    annotated = annotate_text("Queremos orden. Luego hablamos de otra cosa. Queremos orden.", language="es")
    size = len(annotated.tokens)
    first = locate(annotated, 0, size, "Queremos orden")
    assert first is not None
    second = locate(annotated, 0, size, "Queremos orden", first[1])
    assert second is not None
    assert second[0] > first[0]
    assert locate(annotated, 0, size, "Luego hablamos", size) is not None


def test_the_report_opens_in_every_format(project, revision):
    engine = StudyEngine(project)
    study = engine.create("Barrio <1>", [revision], StudyConfig(segment_chars=1_500, hypothesis="Es clasista"), mode="api")
    _complete(engine, study, Analyst())
    page = render(engine, study, "html").decode()
    assert "Barrio &lt;1&gt;" in page
    assert set(re.findall(r'href="#(P[\d.]+)"', page)) <= set(re.findall(r'id="(P[\d.]+)"', page))
    markdown = render(engine, study, "md").decode()
    assert "## Actores y agencia" in markdown
    assert "Es clasista" in markdown
    assert "| Recursos | " in markdown
    assert "el acuerdo es la parte en común" in markdown
    # Who has power over whom comes first, and where each fact of the context comes from.
    assert "Los recién llegados: menos poder que quien habla, sin posibilidad de responder en el mismo sitio." in markdown
    assert "**Orientación:** sostiene una dominación. Habla de quien no puede contestar." in markdown
    assert "| Norma que lo protege | habla en nombre del barrio | lo aportó el investigador: notas |" in markdown
    # Each finding is told as an explanation, with what speaks against it.
    assert "Quien lee da por sabido que todo el barrio piensa lo mismo. Ganan los vecinos" in markdown
    assert "**Objeción más fuerte:** o." in markdown
    with ZipFile(io.BytesIO(render(engine, study, "docx"))) as archive:
        for name in archive.namelist():
            fromstring(archive.read(name))
        assert "Actores y agencia" in archive.read("word/document.xml").decode()
    with pymupdf.open("pdf", render(engine, study, "pdf")) as document:
        assert document.page_count > 2
        assert "Actores y agencia" in "".join(str(sheet.get_text()) for sheet in document)


def test_a_study_in_english_uses_no_spanish(project):
    project.import_text("speech.txt", "\n\n".join(["Our town was built by hard-working families. They were ignored by the council."] * 12))
    revision = project.db.execute("SELECT id FROM document_revisions").fetchone()["id"]
    engine = StudyEngine(project)
    study = engine.create("Town", [revision], StudyConfig(language="en"), mode="host")
    task = engine.tasks(study)[0]
    assert "Write the content in English" in task.output
    engine.submit(study, "context", Analyst().answer(task))
    prompt = engine.tasks(study)[0].prompt
    assert "Text to code" in prompt
    assert not re.search(r"\b(segmento|voz pasiva|agencia y voz|contexto)\b", prompt, re.IGNORECASE)


def test_deleting_a_document_deletes_its_studies_and_annotations(project, revision):
    other = project.import_text("otro.txt", "El alcalde defiende el mercado. Los comerciantes celebran la apertura. " * 5)[1]
    engine = StudyEngine(project)
    study = engine.create("Barrio", [revision], StudyConfig(segment_chars=12_000, reference_ids=[other]), mode="host")
    kept = engine.create("Otro", [other], StudyConfig(), mode="host")
    _complete(engine, study, Analyst())
    research = project.create_research_project("P")
    for rid in (other, revision):
        document = project.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (rid,)).fetchone()[0]
        project.add_document_to_research_project(research, document)
    first, second = (project.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (r,)).fetchone()[0] for r in (revision, other))
    project.delete_document_from_research_project(research, first)
    assert [s["id"] for s in engine.studies()] == [kept]
    for table in ("cda_propositions", "cda_stages"):
        assert not project.db.execute(f"SELECT 1 FROM {table} WHERE study_id=?", (study,)).fetchone()
    assert not project.db.execute("SELECT 1 FROM linguistic_annotations WHERE revision_id=?", (revision,)).fetchone()
    project.delete_document_from_research_project(research, second)
    assert engine.studies() == []
