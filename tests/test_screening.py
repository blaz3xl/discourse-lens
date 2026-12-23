"""The screen: twelve answers, each with its evidence, and what can be learned from them."""

import json
import threading

import pytest

from discourselens import Project
from discourselens.cda.screening import CONTEXTUAL, ITEMS, Screenings, material
from discourselens.linguistics.annotate import annotate_revision, annotate_text
from discourselens.locales import LocalizedError, catalog, languages

TEXT = "Los extranjeros viven de las ayudas. Nosotros pagamos cada mes. El Gobierno mira hacia otro lado mientras el barrio se hunde."


@pytest.fixture
def project(tmp_path):
    with Project.init(tmp_path / "p") as project:
        yield project


def _answers(score=0, **changes):
    quote = "Los extranjeros viven de las ayudas"
    rows = {item: {"item": item, "score": score, "quote": quote if score else "", "note": ""} for item in ITEMS}
    for item, change in changes.items():
        rows[item] |= change
    return list(rows.values())


def _new(project, name="a", rater="Ana", body=TEXT):
    revision = project.import_text(name, body)[1]
    screenings = Screenings(project)
    return screenings, revision, screenings.create(revision, rater=rater, mode="person", language="es")


def test_the_texts_cover_every_question():
    for language in languages():
        assert set(catalog(language, "screening")["items"]) == set(ITEMS)
    assert CONTEXTUAL < set(ITEMS)


def test_points_need_a_literal_quotation(project):
    screenings, _, sid = _new(project)
    result = screenings.save(sid, _answers(groups={"score": 2, "quote": "los extranjeros viven de las AYUDAS"},
                                           blame={"score": 1, "quote": "los extranjeros nos roban"},
                                           loaded={"score": 1}, voices={"score": 2, "note": "No habla ningún extranjero."},
                                           power={"score": 1}, abstraction={"score": None}))
    assert result["status"] == "draft"
    assert {(p["item"], p["problem"]) for p in result["problems"]} == {
        ("blame", "quote"), ("loaded", "no_quote"), ("power", "no_note"), ("abstraction", "no_note")}
    first = result["answers"][0]
    assert first["location"] == "§ 1"
    assert first["start"] == 0
    assert (result["score"], result["maximum"], result["applicable"]) == (7, 22, 11)
    assert all("{" not in line for line in screenings.problems_text(result["problems"], "en"))


def test_a_complete_screen_and_a_partial_one(project):
    screenings, _, sid = _new(project)
    assert screenings.save(sid, _answers()[:5])["status"] == "draft"
    done = screenings.save(sid, _answers(1))
    assert done["status"] == "complete"
    assert (done["score"], done["maximum"], done["comparable"]) == (12, 24, True)
    many = screenings.save(sid, [a | ({"score": None, "note": "no"} if i < 5 else {}) for i, a in enumerate(_answers())])
    assert many["status"] == "complete"
    assert not many["comparable"]


@pytest.mark.parametrize("bad", [{"score": 3}, {"score": -1}, {"score": "mucho"}, {"score": [1]}, {"quote": {"a": 1}}, {"quote": "x" * 3000}])
def test_impossible_answers_are_refused(project, bad):
    screenings, _, sid = _new(project)
    with pytest.raises(LocalizedError):
        screenings.save(sid, _answers(groups=bad))


def test_a_model_corrects_its_quotations(project):
    screenings, _, sid = _new(project)
    prompts = []

    def complete(system, prompt):
        prompts.append(prompt)
        assert system
        good = len(prompts) > 1
        return "Aquí está: " + json.dumps({"answers": _answers(threat={"score": 1, "quote": "el barrio se hunde" if good else "inventado del todo"})})

    screenings.run(sid, complete)
    assert screenings.get(sid)["status"] == "complete"
    assert len(prompts) == 2
    assert TEXT[:30] in prompts[0]
    assert "inventado del todo" in prompts[1]
    assert all(item in prompts[0] for item in ITEMS)


def test_what_a_model_cannot_prove_stays_open(project):
    screenings, _, sid = _new(project)
    screenings.run(sid, lambda system, prompt: json.dumps({"answers": _answers(threat={"score": 1, "quote": "inventado del todo"})}))
    row = screenings.get(sid)
    assert (row["status"], [p["item"] for p in row["problems"]]) == ("draft", ["threat"])
    screenings.run(sid, lambda system, prompt: "no puedo")
    assert screenings.get(sid)["status"] == "error"
    assert screenings.get(sid)["error"]
    stopped = threading.Event()
    stopped.set()
    screenings.run(sid, lambda system, prompt: pytest.fail("called"), stopped)


def test_order_agreement_and_cut_off(project):
    screenings = Screenings(project)
    revisions = [project.import_text(f"t{n}", TEXT)[1] for n in range(20)]
    for n, revision in enumerate(revisions):
        for rater, extra in (("Ana", 0), ("Luis", n % 2)):
            sid = screenings.create(revision, rater=rater, mode="person", language="es")
            level = n // 2 + extra
            quote = {"score": 1, "quote": "Nosotros pagamos cada mes", "note": ""}
            screenings.save(sid, [a | (quote if i < level else {}) for i, a in enumerate(_answers())])
        if n == 18:
            assert screenings.calibration()["curve"] is None
        screenings.set_verdict(revision, n >= 10)
    rows = screenings.all()
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    agreement = screenings.agreement()
    assert agreement
    assert agreement["texts"] == 20
    assert agreement["raters"] == ["Ana", "Luis"]
    assert 0.7 < agreement["overall"]["alpha"] < 1
    assert agreement["mean_gap"] == 0.5
    curve = screenings.calibration()["curve"]
    assert curve["auc"] == 1
    screenings.set_verdict(revisions[0], None)
    assert screenings.calibration()["not_worth"] == 9


def test_a_revised_model_screen_is_nobodys_judgement(project):
    screenings, revision, mine = _new(project)
    screenings.save(mine, _answers(1, abstraction={"score": 0, "quote": ""}))
    model = screenings.create(revision, rater="modelo", mode="api", language="es")
    screenings.save(model, _answers())
    agreement = screenings.agreement()
    assert agreement is not None and agreement["raters"] == ["Ana", "modelo"]
    assert screenings.save(model, _answers(), by_person=True)["mode"] == "api"
    assert screenings.save(model, _answers(groups={"score": 1, "quote": "Los extranjeros viven de las ayudas"}), by_person=True)["mode"] == "revised"
    assert screenings.agreement() is None
    screenings.run(model, lambda system, prompt: json.dumps({"answers": _answers()}))
    assert screenings.get(model)["mode"] == "api"


def test_the_last_screen_of_a_rater_counts(project):
    screenings, revision, first = _new(project)
    screenings.save(first, _answers(2))
    for rater in ("Ana", "Luis"):
        screenings.save(screenings.create(revision, rater=rater, mode="person", language="es"), _answers())
    agreement = screenings.agreement()
    assert agreement is not None and agreement["mean_gap"] == 0


def test_long_texts_show_a_regular_sample(project):
    text = annotate_text("\n\n".join(f"Párrafo {n}. " + "La ciudad crece y cambia cada año un poco más. " * 12 for n in range(300)), language="es")
    body, shown = material(text)
    assert 0.2 < shown < 0.6
    assert len(body) < 75_000
    assert "Párrafo 0." in body
    assert "Párrafo 28" in body
    screenings, revision, _ = _new(project)
    assert catalog("en", "messages")["screening.sampled"][:20] not in screenings.task(revision, "en")


def test_deleting_a_document_deletes_its_screens(project):
    screenings, revision, sid = _new(project)
    document = project.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (revision,)).fetchone()[0]
    assert annotate_revision(project, revision)
    home = str(project.list_research_projects()[0]["id"])
    project.add_document_to_research_project(home, document)
    project.delete_document_from_research_project(home, document)
    assert screenings.all() == []
    with pytest.raises(LocalizedError):
        screenings.get(sid)
