"""The screen: answers with their evidence, who is attacked and on what ground, and how far the total can be trusted."""

import json
import math
import threading

import pytest

from discourselens import Project
from discourselens.cda import screening
from discourselens.cda.screening import (
    BANDS,
    CANDIDATES,
    CONTEXTUAL,
    FORMS,
    ITEMS,
    QUESTIONS,
    RELATIONS,
    STUDY,
    VOICES,
    Screenings,
    margin,
    material,
    profile,
)
from discourselens.linguistics.annotate import annotate_revision, annotate_text
from discourselens.linguistics.outcomes import cutoff_keeping
from discourselens.linguistics.stats import measurement_error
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
    return [({"target": "Los extranjeros", "form": "racism", "voice": "author"} if row["score"] else {}) | row for row in rows.values()]


def _less(*targets):
    return [{"target": target, "relation": "less", "reason": "No pueden votar.", "place": "España", "date": "2024"} for target in targets or ("Los extranjeros",)]


def _new(project, name="a", rater="Ana", body=TEXT):
    revision = project.import_text(name, body)[1]
    screenings = Screenings(project)
    return screenings, revision, screenings.create(revision, rater=rater, mode="person", language="es")


def test_the_texts_cover_every_question():
    for language in languages():
        texts = catalog(language, "screening")
        assert set(texts["items"]) == set(QUESTIONS[1]) | set(ITEMS)
        assert [tuple(texts[group]) for group in ("forms", "speakers", "relations", "directions", "bands")] == [FORMS, VOICES, RELATIONS, RELATIONS, BANDS]
        assert set(texts["look"]) == set(FORMS) - {"political", "none"} and all(len(questions) == 2 for questions in texts["look"].values())
    assert set(CANDIDATES) < set(ITEMS) and "power" not in ITEMS and "voices" in CONTEXTUAL


def test_points_need_a_literal_quotation(project):
    screenings, _, sid = _new(project)
    result = screenings.save(sid, _answers(groups={"score": 2, "quote": "los extranjeros viven de las AYUDAS"},
                                           blame={"score": 1, "quote": "los extranjeros nos roban"},
                                           loaded={"score": 1}, voices={"score": 2, "note": "No habla ningún extranjero."},
                                           abstraction={"score": None}), _less())
    assert result["status"] == "draft"
    assert {(p["item"], p["problem"]) for p in result["problems"]} == {("blame", "quote"), ("loaded", "no_quote"), ("abstraction", "no_note")}
    first = result["answers"][0]
    assert first["location"] == "§ 1"
    assert first["start"] == 0
    assert (result["score"], result["maximum"], result["applicable"]) == (6, 20, 10)
    assert all("{" not in line for line in screenings.problems_text(result["problems"], "en"))


def test_a_complete_screen_and_a_partial_one(project):
    screenings, _, sid = _new(project)
    assert screenings.save(sid, _answers()[:5])["status"] == "draft"
    done = screenings.save(sid, _answers(1), _less())
    assert done["status"] == "complete"
    assert (done["score"], done["maximum"], done["comparable"]) == (11, 22, True)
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
        return "Aquí está: " + json.dumps({"answers": _answers(threat={"score": 1, "quote": "el barrio se hunde" if good else "inventado del todo"}), "relations": _less()})

    screenings.run(sid, complete)
    assert screenings.get(sid)["status"] == "complete"
    assert len(prompts) == 2
    assert TEXT[:30] in prompts[0]
    assert "inventado del todo" in prompts[1]
    assert all(item in prompts[0] for item in ITEMS)


def test_what_a_model_cannot_prove_stays_open(project):
    screenings, _, sid = _new(project)
    screenings.run(sid, lambda system, prompt: json.dumps({"answers": _answers(threat={"score": 1, "quote": "inventado del todo"}), "relations": _less()}))
    row = screenings.get(sid)
    assert (row["status"], [p["item"] for p in row["problems"]]) == ("draft", ["threat"])
    screenings.run(sid, lambda system, prompt: json.dumps({"answers": _answers(), "relations": "nada"}))
    assert screenings.get(sid)["status"] == "error"
    screenings.run(sid, lambda system, prompt: "no puedo")
    assert screenings.get(sid)["status"] == "error"
    assert screenings.get(sid)["error"]
    stopped = threading.Event()
    stopped.set()
    screenings.run(sid, lambda system, prompt: pytest.fail("called"), stopped)


def test_order_agreement_and_cut_off(project, monkeypatch):
    screenings = Screenings(project)
    revisions = [project.import_text(f"t{n}", TEXT)[1] for n in range(20)]
    for n, revision in enumerate(revisions):
        for rater, extra in (("Ana", 0), ("Luis", n % 2)):
            sid = screenings.create(revision, rater=rater, mode="person", language="es")
            level = n // 2 + extra
            quote = {"score": 1, "quote": "Nosotros pagamos cada mes", "note": "", "target": "nobody", "voice": "author"}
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
    assert agreement["lowest"] <= agreement["median"] <= agreement["highest"] and agreement["median"] > 0.5
    assert (agreement["mean_gap"], agreement["scale"]) == (0.5, 22)
    assert agreement["total"]["bias"] == 0.5 and agreement["total"]["limits"][0] < 0 < agreement["total"]["limits"][1]
    assert screenings.error() | {"source": "study", "difference": 5, "shared": 20} == screenings.error()
    monkeypatch.setattr(screening, "MIN_MEASURED", 20)
    own = screenings.error()
    assert (own["source"], own["raters"], own["texts"]) == ("own", ["Ana", "Luis"], 20)
    assert own["difference"] == math.ceil(agreement["total"]["difference"]) and own["sem"] == round(agreement["total"]["sem"], 2)
    calibration = screenings.calibration()
    assert calibration["curve"]["auc"] == 1
    assert calibration["careful"]["cut"] == 5 and calibration["careful"]["sensitivity"] == 1
    screenings.set_verdict(revisions[0], None)
    assert screenings.calibration()["not_worth"] == 9


def test_a_revised_model_screen_is_nobodys_judgement(project):
    screenings, revision, mine = _new(project)
    screenings.save(mine, _answers(1, abstraction={"score": 0, "quote": ""}), _less())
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
    screenings.save(first, _answers(2), _less())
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


def test_who_is_attacked_on_what_ground_and_in_whose_voice(project):
    screenings, _, sid = _new(project)
    quote = {"score": 1, "quote": "Los extranjeros viven de las ayudas"}
    given = screenings.save(sid, _answers(
        groups=quote | {"target": "", "form": "", "voice": ""}, blame=quote | {"crossing": "racism"}, threat=quote | {"form": "envidia"},
        loaded=quote | {"target": "Nobody", "form": "racism", "crossing": "class"}, voices={"score": 0, "target": "los vecinos", "form": "class", "voice": "author"}), _less())
    assert {(p["item"], p["problem"]) for p in given["problems"]} == {
        ("groups", "no_target"), ("groups", "no_form"), ("groups", "no_voice"), ("blame", "crossing"), ("threat", "no_form")}
    kept = {a["item"]: a for a in given["answers"]}
    assert [kept["loaded"][k] for k in ("target", "form", "crossing")] == ["nobody", "none", ""]
    assert [kept["voices"][k] for k in ("target", "form", "voice")] == ["", "", ""]
    lines = screenings.problems_text(given["problems"], "es")
    assert any("racism, sexism" in line for line in lines) and any("author, accepted, rejected" in line for line in lines)


def test_the_power_of_each_group_is_asked_once(project):
    screenings, _, sid = _new(project)
    quote = {"score": 1, "quote": "Los extranjeros viven de las ayudas"}
    answers = _answers(groups=quote, blame=quote | {"target": "los EXTRANJEROS"}, opposition=quote | {"target": "El Gobierno", "form": "political"})
    given = screenings.save(sid, answers)
    assert [(p["target"], p["problem"]) for p in given["problems"]] == [("Los extranjeros", "no_relation"), ("El Gobierno", "no_relation")]
    halfway = [{"target": "los extranjeros", "relation": "less"}, {"target": "el gobierno", "relation": "equal"}, {"target": "Otros", "relation": "less"}]
    given = screenings.save(sid, answers, halfway)
    assert [(p["target"], p["problem"]) for p in given["problems"]] == [("Los extranjeros", f"no_{name}") for name in ("reason", "place", "date")]
    assert [r["target"] for r in given["relations"]] == ["Los extranjeros", "El Gobierno"]
    assert screenings.save(sid, answers, [halfway[0] | {"relation": "unknown"}, halfway[1]])["status"] == "complete"
    explained = [_less()[0], halfway[1] | {"relation": "more"}]
    assert {p["problem"] for p in screenings.save(sid, answers, explained)["problems"]} == {"no_reason", "no_place", "no_date"}
    assert all("{" not in line for line in screenings.problems_text(given["problems"], "es"))


def test_what_is_quoted_to_be_rejected_adds_nothing(project):
    screenings, _, sid = _new(project)
    quote = {"score": 2, "quote": "Los extranjeros viven de las ayudas"}
    done = screenings.save(sid, _answers(negative_traits=quote | {"voice": "rejected"}, groups={"score": 0, "target": "Los extranjeros", "form": "racism", "voice": "rejected"}))
    assert (done["status"], done["score"], done["denounces"], done["relations"]) == ("complete", 0, 2, [])
    assert done["profile"] == {"directions": {name: [] for name in RELATIONS}, "forms": [], "loose": []}


def test_questions_on_trial_stay_out_of_the_total(project):
    screenings, _, sid = _new(project)
    quote = {"score": 2, "quote": "Nosotros pagamos cada mes"}
    done = screenings.save(sid, _answers(praise=quote | {"target": "las madres", "form": "sexism"}, denial=quote), [*_less("las madres"), *_less()])
    assert (done["status"], done["score"], done["maximum"], done["central"]) == ("complete", 0, 22, 0)
    assert done["profile"]["forms"] == ["racism", "sexism"] and not any(done["profile"]["directions"].values())


def test_the_profile_shows_each_form_by_the_power_of_its_target():
    rows = [("groups", 1, "racism", "", "Ellos"), ("threat", 2, "racism", "sexism", "Ellas"), ("blame", 2, "racism", "", "Ellos"),
            ("loaded", 1, "political", "", "El Gobierno"), ("voices", 1, "none", "", "nobody"), ("opposition", 1, "class", "", "Los ricos")]
    answers = [{"item": item, "score": score, "form": form, "crossing": crossing, "target": target, "voice": "author"} for item, score, form, crossing, target in rows]
    relations = [{"target": "ellos", "relation": "less"}, {"target": "Ellas", "relation": "less"}, {"target": "El Gobierno", "relation": "equal"},
                 {"target": "Los ricos", "relation": "more"}]
    found = profile(answers, relations)
    assert found["directions"] == {
        "less": [{"form": "racism", "band": "organises", "items": ["groups", "threat", "blame"]}, {"form": "sexism", "band": "repeated", "items": ["threat"]}],
        "equal": [{"form": "political", "band": "isolated", "items": ["loaded"]}],
        "more": [{"form": "class", "band": "isolated", "items": ["opposition"]}], "unknown": []}
    assert (found["forms"], found["loose"]) == (["racism", "sexism", "class", "political"], ["voices"])


def test_the_margin_of_error_grows_with_the_total():
    study = STUDY[2] | {"source": "study"}

    def around(score, maximum=22):
        return margin({"score": score, "maximum": maximum, "version": 2}, study)
    assert [around(score) for score in (0, 5, 12, 22)] == [[0, 3], [2, 8], [7, 17], [17, 22]]
    assert around(5, 11) == [3, 7]


def test_an_earlier_questionnaire_keeps_its_total(project):
    screenings, revision, new = _new(project)
    screenings.save(new, _answers())
    quote = "Los extranjeros viven de las ayudas"
    old = screenings.create(revision, rater="Luis", mode="host", language="es")
    project.db.execute("UPDATE cda_screenings SET version=1 WHERE id=?", (old,))
    answers = [{"item": item, "score": 1, "quote": quote, "note": "Es un cargo."} for item in QUESTIONS[1]]
    done = screenings.save(old, answers)
    assert (done["status"], done["version"], done["score"], done["maximum"], done["profile"]) == ("complete", 1, 12, 24, None)
    assert done["margin"] == margin(done, STUDY[1]) and "target" not in done["answers"][0]
    assert screenings.save(old, done["answers"], by_person=True)["mode"] == "host"
    assert screenings.agreement() is None and screenings.agreement(1) is None
    assert [row["version"] for row in screenings.all()] == [2, 1]
    with pytest.raises(LocalizedError):
        screenings.compare([new, old])
    prompt = screenings.task(revision, "es", version=1)
    assert "### power" in prompt and "### denial" not in prompt and '"relations"' not in prompt


def test_texts_are_put_in_order_with_one_questionnaire_only(project):
    screenings = Screenings(project)
    quote = "Los extranjeros viven de las ayudas"

    def screen(revision, points, rater, version=2):
        sid = screenings.create(revision, rater=rater, mode="person", language="es")
        if version == 1:
            project.db.execute("UPDATE cda_screenings SET version=1 WHERE id=?", (sid,))
            answers = [{"item": item, "score": 1, "quote": quote, "note": "Es un cargo."} for item in QUESTIONS[1]]
        else:
            level = {"score": 1, "quote": quote, "target": "nobody", "voice": "author"}
            answers = [a | (level if i < points else {}) for i, a in enumerate(_answers())]
        assert screenings.save(sid, answers)["status"] == "complete"

    first, second, third = (project.import_text(name, TEXT)[1] for name in ("a", "b", "c"))
    screen(first, 2, "Ana")
    screen(first, 4, "Ana")  # the same rater again: only the last one counts
    screen(first, 6, "Luis")
    screen(first, 12, "Ana", version=1)
    screen(second, 12, "Ana", version=1)
    assert screenings.shares({first, second, third}) == {first: pytest.approx(5 / 22)}
    assert screenings.shares({second, third}) == {second: 0.5}
    assert screenings.shares({third}) == {}


def test_comparing_texts_says_when_no_difference_is_shown(project):
    screenings = Screenings(project)

    def screen(name, points, body=TEXT, rater="Ana"):
        revision = project.import_text(name, body)[1]
        sid = screenings.create(revision, rater=rater, mode="person", language="es")
        level = {"score": 1, "quote": body.split(".")[0], "target": "nobody", "voice": "author"}
        screenings.save(sid, [a | (level if i < points else {}) for i, a in enumerate(_answers())])
        return sid, revision
    low, near, high = screen("a", 2), screen("b", 6), screen("c", 9)
    found = screenings.compare([low[0], near[0], high[0], low[0]])
    assert [row["id"] for row in found["rows"]] == [low[0], near[0], high[0]]
    assert [(p["differ"], p["gap"], p["needed"]) for p in found["pairs"]] == [(False, 4, 5), (True, 7, 5), (False, 3, 5)]
    assert found["warnings"] == ["no_genre"] and found["error_band"]["difference"] == 5
    for revision, genre in ((low[1], "news"), (high[1], "speech")):
        document = project.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (revision,)).fetchone()[0]
        project.db.execute("INSERT OR REPLACE INTO document_metadata VALUES(?,'genre',?,'t')", (document, json.dumps(genre)))
    long = screen("d", 0, "The foreigners live off benefits. " * 40, rater="Luis")
    assert screenings.compare([low[0], high[0], long[0]])["warnings"] == ["language", "genre", "no_genre", "length", "raters"]
    again = screenings.create(low[1], rater="Eva", mode="person", language="es")
    for ids in ([low[0]], [low[0], low[0]], [low[0], again]):
        with pytest.raises(LocalizedError):
            screenings.compare(ids)
    screenings.save(again, [a | ({"score": None, "note": "no"} if i < 5 else {}) for i, a in enumerate(_answers())])
    found = screenings.compare([low[0], again])
    assert found["pairs"][0]["gap"] is None and "text" in found["warnings"]


def test_a_screen_without_author_source_and_name(project):
    screenings, revision, _ = _new(project, name="Discurso de Ayuso")
    document = project.db.execute("SELECT document_id FROM document_revisions WHERE id=?", (revision,)).fetchone()[0]
    for key, value in (("author", "Isabel"), ("source", "Telemadrid"), ("date", "2024-05-02"), ("genre", "discurso")):
        project.db.execute("INSERT OR REPLACE INTO document_metadata VALUES(?,?,?,'t')", (document, key, json.dumps(value)))
    seen = screenings.task(revision, "es")
    assert all(word in seen for word in ("Discurso de Ayuso", "Isabel", "Telemadrid", "2024-05-02"))
    hidden = screenings.task(revision, "es", blind=True)
    assert not any(word in hidden for word in ("Discurso de Ayuso", "Isabel", "Telemadrid"))
    assert "2024-05-02" in hidden and "- genre: discurso" in hidden
    sid = screenings.create(revision, rater="Ana", mode="api", language="es", blind=True)
    prompts = []
    screenings.run(sid, lambda system, prompt: prompts.append(prompt) or json.dumps({"answers": _answers()}))
    assert "Isabel" not in prompts[0] and screenings.get(sid)["blind"] is True


# Totals of 59 texts in English by the two language models of our study, without the question on the power of the speaker.
STUDY_TOTALS = [
    (0, 0), (0, 0), (0, 1.1), (0, 2.2), (1.1, 0), (1.1, 1.1), (1.1, 2.2), (1.1, 2.2), (1.1, 4), (1.22, 3.3),
    (2.2, 3.3), (2.2, 3.3), (2.2, 7.7), (2.44, 2.2), (3.3, 1.1), (3.3, 3.3), (3.3, 3.3), (3.3, 4.4), (3.3, 4.4),
    (3.3, 7), (4, 3.3), (4.4, 3.3), (4.4, 4.4), (4.4, 5.5), (4.4, 5.5), (5.5, 4.4), (5.5, 5.5), (5.5, 5.5),
    (5.5, 6.6), (5.5, 9.9), (6.6, 5.5), (6.6, 6.6), (6.6, 8.8), (7.7, 7.7), (7.7, 7.7), (7.7, 8), (8.56, 9.9),
    (8.8, 9.9), (8.8, 11), (8.8, 13.2), (9, 7), (9, 8.8), (9, 12), (9.9, 6.6), (10, 12), (11, 12.1), (12.1, 8),
    (12.1, 9.9), (12.1, 13.2), (13, 14.3), (13, 15.4), (13.2, 11), (14, 15.4), (14.3, 11), (15.4, 15.4), (15.4, 16),
    (16.5, 6.6), (16.5, 17.6), (17, 14.3),
]


def test_the_error_of_the_study_can_be_computed_again():
    everything, high = measurement_error(STUDY_TOTALS), measurement_error([pair for pair in STUDY_TOTALS if sum(pair) / 2 >= STUDY[2]["high"]])
    assert everything and high
    assert (round(everything["sem"], 2), math.ceil(everything["difference"]), everything["texts"]) == (STUDY[2]["sem"], STUDY[2]["difference"], STUDY[2]["texts"])
    assert [round(limit, 1) for limit in everything["limits"]] == STUDY[2]["limits"]
    assert (round(high["sem"], 2), math.ceil(high["difference"])) == (STUDY[2]["sem_high"], STUDY[2]["difference_high"])


def test_measurement_error():
    shifted = measurement_error([(1, 3), (4, 6), (0, 2), (None, 5)])
    assert shifted is not None and (shifted["texts"], shifted["sem"], shifted["bias"], shifted["limits"]) == (3, 0, 2, [2, 2])
    three = measurement_error([(1, 2, 3), (2, 2, 1), (0, 1, None), (3, 1, 2)])
    assert three is not None and three["bias"] is None
    # Differences 1 0 1 -2, 2 -1 -1 and 1 -1 1: squares around each mean of 6, 6 and 8/3, with 3, 2 and 2 degrees of freedom.
    assert three["sem"] == pytest.approx(math.sqrt((6 + 6 + 8 / 3) / 7 / 2))
    assert measurement_error([(1, None), (2, 3)]) is None


def test_the_cut_that_keeps_most_of_what_is_looked_for():
    worth, rest = [3, 4, 5, 5, 6, 7, 8, 9, 10, 12], [0, 0, 1, 1, 2, 2, 3, 3, 4, 6]
    found = cutoff_keeping([*worth, *rest], [1] * 10 + [0] * 10, 0.9)
    assert (found["cut"], found["sensitivity"], found["specificity"]) == (4, 0.9, 0.8)
    assert found["corrected_sensitivity"] < found["sensitivity"]
    with pytest.raises(LocalizedError):
        cutoff_keeping([1, 2], [1, 1], 0.9)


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
