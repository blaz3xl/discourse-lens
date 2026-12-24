"""The laboratory on small corpora whose figures can be worked out by hand."""

import random
from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from discourselens.linguistics import corpus_lab, stats
from discourselens.linguistics.annotate import annotate_text
from discourselens.linguistics.corpus_lab import (
    FEATURES,
    choose,
    compare_query,
    concordance,
    consecutive,
    feature_table,
    keyness,
    when,
)
from discourselens.locales import LocalizedError


def _texts(contents, prefix="t"):
    return [annotate_text(c, language="es", name=f"{prefix}{i}") for i, c in enumerate(contents)]


def _stored(contents, prefix="t"):
    """The same, with a revision of its own, as in a workspace."""
    return [annotate_text(c, language="es", name=f"{prefix}{i:02}", revision_id=f"{prefix}{i:02}") for i, c in enumerate(contents)]


def test_keywords_say_in_how_many_texts_they_are():
    target = _texts(["frontera casa " * 20] * 3 + ["frontera casa " * 20 + "avalancha " * 10])
    reference = _texts(["plaza casa " * 20] * 4)
    options = {"attribute": "form", "content_only": False}
    rows = {r["item"]: r for r in keyness(target, reference, **options)["rows"]}
    assert {w: (r["range"], r["range_ref"], r["few"]) for w, r in rows.items()} == {
        "frontera": (4, 0, False), "avalancha": (1, 0, True)}
    assert [r["item"] for r in keyness(target, reference, spread=True, **options)["rows"]] == ["frontera"]
    lacking = keyness(target, reference, negative=True, **options)["rows"]
    assert [(r["item"], r["few"]) for r in lacking] == [("plaza", False)]


def test_the_lowest_p_within_reach_depends_on_the_number_of_texts():
    four = keyness(_texts(["frontera casa " * 20] * 4), _texts(["plaza casa " * 20] * 4), attribute="form", content_only=False)
    assert four["rows"][0]["p_adjusted"] == four["least"] == pytest.approx(2 / 70, abs=1e-4)
    three = compare_query({"a": _texts(["frontera " * 5] * 3), "b": _texts(["plaza " * 5] * 3)}, "frontera")["text_test"]
    assert three["p"] == three["least"] == pytest.approx(0.1)


def test_features_of_several_texts_are_described_and_not_tested():
    texts = _texts(["No quiero nada. Nunca iré. " * 10, "Todos deben venir. " * 10])
    found = feature_table({"": texts})
    assert set(found["differences"]["negation"]) == {"cramers_v", "valid"}
    assert "text_test" not in found and found["groups"] == []
    grouped = feature_table({"a": [texts[0]] * 4, "b": [texts[1]] * 4})
    negation = grouped["text_test"]["features"]["negation"]
    assert negation["p"] == pytest.approx(2 / 70, abs=1e-4) and negation["cliffs_delta"] == 1
    assert grouped["text_test"]["least"] == pytest.approx(len(FEATURES) * 2 / 70, abs=1e-3)
    assert [g["texts"] for g in grouped["groups"]] == [4, 4]
    assert "text_test" not in feature_table({"a": [texts[0]] * 2, "b": [texts[1]] * 4})


def test_features_that_come_in_runs_do_not_set_groups_apart(monkeypatch):
    """The rate is the same everywhere, but the cases bunch: a test on words sees differences that are not there."""
    rng = random.Random(8)

    def cases():
        found = 0
        for _ in range(10):  # paragraphs whose rate varies as much as its mean, one case each
            left = rng.expovariate(1)
            while (left := left - rng.expovariate(1)) > 0:
                found += 1
        return found

    monkeypatch.setattr(corpus_lab, "discourse_marks", lambda text: [
        SimpleNamespace(layer=layer, type=kind) for layer, kind in FEATURES.values() for _ in range(cases())])
    groups: dict[str, list[Any]] = {name: [SimpleNamespace(name="t", revision_id="", words=range(1000), parsed=True)] * 6 for name in "ab"}
    by_text, by_word = [], []
    for _ in range(40):
        found = feature_table(groups)
        by_text += [f["p"] < 0.05 for f in found["text_test"]["features"].values()]
        first, second = (r["counts"] for r in found["rows"][:2])
        by_word += [stats.chi_square([[c[name], 1000 - c[name]] for c in (first, second)])["p"] < 0.05 for name in FEATURES]
    assert sum(by_word) / len(by_word) > 0.12
    assert sum(by_text) / len(by_text) < 0.065


def test_a_lot_gives_every_part_its_share_and_every_text_the_same_chance():
    texts = _stored(["uno dos tres"] * 30)
    years = dict(zip((t.revision_id for t in texts), ["2019"] * 15 + ["2020"] * 9 + ["2021"] * 6, strict=True))
    times = Counter()
    for seed in range(200):
        rows = choose(texts, strata=years, lot=10, seed=seed)["rows"]
        assert Counter(r["stratum"] for r in rows) == {"2019": 5, "2020": 3, "2021": 2}
        times.update(r["document"] for r in rows)
    assert len(times) == 30 and all(38 < n < 96 for n in times.values())  # 67 expected
    assert choose(texts, strata=years, lot=10, seed=7) == choose(texts[::-1], strata=years, lot=10, seed=7)
    assert choose(texts, lot=10, seed=7)["rows"] != choose(texts, lot=10, seed=8)["rows"]


def test_typical_texts_repeat_when_the_reference_is_a_similar_one():
    """Text n has n + 1 words of the subject in every hundred; the first is the longest, so it has the most in all."""
    subject = ["frontera", "patera", "visado", "asilo", "refugio", "aduana", "valla", "costa", "rescate", "permiso", "expulsión", "acogida",
               "cupo", "trámite", "pasaporte", "embarcación", "muelle", "comisaría", "abogado", "traslado"]
    common = ["mesa", "silla", "pan", "agua", "libro", "calle", "plaza", "tienda", "campo", "perro", "gato", "árbol", "lluvia", "verano",
              "invierno", "música", "baile", "juego", "amigo", "vecino", "escuela", "maestro", "cocina", "jardín"]
    rng = random.Random(4)

    def write(share, hundreds):
        words = [w for _ in range(hundreds) for w in rng.sample([*rng.sample(subject, share), *rng.choices(common, k=100 - share)], 100)]
        return ". ".join(" ".join(words[n : n + 10]) for n in range(0, len(words), 10)) + "."

    texts = _stored([write(n + 1, 30 if n == 0 else 2) for n in range(12)])
    lists = []
    for name in ("a", "b"):
        found = choose(texts, _stored([write(0, 2) for _ in range(12)], name), typical=3, odd=2)
        lists.append([(r["document"], r["reasons"]) for r in found["rows"]])
    assert lists[0] == lists[1]
    assert {d for d, reasons in lists[0] if reasons == ["typical"]} == {"t09", "t10", "t11"}
    assert {d for d, reasons in lists[0] if reasons == ["odd"]} == {"t00", "t01"}


def test_texts_are_chosen_by_their_points_and_can_come_out_twice():
    texts, scores = _stored(["uno dos tres"] * 5), {"t00": 0.9, "t01": 0.1, "t02": 0.5}
    found = choose(texts, scores=scores, high=1, low=1)
    assert [(r["document"], r["reasons"], r["score"]) for r in found["rows"]] == [("t00", ["high"], 0.9), ("t01", ["low"], 0.1)]
    assert found["unscored"] == 2 and found["methods"] == ["by_score"]
    everything = choose(texts, scores=scores, lot=9, high=1)
    assert everything["draws"] == {"lot": 5, "high": 1} and len(everything["rows"]) == 5
    assert next(r["reasons"] for r in everything["rows"] if r["document"] == "t00") == ["lot", "high"]
    impossible: list[dict[str, Any]] = [{}, {"high": 1}, {"typical": 1}]
    for options in impossible:
        with pytest.raises(LocalizedError):
            choose(texts, **options)


def test_a_sample_of_passages_is_spread_over_the_texts():
    texts = _texts(["frontera " * 100, "frontera " * 10, "frontera " * 2, "plaza " * 10])
    found = concordance(texts, "frontera", sample=12)
    assert (found["total"], found["drawn"], found["range"]) == (112, 12, 3)
    assert Counter(r["document"] for r in found["rows"]) == {"t0": 5, "t1": 5, "t2": 2}
    assert found["rows"] == concordance(texts, "frontera", sample=12)["rows"]
    assert concordance(texts, "frontera", sample=2)["range"] == 3  # counted before the draw
    assert concordance(texts, "frontera")["drawn"] == 112


@pytest.mark.parametrize(("written", "read"), [
    ("2019", (2019, 0, 0)), ("c. 1936 (reedición)", (1936, 0, 0)), ("2019-03", (2019, 3, 0)), ("3/2019", (2019, 3, 0)), ("2019-03-21T10:30:00Z", (2019, 3, 21)),
    ("21/03/2019", (2019, 3, 21)), ("12/25/2019", (2019, 12, 25)), ("21 de marzo de 2019", (2019, 3, 21)), ("March 21, 2019", (2019, 3, 21)), ("martes 2 abr. 2019", (2019, 4, 2)),
    ("5 juin 2019", (2019, 0, 0)), ("99/2019", (2019, 0, 0)), ("siglo XIX", None), ("", None),
])
def test_dates_are_read_as_people_write_them(written, read):
    assert when(written) == read


@pytest.mark.parametrize(("before", "after", "follow"), [
    (["2017", "2018"], ["2019", "2020"], True), (["2017", "2019"], ["2018", "2020"], False), (["2019-03-01", "2019-04-30"], ["2019-05-02"], True),
    (["2019-05-02", "2019-06"], ["2019-03", ""], True), (["2017", "2019-05-03"], ["2019-10", "2021"], True), (["2018", "2019"], ["2019-05", "2020"], False),
    (["2018"], ["", ""], False),
])
def test_groups_that_follow_each_other_in_time_are_recognised(before, after, follow):
    groups: dict[str, list[Any]] = {
        name: [SimpleNamespace(revision_id=f"{name}{i}") for i in range(len(found))] for name, found in (("a", before), ("b", after))
    }
    written = {f"{name}{i}": date for name, found in (("a", before), ("b", after)) for i, date in enumerate(found)}
    dates = {revision: date for revision, value in written.items() if (date := when(value))}
    assert consecutive(groups, dates) is follow
    assert not consecutive({"a": groups["a"]}, dates)
