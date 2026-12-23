"""The laboratory on small corpora whose figures can be worked out by hand."""

import random
from types import SimpleNamespace
from typing import Any

import pytest

from discourselens.linguistics import corpus_lab, stats
from discourselens.linguistics.annotate import annotate_text
from discourselens.linguistics.corpus_lab import FEATURES, compare_query, feature_table, keyness


def _texts(contents, prefix="t"):
    return [annotate_text(c, language="es", name=f"{prefix}{i}") for i, c in enumerate(contents)]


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