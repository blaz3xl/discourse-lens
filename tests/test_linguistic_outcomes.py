"""Clinical statistics with texts as the unit."""

import pytest

from discourselens.linguistics.annotate import annotate_text
from discourselens.linguistics.outcomes import (
    cutoff,
    first_occurrence,
    outcome_model,
    survival,
    two_by_two,
)
from discourselens.locales import LocalizedError


def _texts(contents):
    return [annotate_text(c, language="es", name=f"t{i}") for i, c in enumerate(contents)]


def test_two_by_two_matches_the_definition():
    result = two_by_two(20, 10, 5, 25)
    assert result["odds_ratio"] == pytest.approx(10.0)
    assert result["low"] < 10 < result["high"]
    assert result["difference"] == pytest.approx(0.5, abs=1e-3)
    assert two_by_two(5, 0, 2, 8)["odds_ratio"] > 1
    with pytest.raises(LocalizedError):
        two_by_two(1, -1, 2, 3)


def test_first_occurrence_counts_words_and_keeps_texts_without_it():
    early, late, never = "Hay miedo en la calle y nada más.", "La plaza estaba tranquila y luego llegó el miedo.", "La plaza estaba tranquila."
    result = first_occurrence({"a": _texts([early, early]), "b": _texts([late, never])}, "miedo")
    rows = {(r["group"], r["event"]): r["words"] for r in result["rows"]}
    assert rows["a", 1] == 1
    assert rows["b", 1] == 8
    assert rows["b", 0] == 4
    assert [(g["share"], g["never"]) for g in result["groups"]] == [(1, 0), (0.5, 1)]
    assert result["log_rank"]["p"] <= 1
    assert "small_group" in result["warnings"]


def test_a_text_that_ends_without_it_never_has_it():
    """Five texts of 200 words without it and five of 1,000 with it at word 500: half of them, not all."""
    without, with_it = _texts(["calle " * 200, "calle " * 500 + "miedo " + "calle " * 499])
    result = first_occurrence({"": [without] * 5 + [with_it] * 5}, "miedo")
    group = result["groups"][0]
    assert [(s["time"], s["at_risk"], s["share"]) for s in group["steps"]] == [(500, 5, 0.5)]
    assert (group["share"], group["never"], group["half"], group["last"]) == (0.5, 5, 500, 1000)
    assert "lengths_differ" in result["warnings"]
    most = first_occurrence({"": [without] * 6 + [with_it] * 5}, "miedo")["groups"][0]
    assert most["half"] is None


def test_position_in_the_text_does_not_depend_on_its_length():
    short, long = _texts(["calle " * 5 + "miedo " + "calle " * 4, "calle " * 50 + "miedo " + "calle " * 49])
    words = first_occurrence({"a": [short] * 5, "b": [long] * 5}, "miedo")
    position = first_occurrence({"a": [short] * 5, "b": [long] * 5}, "miedo", "position")
    assert [g["half"] for g in words["groups"]] == [5, 50] and words["log_rank"]["p"] < 0.05
    assert [g["half"] for g in position["groups"]] == [50, 50] and position["log_rank"]["p"] == 1
    with pytest.raises(LocalizedError):
        first_occurrence({"a": [short]}, "miedo", "pages")


def test_survival_without_events_says_so():
    result = survival([3, 4], [0, 0], ["a", "b"])
    assert result["warnings"][0] == "no_event"
    assert result["hazard"] is None


def test_outcome_model_estimates_a_feature_that_separates():
    texts = _texts(["El miedo crece. " * 5, "El miedo llega. " * 6, "La plaza es amplia. " * 5, "La plaza es bonita. " * 6])
    result = outcome_model(texts, [1, 1, 0, 0], {"miedo": "miedo"})
    fear = result["single"][0]
    # Two texts of two against none of two, with half a case more in each cell: 25, for 333 cases per thousand words.
    assert fear["corrected"] and fear["odds_ratio"] == pytest.approx(25 ** (3 / 1000), abs=1e-3)
    assert fear["low"] < 1 < fear["high"] and fear["auc"] == 1
    assert {"corrected", "few_events"} <= set(result["warnings"])
    both = outcome_model(texts, [1, 1, 0, 0], {"miedo": "miedo", "nadie": "nadie"})
    assert both["single"][1]["problem"] == "collinear" and both["joint"] is None
    with pytest.raises(LocalizedError):
        outcome_model(texts, [1, 1, 1, 1], {"miedo": "miedo"})


def test_outcome_model_counts_how_many_features_it_tests():
    cases = [(5, 1), (4, 0), (3, 1), (1, 2), (2, 0), (1, 1), (0, 2), (2, 1)]
    texts = _texts(["miedo " * fear + "orden " * order + "calle " * 50 for fear, order in cases])
    result = outcome_model(texts, [1, 1, 1, 1, 0, 0, 0, 0], {"miedo": "miedo", "orden": "orden"})
    for terms in (result["single"], result["joint"]):
        least, most = sorted(terms, key=lambda t: t["p"])
        assert not least.get("corrected")
        assert least["p_adjusted"] == pytest.approx(2 * least["p"], abs=1e-4)
        assert most["p_adjusted"] == pytest.approx(max(most["p"], least["p_adjusted"]), abs=1e-4)


def test_outcome_model_leaves_out_texts_too_short_for_a_rate():
    texts = _texts(["miedo " * n + "calle " * (60 - n) for n in (6, 4, 1, 3, 2, 0)] + ["miedo calle"])
    result = outcome_model(texts, [1, 1, 1, 0, 0, 0, 0], {"miedo": "miedo"}, 50)
    assert result["short_texts"] == ["t6"] and result["n"] == 6
    with pytest.raises(LocalizedError, match="50"):
        outcome_model(texts, [0, 0, 0, 0, 0, 0, 1], {"miedo": "miedo"}, 50)


def test_cutoff_picks_the_best_separation():
    result = cutoff([1, 2, 3, 8, 9, 10], [0, 0, 0, 1, 1, 1])
    assert result["auc"] == 1
    assert result["best"]["cut"] == 8
