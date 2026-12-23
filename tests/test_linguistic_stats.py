"""Statistics checked against published worked examples and hand-computed tables."""

import math
from itertools import combinations

import pytest

from discourselens.linguistics import stats


def test_keyness_matches_worked_contingency_table():
    a, b, c, d = 150, 50, 1_000_000, 2_000_000
    assert stats.log_likelihood(a, b, c, d) == pytest.approx(145.196, abs=1e-3)
    assert stats.bic_ll(stats.log_likelihood(a, b, c, d), c + d) == pytest.approx(130.282, abs=1e-3)
    assert stats.log_ratio(a, b, c, d) == pytest.approx(math.log2(6), abs=1e-9)
    assert stats.log_ratio_interval(a, b, c, d) == pytest.approx((2.123, 3.047), abs=1e-3)
    assert stats.percent_diff(a, b, c, d) == pytest.approx(500)
    # Absent from the reference: 0.5 replaces zero, and %DIFF is undefined.
    assert stats.log_ratio(150, 0, c, d) == pytest.approx(9.229, abs=1e-3)
    assert stats.percent_diff(150, 0, c, d) is None


def test_g2_reproduces_gries_2021_college_and_text_dispersion():
    assert stats.log_likelihood(106, 26, 117_289, 445_730) == pytest.approx(213.716, abs=1e-2)
    assert stats.g2_table([[106, 26], [117_183, 445_704]]) == pytest.approx(213.783, abs=1e-2)
    assert stats.g2_table([[2, 6], [1, 2]]) == pytest.approx(0.0745, abs=1e-3)


def test_wilson_interval_newcombe_example():
    assert stats.wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    low, high = stats.wilson_interval(0, 10)
    assert (low, high) == pytest.approx((0, 0.2775), abs=1e-4)


def test_association_measures_reference_values():
    m = stats.association_measures(30, 1000, 500, 1_000_000)
    assert m["mi"] == pytest.approx(5.907, abs=1e-3)
    assert m["mi3"] == pytest.approx(15.721, abs=1e-3)
    assert m["t_score"] == pytest.approx(5.386, abs=1e-3)
    assert m["log_dice"] == pytest.approx(9.356, abs=1e-3)
    # Stefanowitsch and Gries (2003), Table 3: accident + [N waiting to happen]
    accident = stats.association_measures(14, 35, 8_620, 10_206_300)
    assert accident["mi"] == pytest.approx(8.888, abs=1e-3)
    assert accident["log_dice"] == pytest.approx(5.728, abs=1e-3)


def test_dispersion_of_gries_2008_miniature_corpus():
    def dp(counts, sizes):
        found = stats.deviation_of_proportions(counts, sizes)
        assert found is not None
        return found

    parts = ["bamnibeupk", "basatbewqn", "bcagabesta", "baghabeaat", "bahaabeaxa"]
    sizes = [10] * 5
    a = [p.count("a") for p in parts]
    assert a == [1, 2, 3, 4, 5]
    assert stats.juilland_d(a) == pytest.approx(0.7643, abs=1e-4)
    assert stats.deviation_of_proportions(a, sizes) == pytest.approx((0.2, 0.25))
    assert dp([p.count("e") for p in parts], sizes)[0] == pytest.approx(0)
    assert dp([p.count("x") for p in parts], sizes)[1] == pytest.approx(1)
    # Lijffijt and Gries (2012): the corrected normalisation
    assert stats.deviation_of_proportions([2, 1, 0], [1, 1, 1]) == pytest.approx((1 / 3, 0.5))
    assert dp([3, 1, 1], [4, 3, 3])[1] == pytest.approx(0.2857, abs=1e-4)


def test_average_reduced_frequency_sketch_engine_example():
    assert stats.average_reduced_frequency([0, 11, 13, 16, 56], 60) == pytest.approx(2.667, abs=1e-3)


def test_lexical_diversity_worked_text():
    words = ["the", "cat", "sat", "on", "the", "mat", "and", "the", "dog", "sat", "on", "the", "rug", "and", "the", "cat", "saw", "the", "dog"]
    assert stats.mtld(words) == pytest.approx(11.587, abs=1e-3)
    assert stats.mattr(words, 5) == pytest.approx(0.8933, abs=1e-4)
    assert stats.mattr(words, 10) == pytest.approx(0.72, abs=1e-9)
    assert stats.hdd(words, 10) == pytest.approx(0.6523, abs=1e-4)
    assert stats.guiraud(9, 19) == pytest.approx(2.0647, abs=1e-4)


def test_krippendorff_alpha_published_reliability_data():
    n = None
    coders = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
        [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n],
    ]
    units = list(zip(*coders, strict=True))
    assert stats.krippendorff_alpha(units) == pytest.approx(0.743, abs=1e-3)
    assert stats.krippendorff_alpha(units, "ordinal") == pytest.approx(0.815, abs=1e-3)
    assert stats.krippendorff_alpha(units, "interval") == pytest.approx(0.849, abs=1e-3)


def test_kappa_paradox_and_ac1():
    first = ["a"] * 15 + ["a"] + ["b"] + ["b"] * 2
    second = ["a"] * 15 + ["b"] + ["a"] + ["b"] * 2
    assert stats.cohen_kappa(first, second) == pytest.approx(0.604, abs=1e-3)
    assert stats.gwet_ac1(first, second) == pytest.approx(0.857, abs=1e-3)


def test_multiple_comparisons():
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240,
         0.4262, 0.5719, 0.6528, 0.7590, 1.0]
    assert sum(v <= 0.05 for v in stats.benjamini_hochberg(p)) == 4
    assert sum(v <= 0.05 for v in stats.holm(p)) == 3


def test_rank_tests():
    result = stats.mann_whitney([5, 7, 9], [1, 2, 3])
    assert result["cliffs_delta"] == pytest.approx(1)
    assert result["p"] == stats.least_p(3, 3) == pytest.approx(0.10, abs=1e-9)
    assert stats.permutation_test([5, 7, 9], [1, 2, 3]) == pytest.approx(0.10, abs=1e-9)
    assert stats.permutation_test([1, 1, 1], [1, 1, 1]) == pytest.approx(1)


def test_small_groups_get_the_exact_rank_probability():
    # Hollander and Wolfe (1973), permeability of the chorioamnion: one-sided p = .1272
    term = [0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46]
    early = [1.15, 0.88, 0.90, 0.74, 1.21]
    assert stats.mann_whitney(term, early) == {"u": 35, "p": pytest.approx(0.2544, abs=1e-4), "cliffs_delta": pytest.approx(0.4)}
    # With ties, the same as trying every split of the ranks.
    left, right = [0, 0, 3, 3, 5], [0, 0, 0, 1, 3, 0]
    ranks = {0: 3.5, 1: 7, 3: 9, 5: 11}
    pooled = [ranks[v] for v in [*left, *right]]
    away = abs(sum(pooled[:5]) - 30)
    splits = [abs(sum(chosen) - 30) >= away for chosen in combinations(pooled, 5)]
    assert stats.mann_whitney(left, right)["p"] == pytest.approx(sum(splits) / len(splits), abs=1e-12)
    assert stats.mann_whitney(right, left)["p"] == stats.mann_whitney(left, right)["p"]
    # Large groups go on with the normal approximation.
    many = [*range(21)]
    assert stats.mann_whitney(many, [v + 0.5 for v in many])["p"] == pytest.approx(0.8016, abs=1e-3)


def test_chi_square_fisher_and_distribution_tails():
    result = stats.chi_square([[30, 10, 20], [15, 25, 20]])
    assert result["statistic"] == pytest.approx(11.4286, abs=1e-3)
    assert result["df"] == 2
    assert result["p"] == pytest.approx(0.0033, abs=1e-4)
    assert stats.fisher_exact(3, 1, 1, 3) == pytest.approx(0.4857, abs=1e-4)
    assert stats.chi2_sf(3.841459, 1) == pytest.approx(0.05, abs=1e-6)
    assert stats.normal_sf(1.959964) == pytest.approx(0.025, abs=1e-6)


def test_correspondence_analysis_smoking_table():
    table = [[4, 2, 3, 2], [4, 3, 7, 4], [25, 10, 12, 4], [18, 24, 33, 13], [10, 6, 7, 2]]
    result = stats.correspondence_analysis(table)
    assert result is not None
    assert result["total_inertia"] == pytest.approx(0.08519, abs=1e-4)
    assert result["explained"][0] == pytest.approx(0.878, abs=1e-3)
    assert result["explained"][1] == pytest.approx(0.118, abs=1e-3)


# Freireich et al. (1963): weeks of remission, the standard survival teaching data.
TREATED = [6, 6, 6, 7, 10, 13, 16, 22, 23, 6, 9, 10, 11, 17, 19, 20, 25, 32, 32, 34, 35]
TREATED_EVENTS = [1] * 9 + [0] * 12
PLACEBO = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]


def test_survival_analysis_on_remission_data():
    curve = stats.kaplan_meier(TREATED, TREATED_EVENTS)
    assert [round(s["survival"], 3) for s in curve["steps"]] == [0.857, 0.807, 0.753, 0.690, 0.627, 0.538, 0.448]
    assert curve["median"] == 23
    assert stats.kaplan_meier(PLACEBO, [1] * 21)["median"] == 8
    test = stats.log_rank([(TREATED, TREATED_EVENTS), (PLACEBO, [1] * 21)])
    assert test["statistic"] == pytest.approx(16.79, abs=0.01)
    cox = stats.cox_regression([*TREATED, *PLACEBO], [*TREATED_EVENTS, *[1] * 21], [[0]] * 21 + [[1]] * 21, ["placebo"])
    assert cox["terms"][0]["coefficient"] == pytest.approx(1.572, abs=1e-3)
    assert cox["terms"][0]["error"] == pytest.approx(0.412, abs=1e-3)


def test_incidence_is_the_share_of_all_the_units_and_the_other_curve_is_higher():
    times, events = [200] * 5 + [500] * 5, [0] * 5 + [1] * 5
    curve = stats.cumulative_incidence(times, events)
    assert curve["steps"][-1]["share"] == 0.5
    assert (curve["steps"][-1]["low"], curve["steps"][-1]["high"]) == stats.wilson_interval(5, 10)
    assert stats.kaplan_meier(times, events)["steps"][-1]["survival"] == 0
    assert stats.cumulative_incidence(PLACEBO, [1] * 21)["half"] == stats.kaplan_meier(PLACEBO, [1] * 21)["median"]


def test_logistic_regression_equals_the_odds_ratio_of_a_two_by_two_table():
    cases = [[1]] * 40 + [[0]] * 40
    outcomes = [1] * 30 + [0] * 10 + [1] * 15 + [0] * 25
    term = stats.logistic_regression(cases, outcomes, ["feature"])["terms"][1]
    table = stats.odds_ratio(30, 10, 15, 25)
    assert term["odds_ratio"] == pytest.approx(5.0, abs=1e-6)
    assert (term["low"], term["high"]) == pytest.approx((table["low"], table["high"]), abs=1e-4)
    with pytest.raises(ValueError, match="separates"):
        stats.logistic_regression([[0], [0], [1], [1]], [0, 0, 1, 1], ["x"])


def test_the_corrected_model_adds_half_a_case_to_each_cell():
    with_it, without = 6, 7  # all six with the feature have the outcome, and two of the seven without it
    outcomes = [1] * with_it + [1, 1, 0, 0, 0, 0, 0]
    term = stats.logistic_regression([[1]] * with_it + [[0]] * without, outcomes, ["feature"], firth=True)["terms"][1]
    table = stats.odds_ratio(6, 0, 2, 5)
    assert table["odds_ratio"] == pytest.approx((6.5 * 5.5) / (0.5 * 2.5))
    for key in ("odds_ratio", "low", "high"):
        assert term[key] == pytest.approx(table[key], rel=1e-5)


def test_roc_curve_and_cut_off():
    result = stats.roc_curve([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    assert result["auc"] == pytest.approx(0.75)
    assert stats.roc_curve([1, 2, 3, 4], [0, 0, 1, 1])["best"]["cut"] == 3
