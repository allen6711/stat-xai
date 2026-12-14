import numpy as np
import pytest

from statxai.metrics import compare_rankings, feature_summaries, summarize, top_k


def test_ties_use_midranks_tau_b_and_stable_cutoffs():
    result = compare_rankings([3, 2, 2, 1], [3, 2, 1, 2], [2, 3])
    assert result["spearman"] == pytest.approx(0.5)
    assert result["kendall"] == pytest.approx(0.4)
    np.testing.assert_array_equal(top_k([3, 2, 2, 1], 2), [0, 1])
    assert result["exact_2"] == 1
    assert result["jaccard_3"] == 0.5
    assert result["exact_3"] == 0


def test_top_k_compares_sets_independent_of_order():
    result = compare_rankings([3, 2, 1], [2, 3, 1], [1, 2])
    assert result["jaccard_1"] == 0
    assert result["exact_1"] == 0
    assert result["jaccard_2"] == result["exact_2"] == 1


def test_undefined_correlations_are_excluded():
    result = compare_rankings([1, 1, 1], [1, 2, 3], [1])
    assert result["spearman"] is result["kendall"] is None
    assert summarize([None, 0.3])["n"] == 1
    assert summarize([None, 0.3])["sd"] is None
    assert summarize([None])["mean"] is None


def test_top_k_frequencies_count_refits_only():
    features = feature_summaries(["a", "b", "c"], [1, 2, 3], [[3, 3, 1], [1, 3, 2]], [1, 2])
    assert [f["frequency_1"] for f in features] == [0.5, 0.5, 0]
    assert [f["frequency_2"] for f in features] == [0.5, 1, 0.5]


@pytest.mark.parametrize("values,k", [([1, 2], 3), ([1, 2], 0), ([1, np.nan], 1)])
def test_invalid_top_k(values, k):
    with pytest.raises(ValueError):
        top_k(values, k)
