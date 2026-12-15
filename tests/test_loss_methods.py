import numpy as np
import pytest

from statxai.attribution import binary_loss, marginal_sage, permutation_importance


class InteractionModel:
    """Probability depends on the first two binary features and their product."""

    def predict_proba(self, x):
        a, b = x[:, 0], x[:, 1]
        p = 0.10 + 0.20 * a + 0.15 * b + 0.45 * a * b
        return np.column_stack([1 - p, p])


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([0, 1, 0, 1])
DONORS = np.array([[0, 0], [0, 0], [1, 0], [1, 1]], dtype=float)


def test_clipped_loss_is_finite_at_both_endpoints():
    probabilities = np.array([1, 0, 0, 1], dtype=np.float32)
    losses = binary_loss(Y, probabilities)
    assert np.isfinite(losses).all()
    np.testing.assert_allclose(losses[:2], [-np.log1p(-(1 - 1e-15)), -np.log(1e-15)])


def test_permutation_matches_individual_predictions_and_preserves_sign():
    model = InteractionModel()
    scores = permutation_importance(model, X, Y, 12, 901)
    np.testing.assert_array_equal(scores, permutation_importance(model, X, Y, 12, 901))
    rng = np.random.default_rng(901)
    original = binary_loss(Y, model.predict_proba(X)[:, 1]).mean()
    for j in range(2):
        changes = []
        for _ in range(12):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(X[:, j])
            changes.append(
                binary_loss(Y, model.predict_proba(shuffled)[:, 1]).mean() - original
            )
        assert scores[j] == pytest.approx(np.mean(changes))
    assert scores[0] < 0 < scores[1]


def test_dummy_feature_and_sage_efficiency():
    model = InteractionModel()
    x = np.column_stack([X, [11, 20, 35, 51]])
    donors = np.column_stack([DONORS, [43, 0, 9, 7]])
    permuted = permutation_importance(model, x, Y, 12, 901)
    sage = marginal_sage(model, x, Y, donors, 8, 901)
    np.testing.assert_array_equal(sage, marginal_sage(model, x, Y, donors, 8, 901))
    np.testing.assert_allclose([permuted[2], sage[2]], 0, atol=1e-14)
    empty = binary_loss(Y, model.predict_proba(donors)[:, 1].mean()).mean()
    full = binary_loss(Y, model.predict_proba(x)[:, 1]).mean()
    assert sage.sum() == pytest.approx(empty - full, abs=1e-13)


def test_sage_matches_exact_two_feature_game():
    model = InteractionModel()

    def coalition_losses(subset):
        losses = []
        for case, label in zip(X, Y, strict=True):
            hybrid = DONORS.copy()
            for j in subset:
                hybrid[:, j] = case[j]
            # Averaging the probability of the observed label precedes the log.
            losses.append(-np.log(model.predict_proba(hybrid)[:, label].mean()))
        return np.array(losses)

    empty, a, b, full = [coalition_losses(s) for s in ((), (0,), (1,), (0, 1))]
    a_first = np.array([empty - a, a - full])
    b_first = np.array([b - full, empty - b])
    exact = ((a_first + b_first) / 2).mean(axis=1)
    orders = 50_000
    estimate = marginal_sage(model, X, Y, DONORS, orders, 901)
    # Each independent case/order draw has two equiprobable allocations.
    variance = ((a_first - b_first) / 2) ** 2
    mc_se = np.sqrt(variance.sum(axis=1) / orders) / len(X)
    assert np.all(np.abs(estimate - exact) < 5 * mc_se)
    assert estimate[0] < 0 < estimate[1]
    assert estimate.sum() == pytest.approx((empty - full).mean(), abs=1e-11)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_loss_method_counts(count):
    model = InteractionModel()
    with pytest.raises(ValueError, match="permutations"):
        permutation_importance(model, X, Y, count, 901)
    with pytest.raises(ValueError, match="orders"):
        marginal_sage(model, X, Y, DONORS, count, 901)


def test_sage_requires_donors():
    with pytest.raises(ValueError, match="donors"):
        marginal_sage(InteractionModel(), X, Y, DONORS[:0], 8, 901)
