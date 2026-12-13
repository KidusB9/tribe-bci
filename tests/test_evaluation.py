import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from reverse_bci.evaluation import (
    chance_threshold,
    cross_val_predict,
    group_statistics,
    make_splits,
    permutation_test,
    score_predictions,
)


def _lda(X_tr, y_tr, X_te):
    return LinearDiscriminantAnalysis().fit(X_tr, y_tr).predict(X_te)


def _data(signal, n=120, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n // 4)
    X = rng.standard_normal((n, 5))
    X[np.arange(n), y] += signal
    return X, y


def test_kfold_covers_every_trial_once():
    y = np.repeat(np.arange(4), 10)
    splits = make_splits(y, "kfold", n_folds=5)
    tested = np.concatenate([te for _, te in splits])
    assert sorted(tested) == list(range(40))
    for tr, te in splits:
        assert not set(tr) & set(te)


def test_session_split_holds_out_whole_sessions():
    y = np.tile(np.arange(4), 9)
    ses = np.repeat([1, 2, 3], 12)
    splits = make_splits(y, "session", groups=ses)
    assert len(splits) == 3
    for tr, te in splits:
        assert len(np.unique(ses[te])) == 1
        assert ses[te][0] not in ses[tr]


def test_grouped_split_needs_groups():
    with pytest.raises(ValueError):
        make_splits(np.zeros(10), "session")


def test_chance_threshold_is_exact_binomial():
    # 4 classes, 40 trials: P(X >= 15) = 0.054, P(X >= 16) = 0.026 -> 16/40
    assert chance_threshold(40, 4) == pytest.approx(0.40)
    assert chance_threshold(10000, 4) < 0.26


def test_permutation_test_finds_real_signal():
    X, y = _data(signal=2.0)
    res = permutation_test(_lda, X, y, make_splits(y, n_folds=5), n_permutations=30)
    assert res.accuracy > 0.6
    assert res.p_value == pytest.approx(1 / 31)
    assert abs(res.null_mean - 0.25) < 0.08


def test_permutation_test_on_noise_is_not_significant():
    X, y = _data(signal=0.0)
    res = permutation_test(_lda, X, y, make_splits(y, n_folds=5), n_permutations=30)
    assert res.p_value > 0.05
    assert res.p_below > 0.05


def test_cross_val_predict_rejects_incomplete_splits():
    X, y = _data(signal=1.0)
    with pytest.raises(ValueError):
        cross_val_predict(_lda, X, y, [(np.arange(60), np.arange(60, 100))])


def test_scores():
    s = score_predictions(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 0]))
    assert s["accuracy"] == 0.75
    assert s["n_correct"] == 3
    assert -1 <= s["kappa"] <= 1


def test_group_statistics():
    g = group_statistics([0.30, 0.32, 0.28, 0.35, 0.31, 0.29], chance=0.25)
    assert g["n_above_chance"] == 6
    assert g["wilcoxon_p"] < 0.05
    assert g["ci95"][0] <= g["mean"] <= g["ci95"][1]
    g0 = group_statistics([0.22, 0.27, 0.24, 0.26, 0.23, 0.25], chance=0.25)
    assert g0["wilcoxon_p"] > 0.2
