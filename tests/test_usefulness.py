import numpy as np

from reverse_bci.experiments.usefulness import (
    analyse_selector, analyse_yesno, filterbank_logvar, fold_proba, lda,
    session_heldout_accuracy,
)


def _toy(n_per=24, n_ses=3, signal=3.0, seed=0):
    """Four classes; class k has extra 10 Hz power on electrode k."""
    rng = np.random.default_rng(seed)
    t = np.arange(256) / 128.0
    X, y, ses = [], [], []
    for s in range(n_ses):
        for c in range(4):
            for _ in range(n_per):
                x = rng.standard_normal((6, len(t)))
                x[c] += signal * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))
                X.append(x)
                y.append(c)
                ses.append(s)
    return np.array(X), np.array(y), np.array(ses)


def test_filterbank_logvar_shape():
    X, _, _ = _toy(n_per=2)
    F = filterbank_logvar(X, 128.0, bands=[(4, 8), (8, 13), (13, 30)])
    assert F.shape == (len(X), 3 * 6)


def test_session_heldout_accuracy_finds_signal_and_not_noise():
    X, y, ses = _toy()
    F = filterbank_logvar(X, 128.0, bands=[(8, 13), (13, 30)])
    assert session_heldout_accuracy(F, y, ses, lda) > 0.9
    rng = np.random.default_rng(1)
    assert session_heldout_accuracy(F, rng.permutation(y), ses, lda) < 0.45


def test_fold_proba_never_uses_test_labels():
    X, y, ses = _toy()
    F = filterbank_logvar(X, 128.0, bands=[(8, 13)])
    tr = ses != 2
    p1 = fold_proba(F[tr], y[tr], ses[tr], F[~tr], lda, np.arange(4))
    p2 = fold_proba(F[tr], y[tr], ses[tr], F[~tr], lda, np.arange(4))
    assert np.allclose(p1, p2)
    assert np.allclose(p1.sum(1), 1)


def test_selector_and_yesno_run_on_a_learnable_problem():
    X, y, ses = _toy(signal=1.0)
    F = filterbank_logvar(X, 128.0, bands=[(8, 13), (13, 30)])
    sel = analyse_selector(X, F, y, ses, ["logvar-lda"], 4.5, seed=0)["logvar-lda"]
    assert sel["stop at 90%"]["accuracy"] >= sel["one attempt"]["accuracy"] - 0.02
    yn = analyse_yesno(X, F, y, ses, ["logvar-lda"], 4.5, seed=0)["logvar-lda"]
    assert yn["single_attempt_accuracy"] > 0.7
    assert len(yn["pairs_chosen"]) == 3
