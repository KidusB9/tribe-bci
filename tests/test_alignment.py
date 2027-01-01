import numpy as np

from reverse_bci.alignment import EuclideanAlignment


def _subject(seed, n_trials=60, n_ch=6, n_samples=200):
    rng = np.random.default_rng(seed)
    mixing = rng.standard_normal((n_ch, n_ch)) + 2 * np.eye(n_ch)
    return np.einsum("cd,ndt->nct", mixing, rng.standard_normal((n_trials, n_ch, n_samples)))


def _mean_cov(X):
    return np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])


def test_aligned_mean_covariance_is_identity():
    X = _subject(0)
    Xa = EuclideanAlignment(shrinkage=0.0).fit_transform(X)
    np.testing.assert_allclose(_mean_cov(Xa), np.eye(X.shape[1]), atol=1e-8)


def test_two_subjects_end_up_with_the_same_statistics():
    a = EuclideanAlignment(shrinkage=0.0).fit_transform(_subject(1))
    b = EuclideanAlignment(shrinkage=0.0).fit_transform(_subject(2))
    np.testing.assert_allclose(_mean_cov(a), _mean_cov(b), atol=1e-8)


def test_mixes_channels_rather_than_scaling_each_feature():
    # A per-feature z-score cannot undo spatial mixing; EA can.
    X = _subject(3)
    Xa = EuclideanAlignment(shrinkage=0.0).fit_transform(X)
    off_diag = _mean_cov(Xa) - np.diag(np.diag(_mean_cov(Xa)))
    assert np.abs(off_diag).max() < 1e-8
    assert np.abs(_mean_cov(X) - np.diag(np.diag(_mean_cov(X)))).max() > 0.5


def test_fitted_on_one_set_applies_to_new_trials():
    X = _subject(4, n_trials=200)
    ea = EuclideanAlignment().fit(X[:150])
    out = ea.transform(X[150:])
    assert out.shape == X[150:].shape
    np.testing.assert_allclose(_mean_cov(out), np.eye(X.shape[1]), atol=0.3)


def test_keeps_float32():
    X = _subject(5).astype(np.float32)
    assert EuclideanAlignment().fit_transform(X).dtype == np.float32


def test_flat_batch_gives_identity_not_nan():
    X = np.zeros((5, 3, 100))
    ea = EuclideanAlignment().fit(X)
    assert np.allclose(ea.R_inv_sqrt, np.eye(3))
    assert np.isfinite(ea.transform(np.ones((2, 3, 100)))).all()


def test_one_dead_channel_stays_finite():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 3, 200))
    X[:, 2] = 0.0
    out = EuclideanAlignment().fit_transform(X)
    assert np.isfinite(out).all()


def test_empty_and_nonfinite_input_raise():
    import pytest
    with pytest.raises(ValueError):
        EuclideanAlignment().fit(np.zeros((0, 3, 10)))
    X = np.ones((2, 3, 10))
    X[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        EuclideanAlignment().fit(X)


def test_integer_input_is_not_rounded():
    rng = np.random.default_rng(1)
    X = rng.integers(-50, 50, size=(10, 2, 64))
    out = EuclideanAlignment().fit_transform(X)
    assert out.dtype == np.float64
    assert not np.allclose(out, np.round(out))
