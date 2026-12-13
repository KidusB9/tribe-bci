import numpy as np

from reverse_bci.riemannian import (
    TangentSpaceClassifier,
    covariances,
    log_euclidean_mean,
    tangent_vectors,
)


def _trials(n_per_class=40, n_ch=6, n_t=256, seed=0):
    """Classes differ only in which channel carries extra variance."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(3):
        for _ in range(n_per_class):
            x = rng.standard_normal((n_ch, n_t))
            x[label] *= 2.0
            X.append(x)
            y.append(label)
    return np.array(X), np.array(y)


def test_covariances_are_symmetric_positive_definite():
    X, _ = _trials()
    C = covariances(X)
    np.testing.assert_allclose(C, np.swapaxes(C, 1, 2))
    assert np.linalg.eigvalsh(C).min() > 0


def test_tangent_vector_of_reference_is_zero():
    X, _ = _trials()
    C = covariances(X)
    R = log_euclidean_mean(C)
    v = tangent_vectors(R[None], R)
    np.testing.assert_allclose(v, 0, atol=1e-10)
    assert v.shape == (1, 6 * 7 // 2)


def test_classifier_separates_variance_patterns():
    X, y = _trials()
    perm = np.random.default_rng(1).permutation(len(y))
    X, y = X[perm], y[perm]
    clf = TangentSpaceClassifier(C=1.0).fit(X[:90], y[:90])
    assert (clf.predict(X[90:]) == y[90:]).mean() > 0.9
    proba = clf.predict_proba(X[90:])
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_classifier_is_scale_invariant_per_subject():
    # Whitening by the training mean removes a global gain change.
    X, y = _trials()
    a = TangentSpaceClassifier(C=1.0).fit(X, y).predict(X)
    b = TangentSpaceClassifier(C=1.0).fit(3 * X, y).predict(3 * X)
    np.testing.assert_array_equal(a, b)
