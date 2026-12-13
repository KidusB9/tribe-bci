"""Tangent-space classifier on spatial covariance matrices.

A strong, fast classical baseline for small EEG datasets (Barachant et al.,
2012). Each trial is summarised by its channel covariance matrix. The
matrices are whitened by a reference (the log-Euclidean mean of the training
trials), mapped to the tangent space with the matrix logarithm, vectorised,
and fed to an L2-regularised logistic regression. Numpy and scikit-learn
only; no extra dependency.

Reference: A. Barachant, S. Bonnet, M. Congedo and C. Jutten, "Multiclass
Brain-Computer Interface Classification by Riemannian Geometry," IEEE TBME
59(4), 2012.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _eig_fn(C: np.ndarray, fn) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * fn(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def covariances(X: np.ndarray, shrinkage: float = 0.01) -> np.ndarray:
    """Per-trial covariance with a small diagonal load. X: (n, channels, samples)."""
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    n_ch = C.shape[-1]
    mu = np.trace(C, axis1=1, axis2=2)[:, None, None] / n_ch
    return (1 - shrinkage) * C + shrinkage * mu * np.eye(n_ch)


def log_euclidean_mean(C: np.ndarray) -> np.ndarray:
    return _eig_fn(_eig_fn(C, np.log).mean(axis=0), np.exp)


def tangent_vectors(C: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Upper-triangular entries of log(R^-1/2 C R^-1/2), off-diagonals scaled by sqrt(2)."""
    W = _eig_fn(reference, lambda w: 1.0 / np.sqrt(np.maximum(w, 1e-12)))
    S = _eig_fn(W @ C @ W, lambda w: np.log(np.maximum(w, 1e-12)))
    n_ch = C.shape[-1]
    iu = np.triu_indices(n_ch)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return S[:, iu[0], iu[1]] * coef


class TangentSpaceClassifier(BaseEstimator, ClassifierMixin):
    """Covariance -> tangent space -> logistic regression.

    Args:
        C: inverse regularisation strength of the logistic regression.
        shrinkage: diagonal load on each trial covariance.
    """

    def __init__(self, C: float = 0.01, shrinkage: float = 0.01):
        self.C = C
        self.shrinkage = shrinkage

    def fit(self, X, y):
        covs = covariances(X, self.shrinkage)
        self.reference_ = log_euclidean_mean(covs)
        self.clf_ = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        self.clf_.fit(tangent_vectors(covs, self.reference_), y)
        self.classes_ = self.clf_.classes_
        return self

    def _features(self, X):
        return tangent_vectors(covariances(X, self.shrinkage), self.reference_)

    def predict(self, X):
        return self.clf_.predict(self._features(X))

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._features(X))
