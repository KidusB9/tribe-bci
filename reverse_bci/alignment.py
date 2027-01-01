"""Euclidean Alignment (He & Wu, 2020) for cross-subject EEG transfer.

Each subject's trials are whitened by the inverse square root of that
subject's mean spatial covariance:

    R = mean_i(X_i X_i^T / T)        X_i: (channels, samples)
    X_i_aligned = R^{-1/2} X_i

After alignment every subject's mean covariance is the identity, so a model
trained on one set of subjects sees data with the same second-order
statistics from a new subject. Only unlabeled trials are needed to fit R.

Reference: H. He and D. Wu, "Transfer Learning for Brain-Computer
Interfaces: A Euclidean Space Data Alignment Approach," IEEE TBME 67(2),
2020.
"""

from __future__ import annotations

import numpy as np


def _inv_sqrtm_spd(R: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(R)
    # Floor the eigenvalues relative to the largest one, but never at zero:
    # a flat recording (all-zero R) would otherwise divide by zero.
    eigvals = np.maximum(eigvals, 1e-12 * max(eigvals.max(), 1.0))
    return (eigvecs / np.sqrt(eigvals)) @ eigvecs.T


class EuclideanAlignment:
    """Whiten a subject's trials by R^{-1/2}, R = mean trial covariance.

    Args:
        shrinkage: fraction of the average eigenvalue added to the diagonal
            of R before inversion; keeps the whitening stable when there are
            fewer trials than channels.
    """

    def __init__(self, shrinkage: float = 1e-3):
        self.shrinkage = shrinkage
        self.R_inv_sqrt = None

    def fit(self, X: np.ndarray) -> "EuclideanAlignment":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3:
            raise ValueError("X must have shape (trials, channels, samples)")
        if X.shape[0] == 0 or X.shape[-1] == 0:
            raise ValueError("fit() needs at least one trial with samples")
        n_samples = X.shape[-1]
        R = np.einsum("nct,ndt->cd", X, X) / (len(X) * n_samples)
        n_ch = R.shape[0]
        if not np.isfinite(R).all():
            raise ValueError("X contains NaN or infinite values")
        if np.trace(R) <= 0:
            # A flat batch (e.g. disconnected electrodes) carries no spatial
            # information: leave the data unchanged rather than blow it up.
            self.R_inv_sqrt = np.eye(n_ch)
            return self
        R = R + self.shrinkage * np.trace(R) / n_ch * np.eye(n_ch)
        self.R_inv_sqrt = _inv_sqrtm_spd(R)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.R_inv_sqrt is None:
            raise RuntimeError("call fit() before transform()")
        X = np.asarray(X)
        out = np.einsum("cd,ndt->nct", self.R_inv_sqrt, X.astype(np.float64))
        # Keep float32 as float32, but never round whitened data to integers.
        dtype = X.dtype if np.issubdtype(X.dtype, np.floating) else np.float64
        return out.astype(dtype, copy=False)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
