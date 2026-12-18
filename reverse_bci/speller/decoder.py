"""An adaptive decoder for daily use.

It starts from a person's earlier days, adapts to today with a short
warm-up (:mod:`reverse_bci.warmup`), and keeps learning from every choice the
person keeps. Probabilities are temperature-calibrated on the earlier days
so the confidence-based selector can trust them.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from reverse_bci.selector import apply_temperature, fit_temperature


def _lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def _standardise(Z, ref):
    return (Z - ref.mean(0)) / (ref.std(0) + 1e-8)


class AdaptiveDecoder:
    """Decode one attempt at a time from feature vectors.

    Args:
        n_classes: number of directions.
        factory: makes a fresh classifier with ``fit``/``predict_proba``.
        weight: how many times each of today's labeled trials counts.
        calibrate: fit a temperature on the earlier days.
    """

    def __init__(self, n_classes: int = 4, factory: Callable = _lda, weight: int = 5,
                 calibrate: bool = True):
        self.n_classes = n_classes
        self.factory = factory
        self.weight = weight
        self.calibrate = calibrate
        self.temperature = 1.0
        self._past: Optional[np.ndarray] = None

    # ------------------------------------------------------------ earlier days
    def fit(self, F: np.ndarray, y: np.ndarray, sessions: np.ndarray) -> "AdaptiveDecoder":
        F, y, sessions = np.asarray(F, float), np.asarray(y), np.asarray(sessions)
        Z = np.empty_like(F)
        for s in np.unique(sessions):
            m = sessions == s
            Z[m] = _standardise(F[m], F[m])
        self._past, self._past_y, self._past_s = Z, y, sessions
        self._pooled = F  # used for today until it has its own reference
        if self.calibrate and len(np.unique(sessions)) > 1:
            oof = np.zeros((len(y), self.n_classes))
            for s in np.unique(sessions):
                m = sessions == s
                oof[m] = self.factory().fit(Z[~m], y[~m]).predict_proba(Z[m])
            self.temperature = fit_temperature(oof, y, np.arange(self.n_classes))
        self.start_day()
        return self

    # ------------------------------------------------------------ today
    def start_day(self, adapt: bool = True) -> None:
        """Begin a new day. With ``adapt=False`` today is never re-centred."""
        self.adapt = adapt
        self._seen: list[np.ndarray] = []
        self._lab_f: list[np.ndarray] = []
        self._lab_y: list[int] = []
        self._model = None

    def observe(self, f: np.ndarray) -> None:
        """Record a trial of today without a label (updates the re-centring)."""
        self._seen.append(np.asarray(f, float))
        self._model = None

    def learn(self, f: np.ndarray, label: int, seen: bool = True) -> None:
        """Add a trial of today with a known or confirmed label."""
        f = np.asarray(f, float)
        if not seen:
            self._seen.append(f)
        self._lab_f.append(f)
        self._lab_y.append(int(label))
        self._model = None

    @property
    def n_today(self) -> int:
        return len(self._seen)

    def _ref(self):
        if self.adapt and len(self._seen) >= 2:
            return np.array(self._seen)
        return self._pooled

    def _fit_today(self):
        ref = self._ref()
        Z, y = [self._past], [self._past_y]
        if self._lab_f:
            Zt = _standardise(np.array(self._lab_f), ref)
            for _ in range(self.weight):
                Z.append(Zt)
                y.append(np.array(self._lab_y))
        self._model = self.factory().fit(np.concatenate(Z), np.concatenate(y))

    def predict_proba(self, f: np.ndarray) -> np.ndarray:
        if self._past is None:
            raise RuntimeError("call fit() with earlier days first")
        if self._model is None:
            self._fit_today()
        ref = self._ref()
        z = _standardise(np.asarray(f, float)[None], ref)
        p = self._model.predict_proba(z)[0]
        full = np.zeros(self.n_classes)
        full[self._model.classes_.astype(int)] = p
        return apply_temperature(full[None], self.temperature)[0]
