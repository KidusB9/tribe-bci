"""MiniRocket features for the two mouth electrodes.

MiniRocket (Dempster, Schmidt and Webb, 2021) convolves the raw signal with
thousands of small fixed kernels and keeps, for each kernel, the share of time
the output is positive. A linear classifier on those counts is among the
strongest time-series classifiers known, and it needs no training of the
kernels, so it suits the 25 to 30 attempts per word a person gives on a
recording day. We use the open-source implementation in ``aeon``.

The filter-bank power used elsewhere in this project throws away *when* in the
attempt the muscles fire. The kernels keep that timing, which is where most of
the extra accuracy comes from (see ``docs/MINIROCKET.md``).

Usage::

    rocket = RocketFeatures().fit(X_earlier_days)      # raw trials, no labels
    F = rocket.transform(X)                             # (trials, features)
    dec = AdaptiveDecoder(factory=ridge_proba).fit(F_earlier, y, days)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_HZ = 128


def _require_aeon():
    try:
        from aeon.transformations.collection.convolution_based import MiniRocket
    except ImportError as e:  # pragma: no cover - exercised only without aeon
        raise ImportError("MiniRocket needs the aeon package: pip install aeon") from e
    return MiniRocket


def per_trial_scale(X) -> np.ndarray:
    """Divide each electrode of each attempt by its own standard deviation.

    An electrode that sits a little further from the muscle, or a board with
    another gain, changes the signal's size but not its shape over time.
    Scaling each attempt removes the size, which on held-out days of
    ds003626 keeps accuracy at 94.9% when one electrode is at half strength
    (81.7% without), at no cost on clean data (see docs/ROBUSTNESS.md).
    """
    X = np.asarray(X, dtype=np.float64)
    s = X.std(axis=-1, keepdims=True)
    return X / np.where(s > 0, s, 1.0)


class RocketFeatures:
    """Fixed random-convolution features. ``fit`` uses signals only, never labels."""

    def __init__(self, sfreq: float = 256.0, n_kernels: int = 10_000, seed: int = 0):
        self.sfreq = float(sfreq)
        self.n_kernels = n_kernels
        self.seed = seed
        self._t = None

    def _prep(self, X):
        X = np.asarray(X, dtype=np.float64)
        up, down = TARGET_HZ, int(round(self.sfreq))
        g = np.gcd(up, down)
        if up != down:
            X = resample_poly(X, up // g, down // g, axis=-1)
        return X

    def fit(self, X) -> "RocketFeatures":
        MiniRocket = _require_aeon()
        self._t = MiniRocket(n_kernels=self.n_kernels, random_state=self.seed, n_jobs=1)
        self._t.fit(self._prep(X))
        return self

    def transform(self, X) -> np.ndarray:
        if self._t is None:
            raise RuntimeError("call fit() first")
        return np.asarray(self._t.transform(self._prep(X)), dtype=np.float64)


class RidgeProba:
    """Ridge classifier with softmax scores, so the speller can read confidence.

    The scale of the scores is arbitrary; :class:`AdaptiveDecoder` fits a
    temperature on earlier days, which turns them into calibrated probabilities.
    """

    def __init__(self, alphas=np.logspace(-3, 3, 10)):
        self.model = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=alphas))

    def fit(self, Z, y):
        self.model.fit(Z, y)
        self.classes_ = self.model.classes_
        return self

    def decision_function(self, Z):
        d = self.model.decision_function(Z)
        return d if d.ndim == 2 else np.c_[-d, d]

    def predict(self, Z):
        return self.model.predict(Z)

    def predict_proba(self, Z):
        d = self.decision_function(Z) * 10.0
        d -= d.max(axis=1, keepdims=True)
        p = np.exp(d)
        return p / p.sum(axis=1, keepdims=True)


def ridge_proba():
    return RidgeProba()


def features_by_day(X, days, sfreq: float = 256.0, seed: int = 0) -> dict:
    """For each recorded day, MiniRocket features of every trial, with the kernels
    fitted on the *other* days only, as when that day is today."""
    days = np.asarray(days)
    out = {}
    for today in np.unique(days):
        rocket = RocketFeatures(sfreq, seed=seed).fit(np.asarray(X)[days != today])
        out[today] = rocket.transform(X)
    return out


DECODERS = ("filterbank", "minirocket")


def replay_features(X, days, sfreq, decoder: str):
    """Features and classifier factory for a replay: ``(F, factory)``.

    ``F`` is an array for the filter-bank decoder, and a dict from day to array
    for MiniRocket, whose kernels must not see the day being decoded.
    """
    if decoder == "filterbank":
        from reverse_bci.experiments.usefulness import filterbank_logvar
        from reverse_bci.speller.decoder import _lda
        return filterbank_logvar(X, sfreq), _lda
    if decoder == "minirocket":
        return features_by_day(X, days, sfreq), ridge_proba
    raise ValueError(f"unknown decoder {decoder!r}; pick one of {DECODERS}")


def for_day(F, today):
    """The feature array to use when ``today`` is decoded."""
    return F[today] if isinstance(F, dict) else F
