"""A short warm-up at the start of each day.

EEG changes from one day to the next: the cap sits a little differently, the
skin and gel differ, and so does the person. A decoder trained on earlier days
loses much of its accuracy on a new day. This module adapts it with a few
trials recorded at the start of the new day, before the person starts using
the system:

1. **Re-centre.** Every day's features are standardised against that day's
   own reference trials, so a shift that affects the whole day cancels out.
   For past days the reference is the whole day. For the new day it is only
   the warm-up trials, so no later trial is ever looked at.
2. **Learn from the warm-up.** The warm-up trials have known labels (the
   person was told which word to say), so they are added to the training set
   and weighted more than old days.

Everything here works on precomputed feature matrices, so it can be used
with any feature extractor and any scikit-learn style classifier.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def first_trials(sessions: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of the first ``n`` trials of every session, in the given order."""
    sessions = np.asarray(sessions)
    mask = np.zeros(len(sessions), dtype=bool)
    for s in np.unique(sessions):
        mask[np.flatnonzero(sessions == s)[:n]] = True
    return mask


def recentre(Z: np.ndarray, sessions: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Standardise each session's features against its own reference trials.

    ``reference`` is a boolean mask over all trials. A session with no
    reference trials is left unchanged.
    """
    Z = np.asarray(Z, dtype=float)
    out = Z.copy()
    for s in np.unique(sessions):
        rows = sessions == s
        ref = rows & reference
        if ref.sum() < 2:
            continue
        out[rows] = (Z[rows] - Z[ref].mean(0)) / (Z[ref].std(0) + 1e-8)
    return out


def warmup_proba(
    Z: np.ndarray,
    y: np.ndarray,
    sessions: np.ndarray,
    today,
    warm: np.ndarray,
    factory: Callable,
    *,
    weight: int = 5,
    use_recentre: bool = True,
    use_labels: bool = True,
    classes=None,
) -> np.ndarray:
    """Train on earlier days plus today's warm-up; return probabilities for today.

    Parameters
    ----------
    Z, y, sessions : features, labels and session ids for all trials.
    today : the session being decoded. Only its ``warm`` trials are used for
        training or re-centring.
    warm : boolean mask of today's warm-up trials (may be empty).
    factory : returns a fresh classifier with ``fit`` and ``predict_proba``.
    weight : how many times each warm-up trial is repeated in training.
    classes : restrict training to these labels (for example a yes/no pair).

    Returns probabilities for every trial of ``today`` (warm-up included, so
    callers should score only the trials after it).
    """
    y = np.asarray(y)
    sessions = np.asarray(sessions)
    warm = np.asarray(warm, dtype=bool) & (sessions == today)
    keep = np.ones(len(y), bool) if classes is None else np.isin(y, classes)
    if use_recentre and warm.sum() >= 2:
        Z = recentre(Z, sessions, (sessions != today) | warm)
    past = np.flatnonzero((sessions != today) & keep)
    idx = past
    if use_labels and warm.any():
        idx = np.concatenate([past] + [np.flatnonzero(warm & keep)] * weight)
    model = factory().fit(Z[idx], y[idx])
    return model.predict_proba(Z[sessions == today])


def replay_day(
    Z: np.ndarray,
    y: np.ndarray,
    sessions: np.ndarray,
    today,
    n_warm: int,
    factory: Callable,
    *,
    weight: int = 5,
    learn_during_use: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a day trial by trial, in recording order, after its warm-up.

    With ``learn_during_use``, each trial joins the training set once it has
    been decoded, as if the person had confirmed the right word (for example
    by undoing a wrong choice and trying again). The re-centring reference
    grows the same way. A trial is always decoded before its label is used.

    Returns the predicted and true labels of the trials after the warm-up.
    """
    y = np.asarray(y)
    sessions = np.asarray(sessions)
    day = np.flatnonzero(sessions == today)
    past = np.flatnonzero(sessions != today)
    seen = list(day[:n_warm])
    model = None
    pred = []
    for i in day[n_warm:]:
        if model is None or learn_during_use:
            ref = sessions != today
            ref[seen] = True
            Zr = recentre(Z, sessions, ref) if len(seen) >= 2 else Z
            tr = np.concatenate([past] + [np.asarray(seen, dtype=int)] * weight)
            model = factory().fit(Zr[tr], y[tr])
        pred.append(model.predict(Zr[[i]])[0])
        seen.append(i)
    return np.asarray(pred), y[day[n_warm:]]
