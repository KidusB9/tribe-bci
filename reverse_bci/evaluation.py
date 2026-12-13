"""Evaluation tools for small-sample EEG decoding.

Inner-speech decoding sits close to chance, so the way a result is scored
matters as much as the model. This module provides:

* ``make_splits`` - stratified k-fold, leave-one-session-out and
  leave-one-subject-out splits. Session-wise splits keep trials recorded
  minutes apart out of the same train/test pair, which shuffled k-fold does
  not.
* ``permutation_test`` - re-runs the whole cross-validation with shuffled
  labels to get the accuracy a decoder reaches when there is nothing to
  find. Its p-value is valid even when cross-validation is biased below
  chance, which the binomial test assumes away.
* ``chance_threshold`` - the accuracy needed to beat chance at a given
  number of test trials (Combrisson & Jerbi, 2015).
* ``group_statistics`` - per-subject accuracies summarised with a bootstrap
  confidence interval and a one-sided Wilcoxon signed-rank test against
  chance, so a claim is tested across people rather than on one subject.
* ``score_predictions`` - accuracy, balanced accuracy and Cohen's kappa.

References:
    M. Ojala and G. C. Garriga, "Permutation Tests for Studying Classifier
    Performance," JMLR 11, 2010.
    E. Combrisson and K. Jerbi, "Exceeding chance level by chance,"
    J. Neurosci. Methods 250, 2015.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.stats import binom, wilcoxon
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

Split = tuple[np.ndarray, np.ndarray]
FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def make_splits(
    y: np.ndarray,
    scheme: str = "kfold",
    groups: Optional[np.ndarray] = None,
    n_folds: int = 5,
    seed: int = 42,
) -> list[Split]:
    """Return (train_idx, test_idx) pairs.

    Args:
        y: labels, shape (n_trials,).
        scheme: ``"kfold"`` (stratified, shuffled), ``"session"`` (leave one
            recording session out) or ``"subject"`` (leave one subject out).
        groups: session or subject id per trial; required for the grouped
            schemes.
    """
    y = np.asarray(y)
    if scheme == "kfold":
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]
    if scheme in ("session", "subject"):
        if groups is None:
            raise ValueError(f"scheme={scheme!r} needs a group id per trial")
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        if len(uniq) < 2:
            raise ValueError(f"scheme={scheme!r} needs at least two groups")
        idx = np.arange(len(y))
        return [(idx[groups != g], idx[groups == g]) for g in uniq]
    raise ValueError(f"unknown scheme {scheme!r}")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "n_correct": int((y_true == y_pred).sum()),
        "n_trials": int(len(y_true)),
    }


def cross_val_predict(fit_predict: FitPredict, X: np.ndarray, y: np.ndarray,
                      splits: Sequence[Split]) -> np.ndarray:
    """Out-of-fold predictions; every trial must be tested exactly once."""
    preds = np.full(len(y), -1, dtype=np.int64)
    for tr, te in splits:
        preds[te] = np.asarray(fit_predict(X[tr], y[tr], X[te]))
    if (preds < 0).any():
        raise ValueError("splits do not cover every trial")
    return preds


def chance_threshold(n_trials: int, n_classes: int, alpha: float = 0.05) -> float:
    """Smallest accuracy that beats chance at level ``alpha`` (one-sided).

    Exact binomial: the smallest k with P(X >= k) <= alpha under chance.
    With 40 test trials and 4 classes this is 40% (16/40), not 25%.
    """
    k = binom.isf(alpha, n_trials, 1.0 / n_classes)
    return float((k + 1) / n_trials)


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------

def _shuffle_within(y: np.ndarray, groups: Optional[np.ndarray],
                    rng: np.random.Generator) -> np.ndarray:
    y_perm = y.copy()
    if groups is None:
        return rng.permutation(y_perm)
    for g in np.unique(groups):
        m = groups == g
        y_perm[m] = rng.permutation(y_perm[m])
    return y_perm


@dataclass
class PermutationResult:
    accuracy: float
    p_value: float
    p_below: float
    null_mean: float
    null_95th: float
    null: np.ndarray = field(repr=False)


def permutation_test(
    fit_predict: FitPredict,
    X: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Split],
    n_permutations: int = 100,
    groups: Optional[np.ndarray] = None,
    seed: int = 0,
    observed_preds: Optional[np.ndarray] = None,
) -> PermutationResult:
    """Cross-validated accuracy against a label-shuffled null.

    The same splits and the same model are re-run with labels shuffled
    (within ``groups`` if given, e.g. within session), so the null captures
    whatever bias the decoder and the splits have. The p-value uses the
    (k + 1) / (n + 1) correction so it is never zero.

    ``p_below`` is the same test in the other direction. A small ``p_below``
    means the decoder is reliably *worse* than shuffled labels, which points
    to structure the splits break (drift over a session, trial order), not to
    bad luck.
    """
    y = np.asarray(y)
    if observed_preds is None:
        observed_preds = cross_val_predict(fit_predict, X, y, splits)
    observed = float((observed_preds == y).mean())
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        y_perm = _shuffle_within(y, groups, rng)
        null[i] = (cross_val_predict(fit_predict, X, y_perm, splits) == y_perm).mean()
    p = (1 + np.sum(null >= observed)) / (1 + n_permutations)
    p_below = (1 + np.sum(null <= observed)) / (1 + n_permutations)
    return PermutationResult(
        accuracy=observed,
        p_value=float(p),
        p_below=float(p_below),
        null_mean=float(null.mean()) if n_permutations else float("nan"),
        null_95th=float(np.percentile(null, 95)) if n_permutations else float("nan"),
        null=null,
    )


# ---------------------------------------------------------------------------
# Group statistics
# ---------------------------------------------------------------------------

def group_statistics(per_subject_accuracy: Sequence[float], chance: float,
                     n_boot: int = 10000, seed: int = 0) -> dict:
    """Summarise accuracies across subjects and test them against chance.

    Returns the mean, a 95% bootstrap confidence interval of the mean, the
    number of subjects above chance and a one-sided Wilcoxon signed-rank
    p-value (H1: median accuracy > chance).
    """
    acc = np.asarray(per_subject_accuracy, dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(acc, size=(n_boot, len(acc)), replace=True).mean(axis=1)
    diffs = acc - chance
    if len(acc) >= 2 and np.any(diffs != 0):
        p = float(wilcoxon(diffs, alternative="greater").pvalue)
    else:
        p = float("nan")
    return {
        "n_subjects": int(len(acc)),
        "mean": float(acc.mean()),
        "ci95": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
        "n_above_chance": int(np.sum(acc > chance)),
        "wilcoxon_p": p,
    }
