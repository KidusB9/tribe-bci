"""Turn a weak single-attempt decoder into a reliable choice.

A person who cannot speak or type picks one of a few options (for example
"yes", "no", "help", "stop"). One attempt of the EEG decoder is right only
about a third of the time, which is useless on its own. This module lets the
person try again and stops as soon as the evidence is strong enough:

1. Each attempt gives class probabilities from any classifier with
   ``predict_proba``.
2. :class:`EvidenceAccumulator` multiplies them into a posterior over the
   options (naive Bayes over attempts, flat prior).
3. When the top option passes ``threshold``, it is selected. After
   ``max_attempts`` the accumulator either picks its best guess or abstains
   ("I'm not sure, please try again"), which is safer than a wrong selection.

Probabilities from a classifier trained on a small dataset are usually over-
or under-confident, so :func:`fit_temperature` calibrates them on data the
test attempts never touched.

The metrics follow the BCI literature:

- :func:`wolpaw_bits` - information transfer per selection (Wolpaw et al.
  2002), which assumes errors are spread evenly over the wrong options.
- :func:`utility_bits_per_minute` - the practical rate of a selection
  interface that has an "undo" option (Dal Seno et al. 2010): every wrong
  selection costs one more selection to undo, so an interface that is right
  half the time or less makes no progress at all.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize_scalar


def _normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    return p / p.sum(axis=-1, keepdims=True)


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Soften (T > 1) or sharpen (T < 1) class probabilities."""
    logp = np.log(_normalise(proba)) / temperature
    logp -= logp.max(axis=-1, keepdims=True)
    return _normalise(np.exp(logp))


def fit_temperature(proba: np.ndarray, y: np.ndarray, classes: Sequence,
                    bounds=(0.05, 20.0)) -> float:
    """Temperature that minimises the negative log-likelihood of ``y``.

    ``proba`` must come from predictions on data the model did not train on.
    """
    idx = np.searchsorted(np.asarray(classes), y)

    def nll(log_t):
        p = apply_temperature(proba, float(np.exp(log_t)))
        return -np.mean(np.log(p[np.arange(len(y)), idx]))

    res = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
    return float(np.exp(res.x))


class EvidenceAccumulator:
    """Combine repeated attempts until one option is clearly ahead.

    Args:
        n_classes: number of options.
        threshold: posterior probability needed to select an option.
        max_attempts: attempts before giving up.
        on_timeout: ``"guess"`` picks the leading option after
            ``max_attempts``; ``"abstain"`` returns ``None``.
    """

    def __init__(self, n_classes: int, threshold: float = 0.9,
                 max_attempts: int = 8, on_timeout: str = "abstain"):
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if on_timeout not in ("guess", "abstain"):
            raise ValueError("on_timeout must be 'guess' or 'abstain'")
        self.n_classes = n_classes
        self.threshold = threshold
        self.max_attempts = max_attempts
        self.on_timeout = on_timeout
        self.reset()

    def reset(self) -> None:
        self.log_posterior = np.full(self.n_classes, -np.log(self.n_classes))
        self.attempts = 0

    @property
    def posterior(self) -> np.ndarray:
        p = np.exp(self.log_posterior - self.log_posterior.max())
        return p / p.sum()

    def update(self, proba: np.ndarray) -> Optional[int]:
        """Add one attempt. Returns the selected option index, or ``None``
        while undecided (or when abstaining after the last attempt)."""
        self.log_posterior = self.log_posterior + np.log(_normalise(proba))
        self.attempts += 1
        post = self.posterior
        if post.max() >= self.threshold:
            return int(post.argmax())
        if self.attempts >= self.max_attempts and self.on_timeout == "guess":
            return int(post.argmax())
        return None

    @property
    def finished(self) -> bool:
        return (self.posterior.max() >= self.threshold
                or self.attempts >= self.max_attempts)


@dataclass
class SelectionStats:
    accuracy: float          # correct / selections made
    abstain_rate: float      # decisions that ended with no selection
    mean_attempts: float     # attempts per decision, abstentions included
    seconds_per_decision: float
    wolpaw_bits_per_min: float
    utility_bits_per_min: float
    n_decisions: int


def wolpaw_bits(p: float, n: int) -> float:
    """Bits per selection for accuracy ``p`` over ``n`` options."""
    if p <= 1.0 / n:
        return 0.0
    bits = np.log2(n) + p * np.log2(p)
    if p < 1:
        bits += (1 - p) * np.log2((1 - p) / (n - 1))
    return float(bits)


def utility_bits_per_minute(p: float, n: int, seconds_per_selection: float) -> float:
    """Dal Seno et al. (2010) utility for an interface with undo.

    Zero when ``p <= 0.5``: each error costs another selection to fix, so a
    decoder that is wrong as often as right never gets anywhere.
    """
    if p <= 0.5 or seconds_per_selection <= 0:
        return 0.0
    return float((2 * p - 1) * np.log2(n - 1) / seconds_per_selection * 60.0)


def simulate_selections(
    proba: np.ndarray,
    y: np.ndarray,
    classes: Sequence,
    accumulator: EvidenceAccumulator,
    seconds_per_attempt: float,
    groups: Optional[np.ndarray] = None,
    n_decisions_per_class: int = 200,
    seed: int = 0,
) -> SelectionStats:
    """Replay real held-out attempts to estimate how the selector behaves.

    For each simulated decision a target option is chosen, and attempts are
    drawn without replacement from real trials of that option (from the same
    ``group``, e.g. recording session, when given), using the probabilities
    a model produced for them without having seen them.
    """
    rng = np.random.default_rng(seed)
    classes = np.asarray(classes)
    groups = np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups)
    n = len(classes)
    correct = wrong = abstain = 0
    attempts = []
    for ci, c in enumerate(classes):
        pools = [np.flatnonzero((y == c) & (groups == g)) for g in np.unique(groups)]
        pools = [p for p in pools if len(p)]
        if not pools:  # no trials of this class to draw from
            continue
        for _ in range(n_decisions_per_class):
            pool = rng.permutation(pools[rng.integers(len(pools))])
            accumulator.reset()
            choice = None
            for i in pool[: accumulator.max_attempts]:
                choice = accumulator.update(proba[i])
                if choice is not None:
                    break
            attempts.append(accumulator.attempts)
            if choice is None:
                abstain += 1
            elif choice == ci:
                correct += 1
            else:
                wrong += 1
    made = correct + wrong
    total = made + abstain
    acc = correct / made if made else 0.0
    mean_att = float(np.mean(attempts))
    # time per *selection made*: abstained decisions still cost their time
    sec_per_sel = mean_att * seconds_per_attempt * total / made if made else np.inf
    return SelectionStats(
        accuracy=acc,
        abstain_rate=abstain / total,
        mean_attempts=mean_att,
        seconds_per_decision=mean_att * seconds_per_attempt,
        wolpaw_bits_per_min=wolpaw_bits(acc, n) / sec_per_sel * 60.0 if made else 0.0,
        utility_bits_per_min=utility_bits_per_minute(acc, n, sec_per_sel),
        n_decisions=total,
    )
