"""Notice when the person starts to speak, so the board needs no cue.

:class:`SpeechDetector` is trained on two kinds of calibration recording:
word attempts and stretches of sitting still. It reads the stream in
1-second windows every 0.25 s and fires when three windows in a row reach a
probability of 0.95, about 1.5 s after the person starts to speak. With
only a minute of sitting still per calibration day, that stricter rule and
class-balanced training keep false starts at about one every 2.6 minutes on
held-out days of ds003626, against one a minute with the looser rule
(see docs/SPEECH_DETECTION.md).

:class:`OnsetTracker` holds the two-in-a-row rule, so the same logic runs
offline and live.
"""
from __future__ import annotations

import numpy as np

from .rocket import RocketFeatures, ridge_proba

WIN_S, STEP_S = 1.0, 0.25


def windows(X, sfreq, win_s=WIN_S, step_s=STEP_S) -> np.ndarray:
    """(trials, ch, T) -> (trials * n_windows, ch, win)."""
    X = np.asarray(X, dtype=np.float64)
    win, step = round(win_s * sfreq), round(step_s * sfreq)
    starts = range(0, X.shape[-1] - win + 1, step)
    return np.concatenate([X[..., s:s + win] for s in starts], axis=0)


class OnsetTracker:
    """Fires once when `run` probabilities in a row reach `threshold`."""

    def __init__(self, threshold: float = 0.95, run: int = 3):
        self.threshold, self.run, self.count = threshold, run, 0

    def reset(self):
        self.count = 0

    def step(self, p: float) -> bool:
        self.count = self.count + 1 if p >= self.threshold else 0
        return self.count == self.run


class SpeechDetector:
    """Speaking or not, from 1-second windows. ``fit`` needs both kinds of recording."""

    def __init__(self, sfreq: float, threshold: float = 0.95, run: int = 3,
                 n_kernels: int = 5_000, seed: int = 0):
        self.sfreq = float(sfreq)
        self.threshold, self.run = threshold, run
        self.n_kernels, self.seed = n_kernels, seed
        self.win = round(WIN_S * self.sfreq)
        #: seconds from the start of speech to the moment the detector can fire
        self.delay_s = WIN_S + (run - 1) * STEP_S
        #: electrodes to read from a live window, or None for all
        self.channels = None

    def fit(self, X_speak, X_still) -> SpeechDetector:
        if len(X_speak) == 0 or len(X_still) == 0:
            raise ValueError("the detector needs word attempts and recordings of sitting still")
        a, b = windows(X_speak, self.sfreq), windows(X_still, self.sfreq)
        # Calibration holds far more word attempts than still periods: repeat
        # the still windows so both kinds weigh the same in training.
        b = np.repeat(b, max(1, int(np.ceil(len(a) / len(b)))), axis=0)
        W = np.concatenate([a, b])
        self.rf = RocketFeatures(self.sfreq, n_kernels=self.n_kernels, seed=self.seed).fit(W)
        self.clf = ridge_proba().fit(self.rf.transform(W), np.r_[np.ones(len(a), int), np.zeros(len(b), int)])
        return self

    def proba(self, window) -> float:
        """Probability of speaking for one (channels, samples) window of about a second."""
        w = np.asarray(window, dtype=np.float64)
        if self.channels is not None:
            w = w[self.channels]
        if w.shape[-1] < self.win:
            w = np.pad(w, ((0, 0), (self.win - w.shape[-1], 0)), mode="edge")
        w = w[None, :, -self.win:]
        p = self.clf.predict_proba(self.rf.transform(w))[0]
        return float(p[list(self.clf.classes_).index(1)])

    def tracker(self) -> OnsetTracker:
        return OnsetTracker(self.threshold, self.run)
