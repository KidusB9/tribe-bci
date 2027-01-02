import numpy as np
import pytest

from reverse_bci.speller.detector import OnsetTracker, SpeechDetector, windows


def test_windows_shape():
    assert windows(np.zeros((3, 2, 768)), 256.0).shape == (27, 2, 256)


def test_onset_tracker_fires_once_per_run():
    t = OnsetTracker(0.8, run=2)
    fired = [t.step(p) for p in [0.9, 0.1, 0.9, 0.9, 0.95, 0.2, 0.85, 0.9]]
    assert fired == [False, False, False, True, False, False, False, True]


def _bursts(rng, n, loud):
    X = 0.05 * rng.standard_normal((n, 2, 384))
    if loud:
        X[:, :, 64:320] += rng.standard_normal((n, 2, 256)) * np.hanning(256)
    return X


def test_detector_separates_bursts_from_quiet():
    pytest.importorskip("aeon")
    rng = np.random.default_rng(0)
    det = SpeechDetector(128.0, n_kernels=200).fit(_bursts(rng, 20, True), _bursts(rng, 20, False))
    loud, quiet = _bursts(rng, 1, True)[0], _bursts(rng, 1, False)[0]
    assert det.proba(loud[:, 100:228]) > det.proba(quiet[:, 100:228])
    assert 0.0 <= det.proba(quiet[:, :50]) <= 1.0  # short input is padded


def test_fit_needs_both_classes():
    with pytest.raises(ValueError):
        SpeechDetector(128.0).fit(np.zeros((2, 2, 256)), np.zeros((0, 2, 256)))


class _Rec:
    """Recorder stand-in: each sleep advances a scripted stream."""

    def __init__(self, sfreq, onset_s, total_s=10.0):
        from collections import deque
        self.sfreq, self.t, self.mains = sfreq, 0.0, None
        rng = np.random.default_rng(1)
        n = int(total_s * sfreq)
        self.stream = 0.05 * rng.standard_normal((2, n))
        a = int(onset_s * sfreq)
        self.stream[:, a:a + int(2 * sfreq)] += 5.0
        self.buf = deque()

    def sleep(self, s):
        self.t += s

    def recent(self, seconds):
        end = int(self.t * self.sfreq)
        return self.stream[:, max(0, end - int(seconds * self.sfreq)):end]


class _LoudDetector:
    delay_s = 1.25

    def tracker(self):
        return OnsetTracker(0.8, run=2)

    def proba(self, w):
        return float(np.abs(w).mean() > 1.0)


def test_wait_for_speech_cuts_the_attempt_at_the_onset():
    from reverse_bci.speller.app import wait_for_speech
    rec = _Rec(100.0, onset_s=4.0)
    ep = wait_for_speech(rec, _LoudDetector(), sleep=rec.sleep)
    assert ep.shape == (2, 300)
    loud = np.flatnonzero(np.abs(ep).mean(0) > 1.0)
    assert loud[0] < 100  # speech starts within the first second of the epoch


def test_wait_for_speech_times_out_in_silence():
    from reverse_bci.speller.app import wait_for_speech
    rec = _Rec(100.0, onset_s=99.0)
    assert wait_for_speech(rec, _LoudDetector(), sleep=rec.sleep, timeout_s=3.0) is None


def test_profile_keeps_still_periods(tmp_path):
    from reverse_bci.speller.app import _load_profile, _load_still, _save_profile
    p = tmp_path / "me.npz"
    S = np.ones((3, 2, 50))
    _save_profile(p, np.zeros((2, 4)), np.array([0, 1]), np.array([1, 1]), np.zeros((2, 2, 50)), S)
    assert _load_still(p).shape == (3, 2, 50)
    assert _load_profile(p)[3].shape == (2, 2, 50)
    assert _load_still(tmp_path / "none.npz").shape == (0, 0, 0)


def test_spell_loop_reads_attempts_without_enter(monkeypatch):
    import builtins

    from reverse_bci.selector import EvidenceAccumulator
    from reverse_bci.speller import app
    from reverse_bci.speller.spelling import Spelling

    def no_input(*_):
        raise AssertionError("self-paced spelling must not wait for Enter")
    monkeypatch.setattr(builtins, "input", no_input)
    monkeypatch.setattr(app, "speak", lambda text: None)
    calls = []

    def attempt(prompt):
        calls.append(prompt)
        if len(calls) > 3:
            raise KeyboardInterrupt
        return np.zeros((2, 10))

    class Dec:
        def predict_proba(self, f):
            return np.array([0.97, 0.01, 0.01, 0.01])

    class A:
        threshold, max_attempts = 0.9, 6
    board = Spelling()
    with pytest.raises(KeyboardInterrupt):
        app._spell_loop(A(), None, lambda e: e.ravel(), Dec(), False, board,
                        EvidenceAccumulator(4, 0.9, 6, "abstain"), {0: "UP", 1: "DOWN", 2: "RIGHT", 3: "LEFT"},
                        attempt)
    assert len(calls) == 4
    assert board.path or board.text
