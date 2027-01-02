import numpy as np

from reverse_bci.experiments.speech_detect import (
    hf_logpower,
    score_day,
    triggers,
    windows,
)


def test_windows_cover_the_trial():
    X = np.zeros((2, 2, 768))
    W, starts = windows(X, 256.0)
    assert W.shape == (2, 9, 2, 256)
    assert starts[0] == 0.0 and np.isclose(starts[-1], 2.0)


def test_trigger_needs_two_windows_in_a_row():
    assert triggers([0.9, 0.1, 0.9, 0.1], 0.8) == []
    assert triggers([0.1, 0.9, 0.95, 0.9, 0.1, 0.9, 0.9], 0.8) == [2, 6]


def test_score_day_counts_hits_and_false_triggers():
    starts = np.arange(9) * 0.25
    speak = [np.r_[0.1, 0.9, 0.9, np.zeros(6)], np.zeros(9)]
    silent = [np.r_[np.ones(2), np.zeros(7)]]
    hit, lat, false = score_day(speak, silent, starts, 0.8)
    assert hit == 1 and false == 1
    assert np.isclose(lat[0], 0.5 + 1.0)


def test_muscle_band_power_separates_noise_from_quiet():
    rng = np.random.default_rng(0)
    quiet = 0.01 * rng.standard_normal((5, 2, 256))
    loud = rng.standard_normal((5, 2, 256))
    assert (hf_logpower(loud, 256.0) > hf_logpower(quiet, 256.0)).all()
