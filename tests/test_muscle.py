import numpy as np

from reverse_bci.experiments.muscle import remove_linear


def test_remove_linear_takes_out_what_face_sensors_explain():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(40, 3, 200))
    brain = 0.1 * rng.normal(size=(40, 5, 200))
    W = rng.normal(size=(3, 5))
    E = np.einsum("ngt,gc->nct", G, W) + brain
    train = np.arange(40) < 30
    clean = remove_linear(E, G, train)
    # Held-out trials are cleaned with the map fitted on the training trials.
    assert np.allclose(clean[~train], brain[~train], atol=0.02)
    assert np.abs(clean).std() < 0.2 * np.abs(E).std()


def test_remove_linear_keeps_signal_the_face_sensors_do_not_see():
    rng = np.random.default_rng(1)
    G = rng.normal(size=(20, 2, 100))
    E = rng.normal(size=(20, 4, 100))
    clean = remove_linear(E, G, np.ones(20, bool))
    assert np.corrcoef(clean.ravel(), E.ravel())[0, 1] > 0.95


def test_calibration_subset_takes_n_per_word_per_day():
    from reverse_bci.experiments.muscle import calibration_subset
    y = np.tile(np.repeat(np.arange(4), 5), 3)
    ses = np.repeat([1, 2, 3], 20)
    train = np.flatnonzero(ses != 3)
    idx = calibration_subset(y, ses, train, 2, np.random.default_rng(0))
    assert len(idx) == 2 * 4 * 2 and set(ses[idx]) == {1, 2}
    assert all((y[idx][ses[idx] == d] == c).sum() == 2 for d in (1, 2) for c in range(4))
