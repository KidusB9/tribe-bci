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


def test_yes_no_scores_every_pair_and_abstains_when_unsure():
    from reverse_bci.experiments.muscle import yes_no
    rng = np.random.default_rng(2)
    n, sfreq = 120, 256
    y = np.tile(np.arange(4), n // 4)
    ses = np.repeat([1, 2, 3], n // 3)
    G = rng.normal(size=(n, 8, 512))
    # Word 3 makes the mouth sensors louder, so pairs with word 3 are easy.
    G[y == 3, 6:8] *= 4
    gch = [f"EXG{i}" for i in range(1, 9)]
    out = yes_no(G, y, ses, sfreq, gch)
    assert len(out) == 6 + 1
    assert out["up / left"]["0.50"]["right when answered"] > 0.9
    assert out["up / down"]["0.50"]["right when answered"] < 0.8
    # A higher bar never answers more often.
    a = [out["up / down"][k]["answered"] for k in ("0.50", "0.80", "0.90", "0.95")]
    assert a == sorted(a, reverse=True) and a[0] == 1.0
    assert out["pair picked on training days"]["right"] > 0.9
