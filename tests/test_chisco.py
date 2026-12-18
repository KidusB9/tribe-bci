import numpy as np

from reverse_bci.experiments.chisco import evaluate_person, shift_within_runs


def _drifting_runs(seed=0, runs=10, per_run=60, n_feat=20, categories=6):
    """EEG with no category signal, slow drift, and categories in blocks."""
    rng = np.random.default_rng(seed)
    F, y, run, ses, pos = [], [], [], [], []
    for r in range(runs):
        drift = np.cumsum(rng.normal(0, 0.6, (per_run, n_feat)), 0)
        F.append(drift + rng.normal(0, 1, (per_run, n_feat)))
        blocks = rng.permutation(np.repeat(np.arange(categories), per_run // categories))
        y.append(np.sort(blocks))
        run += [r] * per_run
        ses += [r // 2] * per_run
        pos += list(range(per_run))
    return np.vstack(F), np.concatenate(y), np.array(run), np.array(ses), np.array(pos)


def test_shift_keeps_each_runs_labels():
    y = np.arange(12)
    run = np.repeat([0, 1], 6)
    s = shift_within_runs(y, run, np.random.default_rng(0))
    assert sorted(s[:6]) == list(range(6)) and sorted(s[6:]) == list(range(6, 12))
    assert (s != y).any()


def test_random_split_leaks_time_and_held_out_runs_do_not():
    res = evaluate_person(*_drifting_runs(), n_shuffles=2, n_permutations=0)
    chance = res["chance_balanced"]
    # No real signal, yet a random split looks good, and so does timing alone.
    assert res["random/eeg"]["balanced_accuracy"] > 2 * chance
    assert res["random/time_only"]["balanced_accuracy"] > 2 * chance
    assert res["random/eeg_shifted_labels"]["balanced_accuracy"] > 1.5 * chance
    # Holding out whole runs removes it.
    assert res["run/eeg"]["balanced_accuracy"] < 1.6 * chance
