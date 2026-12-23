import numpy as np

from reverse_bci.experiments.transfer import evaluate, standardise_days


def test_standardise_days_centres_each_day():
    F = np.r_[np.ones((5, 2)) * 3 + np.arange(5)[:, None], np.ones((5, 2)) * -7 + np.arange(5)[:, None]]
    day = np.repeat([1, 2], 5)
    Z = standardise_days(F, day)
    assert np.allclose(Z[day == 1].mean(0), 0) and np.allclose(Z[day == 2].mean(0), 0)


def test_other_people_help_when_the_pattern_is_shared():
    rng = np.random.default_rng(0)
    people = {}
    for p in range(1, 5):
        y = np.tile(np.arange(4), 24)
        day = np.repeat([1, 2, 3], 32)
        F = rng.normal(size=(96, 4))
        F[np.arange(96), y] += 2.5
        people[p] = (standardise_days(F, day), y, day)
    r = evaluate(people, ks=(1,), repeats=2)
    assert all(v["others only"] > 0.6 for v in r.values())
