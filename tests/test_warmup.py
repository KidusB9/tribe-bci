import numpy as np

from reverse_bci.experiments.usefulness import lda
from reverse_bci.warmup import first_trials, recentre, warmup_proba


def test_first_trials_takes_the_start_of_each_session():
    ses = np.array([1, 1, 1, 2, 2, 2, 2])
    assert first_trials(ses, 2).tolist() == [True, True, False, True, True, False, False]
    assert not first_trials(ses, 0).any()


def test_recentre_uses_only_reference_trials():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((20, 3))
    ses = np.repeat([0, 1], 10)
    ref = np.zeros(20, bool)
    ref[[0, 1, 2, 10, 11, 12]] = True
    out = recentre(Z, ses, ref)
    # changing a non-reference trial must not change how the others are scaled
    Z2 = Z.copy()
    Z2[15] += 100
    out2 = recentre(Z2, ses, ref)
    keep = np.arange(20) != 15
    assert np.allclose(out[keep], out2[keep])
    assert np.allclose(out[[0, 1, 2]].mean(0), 0)


def _shifted_days(n_per=20, shift=4.0, seed=0):
    """Two classes; each day adds its own offset to every feature."""
    rng = np.random.default_rng(seed)
    Z, y, ses = [], [], []
    for day in range(3):
        offset = rng.standard_normal(5) * shift
        for c in (0, 1):
            for _ in range(n_per):
                z = rng.standard_normal(5) + offset
                z[0] += 1.5 * c
                Z.append(z)
                y.append(c)
                ses.append(day)
    order = rng.permutation(len(y))  # shuffle trials within the whole set, keep day labels
    Z, y, ses = np.array(Z)[order], np.array(y)[order], np.array(ses)[order]
    srt = np.argsort(ses, kind="stable")
    return Z[srt], y[srt], ses[srt]


def test_warmup_recovers_from_a_day_shift():
    Z, y, ses = _shifted_days()
    today = 2
    warm = first_trials(ses, 10) & (ses == today)
    scored = (ses == today) & ~warm
    day = np.flatnonzero(ses == today)
    s = np.isin(day, np.flatnonzero(scored))
    p0 = warmup_proba(Z, y, ses, today, np.zeros(len(y), bool), lda)
    p1 = warmup_proba(Z, y, ses, today, warm, lda)
    acc0 = (p0[s].argmax(1) == y[day][s]).mean()
    acc1 = (p1[s].argmax(1) == y[day][s]).mean()
    assert acc1 > acc0
    assert acc1 > 0.65


def test_warmup_never_reads_labels_after_the_warmup():
    Z, y, ses = _shifted_days()
    today = 2
    warm = first_trials(ses, 10) & (ses == today)
    y2 = y.copy()
    later = (ses == today) & ~warm
    y2[later] = 1 - y2[later]
    assert np.allclose(warmup_proba(Z, y, ses, today, warm, lda),
                       warmup_proba(Z, y2, ses, today, warm, lda))


def test_replay_day_decodes_before_it_learns():
    from reverse_bci.warmup import replay_day
    Z, y, ses = _shifted_days()
    pred, true = replay_day(Z, y, ses, 2, 10, lda)
    assert len(pred) == (ses == 2).sum() - 10
    # flipping the label of the last trial cannot change any prediction
    y2 = y.copy()
    last = np.flatnonzero(ses == 2)[-1]
    y2[last] = 1 - y2[last]
    pred2, _ = replay_day(Z, y2, ses, 2, 10, lda)
    assert np.array_equal(pred, pred2)
    assert (pred == true).mean() > 0.55
