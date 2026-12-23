import numpy as np
import pytest

pytest.importorskip("aeon")

from reverse_bci.speller.app import Featurizer, _load_profile, _save_profile, fixed_length
from reverse_bci.speller.decoder import AdaptiveDecoder
from reverse_bci.speller.rocket import RocketFeatures, features_by_day, for_day, ridge_proba


def _toy(n_per=12, days=3, sfreq=128.0, seed=0):
    """Four 'words' that differ in when a burst of high-frequency activity happens."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(3 * sfreq)) / sfreq
    X, y, d = [], [], []
    for day in range(days):
        for w in range(4):
            for _ in range(n_per):
                x = rng.normal(size=(2, t.size)) * 0.3
                on = (t > 0.4 + 0.5 * w) & (t < 0.8 + 0.5 * w)
                x[:, on] += np.sin(2 * np.pi * 40 * t[on]) * (1 + 0.2 * rng.normal())
                X.append(x)
                y.append(w)
                d.append(day)
    return np.array(X), np.array(y), np.array(d), sfreq


def test_minirocket_decodes_timing_on_a_new_day():
    X, y, d, sfreq = _toy()
    F = features_by_day(X, d, sfreq, seed=0)
    assert set(F) == {0, 1, 2}
    Fd = for_day(F, 2)
    tr = d != 2
    dec = AdaptiveDecoder(factory=ridge_proba).fit(Fd[tr], y[tr], d[tr])
    p = np.array([dec.predict_proba(f) for f in Fd[~tr]])
    assert np.allclose(p.sum(1), 1)
    assert (p.argmax(1) == y[~tr]).mean() > 0.9


def test_rocket_needs_fit_and_keeps_shape():
    X, *_ , sfreq = _toy(n_per=2, days=1)
    with pytest.raises(RuntimeError):
        RocketFeatures(sfreq).transform(X)
    Z = RocketFeatures(sfreq, n_kernels=84).fit(X).transform(X)
    assert Z.shape[0] == len(X)


def test_featurizer_and_profile_round_trip(tmp_path):
    X, y, d, sfreq = _toy(n_per=3, days=2)
    feat = Featurizer("minirocket", sfreq).fit(X)
    assert feat(X[0]).shape == feat.many(X[:1])[0].shape
    assert fixed_length(X[0][:, :10], 20).shape == (2, 20)
    path = tmp_path / "p.npz"
    _save_profile(path, feat.many(X), y, d, X)
    F2, y2, d2, X2 = _load_profile(path)
    assert X2.shape == X.shape and (y2 == y).all()
    _save_profile(path, F2, y, d)            # an old-style profile without raw attempts
    assert _load_profile(path)[3].shape[0] == 0
    with pytest.raises(SystemExit):
        Featurizer("minirocket", sfreq).fit(np.zeros((0, 2, 10)))
