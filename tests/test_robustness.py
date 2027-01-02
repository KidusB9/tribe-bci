import numpy as np
import pytest

from reverse_bci.experiments.robustness import DAMAGE, augment, damage
from reverse_bci.speller.rocket import per_trial_scale


def test_damage_kinds():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 2, 256))
    assert np.allclose(damage(X, "clean", 256.0, rng), X)
    assert np.allclose(damage(X, "one electrode dead", 256.0, rng, 1)[:, 1], 0)
    assert np.allclose(damage(X, "one electrode weaker", 256.0, rng, 0)[:, 0], 0.5 * X[:, 0])
    hum = damage(X, "mains hum", 256.0, rng) - X
    assert np.isclose(hum.std(), X.std(axis=(0, 2)).mean(), rtol=0.2)
    assert set(DAMAGE) >= {"clean", "broadband noise"}


def test_per_trial_scale_removes_gain_and_keeps_dead_channels():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((2, 2, 100))
    Y = X.copy()
    Y[:, 0] *= 3.0
    assert np.allclose(per_trial_scale(X), per_trial_scale(Y))
    Y[:, 1] = 0
    assert np.isfinite(per_trial_scale(Y)).all()


def test_augment_adds_copies():
    rng = np.random.default_rng(2)
    X, y = rng.standard_normal((4, 2, 50)), np.arange(4)
    A, yy = augment(X, y, rng, copies=2)
    assert A.shape == (12, 2, 50) and list(yy[:4]) == list(y)


def test_live_decoder_ignores_electrode_gain():
    pytest.importorskip("aeon")
    from reverse_bci.speller.app import Featurizer
    rng = np.random.default_rng(3)
    X = rng.standard_normal((6, 2, 384))
    feat = Featurizer("minirocket", 128.0).fit(X)
    Y = X.copy()
    Y[:, 0] *= 0.5
    assert np.allclose(feat.many(X), feat.many(Y), atol=1e-6)


def test_flat_channel_is_found_and_dropped():
    from reverse_bci.speller.app import Featurizer, flat_channels
    rng = np.random.default_rng(4)
    cal = rng.standard_normal((10, 2, 300))
    live = rng.standard_normal((2, 200))
    assert flat_channels(live, cal) == []
    live[1] = 1e-4 * rng.standard_normal(200) + 5.0  # unplugged: flat with an offset
    assert flat_channels(live, cal) == [1]
    f = Featurizer("filterbank", 100.0)
    f.channels = [0]
    assert f._clean(cal[:2]).shape[1] == 1
