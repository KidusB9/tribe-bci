"""Tests for the cross-validation helpers in reverse_bci.benchmark_clinical."""

import inspect

import numpy as np
import torch

from reverse_bci.benchmark_clinical import (
    CompactEEGNet,
    binomial_pvalue,
    train_neural_fold,
)


def _separable_data(n_per_class=24, n_channels=4, n_samples=128, seed=0):
    """Two classes that differ by a strong 10 Hz rhythm on channel 0."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / 128.0
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            trial = rng.standard_normal((n_channels, n_samples))
            if label == 1:
                trial[0] += 3.0 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
            X.append(trial)
            y.append(label)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def test_test_labels_are_not_an_input():
    # The test fold's labels must never reach the training loop.
    params = inspect.signature(train_neural_fold).parameters
    assert "y_test" not in params


def test_predictions_do_not_depend_on_test_set_order():
    X, y = _separable_data()
    tr, te = np.arange(32), np.arange(32, 48)
    torch.manual_seed(0)
    p1 = train_neural_fold(CompactEEGNet(4, 128, 2), X[tr], y[tr], X[te],
                           torch.device("cpu"), n_epochs=10)
    torch.manual_seed(0)
    rev = te[::-1]
    p2 = train_neural_fold(CompactEEGNet(4, 128, 2), X[tr], y[tr], X[rev],
                           torch.device("cpu"), n_epochs=10)
    assert p1.shape == (16,)
    np.testing.assert_array_equal(p1, p2[::-1])


def test_learns_a_separable_problem_with_validation_selection():
    X, y = _separable_data(n_per_class=60)
    tr, te = np.arange(96), np.arange(96, 120)
    torch.manual_seed(0)
    preds = train_neural_fold(CompactEEGNet(4, 128, 2), X[tr], y[tr], X[te],
                              torch.device("cpu"), n_epochs=30, val_fraction=0.25)
    assert (preds == y[te]).mean() >= 0.75


def test_binomial_pvalue():
    assert binomial_pvalue(50, 200, 4) > 0.4      # exactly chance
    assert binomial_pvalue(80, 200, 4) < 1e-4     # 40% on 4 classes
