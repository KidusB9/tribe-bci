import numpy as np
import pytest

from reverse_bci.selector import (
    EvidenceAccumulator, apply_temperature, fit_temperature, simulate_selections,
    utility_bits_per_minute, wolpaw_bits,
)


def test_wolpaw_bits_known_values():
    assert wolpaw_bits(1.0, 4) == pytest.approx(2.0)
    assert wolpaw_bits(0.25, 4) == 0.0
    assert wolpaw_bits(0.2, 4) == 0.0
    assert 0 < wolpaw_bits(0.5, 4) < 2


def test_utility_is_zero_at_or_below_half():
    assert utility_bits_per_minute(0.5, 4, 5.0) == 0.0
    assert utility_bits_per_minute(0.4, 4, 5.0) == 0.0
    # perfect 4-choice selector, one selection per 6 s: log2(3) * 10 per minute
    assert utility_bits_per_minute(1.0, 4, 6.0) == pytest.approx(np.log2(3) * 10)


def test_accumulator_stops_when_confident():
    acc = EvidenceAccumulator(4, threshold=0.9, max_attempts=10)
    p = np.array([0.6, 0.2, 0.1, 0.1])
    choice, n = None, 0
    while choice is None:
        choice = acc.update(p)
        n += 1
    assert choice == 0
    # posterior for option 0 after k attempts is 6^k / (6^k + 2^k + 2):
    # 0.857 after two, 0.956 after three
    assert n == 3


def test_accumulator_abstains_or_guesses_at_timeout():
    flat = np.full(4, 0.25)
    abst = EvidenceAccumulator(4, threshold=0.9, max_attempts=3, on_timeout="abstain")
    guess = EvidenceAccumulator(4, threshold=0.9, max_attempts=3, on_timeout="guess")
    weak = np.array([0.3, 0.25, 0.25, 0.2])
    assert [abst.update(flat) for _ in range(3)] == [None] * 3
    assert abst.finished
    out = [guess.update(weak) for _ in range(3)]
    assert out[:2] == [None, None] and out[2] == 0


def test_accumulator_rejects_bad_arguments():
    with pytest.raises(ValueError):
        EvidenceAccumulator(4, threshold=1.0)
    with pytest.raises(ValueError):
        EvidenceAccumulator(4, on_timeout="maybe")


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 4, n)
    # true probabilities: 40% on the right class
    true_p = np.full((n, 4), 0.2)
    true_p[np.arange(n), y] = 0.4
    # sample labels from true_p, then report an overconfident version
    y = np.array([rng.choice(4, p=row) for row in true_p])
    shown = apply_temperature(true_p, 0.3)
    t = fit_temperature(shown, y, np.arange(4))
    # shown = true_p ** (1 / 0.3), so undoing it needs T close to 1 / 0.3
    assert 2.5 < t < 4.5


def test_simulation_on_a_useless_decoder_stays_at_chance():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.integers(0, 4, n)
    proba = rng.dirichlet(np.ones(4) * 5, size=n)
    st = simulate_selections(proba, y, np.arange(4),
                             EvidenceAccumulator(4, threshold=0.99999, max_attempts=1, on_timeout="guess"),
                             seconds_per_attempt=4.5, n_decisions_per_class=500, seed=0)
    assert abs(st.accuracy - 0.25) < 0.05
    assert st.utility_bits_per_min == 0.0


def test_simulation_with_accumulation_beats_single_attempt():
    rng = np.random.default_rng(2)
    n = 800
    y = rng.integers(0, 4, n)
    proba = np.full((n, 4), 0.2)
    hit = rng.random(n) < 0.45
    lab = np.where(hit, y, (y + rng.integers(1, 4, n)) % 4)
    proba[np.arange(n), lab] = 0.4
    proba /= proba.sum(1, keepdims=True)
    groups = rng.integers(0, 3, n)
    single = simulate_selections(proba, y, np.arange(4),
                                 EvidenceAccumulator(4, threshold=0.99999, max_attempts=1, on_timeout="guess"),
                                 4.5, groups=groups, n_decisions_per_class=300)
    multi = simulate_selections(proba, y, np.arange(4),
                                EvidenceAccumulator(4, threshold=0.9, max_attempts=8),
                                4.5, groups=groups, n_decisions_per_class=300)
    assert multi.accuracy > single.accuracy + 0.2
    assert multi.mean_attempts > 1
