import numpy as np
import pytest

from reverse_bci.speller import BACK, AdaptiveDecoder, Board, SpellerSession, default_board
from reverse_bci.speller.app import run_speller
from reverse_bci.speller.replay import replay_day, summarise_person

UP, DOWN, RIGHT = 0, 1, 2


def test_board_rules():
    b = default_board()
    assert len(b.phrases()) == 11
    with pytest.raises(ValueError):
        Board({"a": None, "b": None, "c": None, "d": None})


def test_navigation_speaking_and_undo():
    s = SpellerSession(default_board())
    assert s.select(RIGHT).kind == "moved"          # More
    assert s.select(DOWN).kind == "moved"           # I feel
    ev = s.select(UP)
    assert ev.kind == "spoke" and ev.phrase == "I am in pain"
    assert s.node is s.board.root
    ev = s.select(BACK)
    assert ev.kind == "undid" and ev.phrase == "I am in pain" and s.spoken == []
    assert s.select(BACK).kind == "nothing"


def test_a_choice_is_confirmed_only_when_not_reversed():
    s = SpellerSession(default_board())
    s.select(RIGHT, ["a"])                          # open More
    ev = s.select(BACK, ["b"])                      # reversed: More was a mistake
    assert ev.confirmed == []
    ev = s.select(UP, ["c"])                        # Yes; the back is now kept
    assert ev.confirmed == [(["b"], BACK)]
    ev = s.select(DOWN, ["d"])                      # No; Yes is kept
    assert ev.confirmed == [(["c"], UP)]


def test_going_straight_back_in_reverses_the_back():
    s = SpellerSession(default_board())
    s.select(RIGHT, ["a"])
    s.select(BACK, ["b"])                           # a wrong back
    ev = s.select(RIGHT, ["c"])                     # straight back into More
    assert ev.confirmed == []


def test_next_direction_toward_a_phrase():
    b = default_board()
    s = SpellerSession(b)
    target = b.find("The bathroom")
    assert s.next_direction_toward(target) == RIGHT
    s.select(RIGHT)
    assert s.next_direction_toward(target) == UP
    s.select(DOWN)                                  # wrong menu
    assert s.next_direction_toward(target) == BACK
    s.select(BACK)
    s.select(UP)
    assert s.next_direction_toward(target) == DOWN
    s.select(UP)                                    # says "Water" by mistake
    assert s.next_direction_toward(target, undo_first=True) == BACK


def _days(n_per=12, shift=3.0, seed=0, n_days=3, sep=2.0):
    rng = np.random.default_rng(seed)
    F, y, ses = [], [], []
    for d in range(n_days):
        off = rng.standard_normal(8) * shift
        labels = rng.permutation(np.repeat(np.arange(4), n_per))
        for c in labels:
            f = rng.standard_normal(8) + off
            f[c] += sep
            F.append(f)
            y.append(c)
            ses.append(d)
    return np.array(F), np.array(y), np.array(ses)


def test_decoder_probabilities_and_warm_up():
    F, y, ses = _days()
    dec = AdaptiveDecoder().fit(F[ses < 2], y[ses < 2], ses[ses < 2])
    today = np.flatnonzero(ses == 2)
    dec.start_day(adapt=False)
    fixed = np.mean([dec.predict_proba(F[i]).argmax() == y[i] for i in today[16:]])
    dec.start_day()
    for i in today[:16]:
        dec.learn(F[i], y[i], seen=False)
    p = dec.predict_proba(F[today[20]])
    assert p.shape == (4,) and np.isclose(p.sum(), 1)
    warm = np.mean([dec.predict_proba(F[i]).argmax() == y[i] for i in today[16:]])
    assert warm > fixed


def test_replay_day_counts_and_uses_only_decoded_labels():
    F, y, ses = _days(n_per=20, sep=3.0)
    b = default_board()
    n = replay_day(F, y, ses, 2, "warm-up + learning", b, seed=0)
    assert n["attempts"] > 0 and n["selections"] <= n["attempts"]
    assert n["phrases_kept_right"] >= 1
    assert n["learned"] == 0 or n["learned_right"] <= n["learned"]
    s = summarise_person([n], 4.5)
    assert s["phrases_per_minute"] > 0


def test_run_speller_with_a_perfect_decoder():
    class Perfect:
        def __init__(self):
            self.learned = []

        def predict_proba(self, f):
            p = np.full(4, 0.01)
            p[int(f[0])] = 0.97
            return p / p.sum()

        def observe(self, f):
            pass

        def learn(self, f, label):
            self.learned.append(label)

    b = default_board()
    target = b.find("Thank you")
    dec = Perfect()
    out = []
    s = run_speller(lambda sess: np.array([sess.next_direction_toward(target)]), dec, b,
                    show=lambda text: None, on_phrase=out.append,
                    stop=lambda sess: "Thank you" in sess.spoken)
    assert out == ["Thank you"]
    assert s.spoken == ["Thank you"]
    assert dec.learned == [RIGHT, RIGHT]   # "More" and "Other" were kept
