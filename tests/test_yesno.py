import numpy as np
import pytest

from reverse_bci.speller.yesno import YesNoDecoder, ask, pick_pair


def _calibration(rng, easy=(1, 3), n_per=10, days=(1, 2, 3)):
    F, y, day = [], [], []
    for d in days:
        for w in range(4):
            centre = np.zeros(6)
            if w in easy:
                centre[0] = 3.0 if w == easy[0] else -3.0
            F.append(centre + rng.normal(size=(n_per, 6)))
            y += [w] * n_per
            day += [d] * n_per
    return np.vstack(F), np.array(y), np.array(day)


def test_pick_pair_finds_the_pair_that_is_told_apart():
    F, y, day = _calibration(np.random.default_rng(0))
    pair, score = pick_pair(F, y, day)
    assert pair == (1, 3) and score > 0.95


def test_pick_pair_needs_two_days():
    F, y, day = _calibration(np.random.default_rng(0), days=(1,))
    with pytest.raises(ValueError):
        pick_pair(F, y, day)


def test_decoder_answers_and_stays_silent_when_unsure():
    rng = np.random.default_rng(1)
    F, y, _ = _calibration(rng)
    dec = YesNoDecoder(yes_word=1, no_word=3).fit(F, y)
    yes = np.r_[3.0, np.zeros(5)]
    assert dec.answer(yes).said == "Yes"
    assert dec.answer(-yes).said == "No"
    assert dec.answer(np.zeros(6), threshold=0.9).said is None
    assert "down" in dec.instructions() and "left" in dec.instructions()


def test_ask_retries_then_gives_up():
    F, y, _ = _calibration(np.random.default_rng(2))
    dec = YesNoDecoder(1, 3).fit(F, y)
    shown = []
    unsure, sure = np.zeros(6), np.r_[3.0, np.zeros(5)]
    feed = iter([unsure, sure])
    assert ask(lambda: next(feed), dec, max_attempts=3, show=shown.append) == "Yes"
    assert len(shown) == 2 and "again" in shown[0]
    shown.clear()
    assert ask(lambda: unsure, dec, max_attempts=2, show=shown.append) is None
    assert "could not tell" in shown[-1]


def test_choose_yes_no_uses_given_words_or_calibration():
    from reverse_bci.speller.app import choose_yes_no
    F, y, day = _calibration(np.random.default_rng(3))
    assert choose_yes_no(F, y, day, "up", "right") == (0, 2, None)
    yes, no, score = choose_yes_no(F, y, day)
    assert (yes, no) == (1, 3) and score > 0.9
    with pytest.raises(SystemExit):
        choose_yes_no(F, y, day, "up", None)


def test_replay_person_counts_answers_on_held_out_days():
    from reverse_bci.speller.yesno import replay_person
    F, y, day = _calibration(np.random.default_rng(4))
    r = replay_person(F, y, day)
    assert r["right"] > 0.95 and r["attempts per answer"] < 1.5 and r["answers"] > 0
