import numpy as np

from reverse_bci.speller.spelling import Spelling, huffman, next_choice, spell, symbol_weights


def test_huffman_is_prefix_free_and_favours_frequent_symbols():
    w = {"a": 10, "b": 5, "c": 1, "d": 1, "e": 1}
    code = huffman(w, 3)
    codes = list(code.values())
    assert all(not b[: len(a)] == a for a in codes for b in codes if a is not b)
    assert len(code["a"]) <= len(code["c"])


def test_word_completion_is_offered_for_a_started_word():
    w = symbol_weights("ple")
    assert "=please" in w
    assert "=please" not in symbol_weights("ple", completion=False)


def test_board_types_letters_words_and_deletes():
    b = Spelling()
    target = "please call"
    while b.text.rstrip() != target:
        b.select(next_choice(b, target))
    assert b.text.rstrip() == target
    b.select(b.BACK)
    assert b.text.rstrip() == "please cal" or b.text == "please call"


def test_perfect_decoder_spells_in_under_two_choices_per_letter():
    r = spell("please call my daughter", lambda d: d)
    assert r["done"] and r["choices"] / len("please call my daughter") < 2


def test_mistakes_are_undone():
    rng = np.random.default_rng(0)

    def noisy(d):
        return d if rng.random() < 0.85 else int(rng.choice([x for x in range(4) if x != d]))
    r = spell("i need water", noisy)
    assert r["done"] and r["text"].rstrip() == "i need water"


def test_history_offers_the_earlier_message_and_next_word(tmp_path):
    from reverse_bci.speller.spelling import History
    h = History()
    h.add("i need water")
    h.add("i need water")
    assert "#i need water" in symbol_weights("", history=h)
    assert "=need" in symbol_weights("i ", history=h)
    b = Spelling(history=h)
    b.select(next_choice(b, "i need water"))
    while b.path:
        b.select(next_choice(b, "i need water"))
    assert b.text == "i need water "
    p = tmp_path / "h.json"
    h.save(p)
    assert History.load(p).messages == {"i need water": 2}


def test_history_makes_a_repeated_message_quicker_and_a_new_one_no_slower_than_twice():
    from reverse_bci.speller.spelling import History
    def perfect(d):
        return d
    h = History()
    first = spell("please call my daughter", perfect, history=h)
    h.add("please call my daughter")
    again = spell("please call my daughter", perfect, history=h)
    new = spell("i am tired", perfect, history=h)
    plain = spell("i am tired", perfect)
    assert again["choices"] < first["choices"] / 3
    assert new["done"] and new["choices"] <= 2 * plain["choices"]
