"""Spell any message with four words.

The phrase board says 11 fixed phrases. This module lets a person spell
anything, still with only the same four words: up, down and right pick one
of three groups of letters, and left goes back a step or deletes the last
letter. Each letter is reached in a few choices because common letters get
short paths (a three-way Huffman code), and the most likely next letters
and whole words are worked out from what has been typed so far:

- **Letters:** English letter frequencies, sharpened by which common words
  still fit the word being typed.
- **Words:** once a word is started, the most likely common word that fits
  is offered as one choice, so ``ple`` can become ``please`` in one step.

:func:`spell` replays this with a simulated person who always picks the
group that holds the next letter and goes back after any mistake, so it
measures correct characters per minute for a given decoder.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable, Optional

# Letter frequencies in English text (percent), plus the space between words.
LETTER_FREQ = {
    "e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7, "s": 6.3, "h": 6.1,
    "r": 6.0, "d": 4.3, "l": 4.0, "c": 2.8, "u": 2.8, "m": 2.4, "w": 2.4, "f": 2.2,
    "g": 2.0, "y": 2.0, "p": 1.9, "b": 1.5, "v": 1.0, "k": 0.8, "j": 0.15, "x": 0.15,
    "q": 0.1, "z": 0.07, " ": 18.0,
}

# Common English words, most frequent first, with everyday care words mixed in.
# Their order gives each a Zipf weight (1 / rank).
COMMON_WORDS = """
the i to and a you it is my me of in that not no yes do have be for this
please can what want need help on with are your we he she they will
like just know go get here there now am feel so pain hurts water
call thank love tired cold hot hungry thirsty bathroom nurse doctor
family wife husband mom dad son daughter friend home bed sleep eat drink
medicine back head chest leg arm stomach light turn off tv phone music
when where who how why more less good bad okay fine sorry wait stop come
see talk tell time today tomorrow night morning up down left right open
close window door sit stand move position change pillow blanket glasses
breathe breathing sick better worse very much little again later soon
""".split()


def word_weights(words=COMMON_WORDS) -> dict[str, float]:
    out: dict[str, float] = {}
    for rank, w in enumerate(words, 1):
        out.setdefault(w, 1.0 / rank)
    return out


WORD_WEIGHTS = word_weights()


def huffman(weights: dict[str, float], k: int = 3) -> dict[str, tuple[int, ...]]:
    """A k-ary Huffman code: frequent symbols get short paths."""
    if not weights:
        return {}
    if len(weights) == 1:
        return {next(iter(weights)): (0,)}
    counter = itertools.count()
    heap = [(w, next(counter), [(s, ())]) for s, w in weights.items()]
    while (len(heap) - 1) % (k - 1):
        heap.append((0.0, next(counter), []))
    heapq.heapify(heap)
    while len(heap) > 1:
        group = [heapq.heappop(heap) for _ in range(k)]
        merged = []
        for digit, (_, _, members) in enumerate(group):
            merged += [(s, (digit,) + code) for s, code in members]
        heapq.heappush(heap, (sum(g[0] for g in group), next(counter), merged))
    return dict(heap[0][2])


class History:
    """What this person has written before, so it is quicker to write again.

    People who use spelling boards repeat themselves a lot. The history
    keeps every finished message and counts which word followed which, so
    the board can offer a whole earlier message before the first letter, and
    the likely next word after each space. Nothing is learned from a message
    until it is finished.
    """

    def __init__(self):
        self.messages: dict[str, int] = {}
        self.words: dict[str, int] = {}
        self.after: dict[str, dict[str, int]] = {}

    def add(self, message: str) -> None:
        message = " ".join(message.split())
        if not message:
            return
        self.messages[message] = self.messages.get(message, 0) + 1
        prev = ""
        for w in message.split(" "):
            self.words[w] = self.words.get(w, 0) + 1
            nxt = self.after.setdefault(prev, {})
            nxt[w] = nxt.get(w, 0) + 1
            prev = w

    def __len__(self):
        return sum(self.messages.values())

    def word_weights(self) -> dict[str, float]:
        """Common words, with the person's own words added on top."""
        total = sum(self.words.values())
        out = dict(WORD_WEIGHTS)
        for w, n in self.words.items():
            out[w] = out.get(w, 0.0) + n / total
        return out

    def next_word(self, text: str) -> tuple[str, float] | None:
        """The word most often written after the last finished word, and its share."""
        done = text.split(" ")[:-1]
        nxt = self.after.get(done[-1] if done else "", {})
        if not nxt:
            return None
        best = max(nxt, key=nxt.get)
        return best, nxt[best] / sum(nxt.values())

    def save(self, path) -> None:
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps({"messages": self.messages}, indent=1))

    @classmethod
    def load(cls, path) -> "History":
        import json
        from pathlib import Path
        h = cls()
        if path and Path(path).exists():
            for m, n in json.loads(Path(path).read_text()).get("messages", {}).items():
                for _ in range(int(n)):
                    h.add(m)
        return h

    def best_message(self) -> tuple[str, float] | None:
        if not self.messages:
            return None
        best = max(self.messages, key=self.messages.get)
        return best, self.messages[best] / len(self)


def symbol_weights(text: str, completion: bool = True, history: History | None = None) -> dict[str, float]:
    """Weights of the next symbol given the text so far.

    Symbols are single characters, ``"=word"`` to finish the current word
    as ``word`` followed by a space, or ``"#message"`` to write a whole
    earlier message at once (only before the first letter, with a history).
    """
    partial = text.split(" ")[-1]
    vocab = history.word_weights() if history is not None and len(history) else WORD_WEIGHTS
    matches = {w: p for w, p in vocab.items() if w.startswith(partial) and w != partial}
    weights = {c: f / 100 for c, f in LETTER_FREQ.items()}
    if partial:
        weights[" "] *= 2.0  # a started word is often about to end
    total = sum(matches.values())
    if total:
        nxt: dict[str, float] = {}
        for w, p in matches.items():
            c = w[len(partial)]
            nxt[c] = nxt.get(c, 0.0) + p / total
        for c in weights:
            weights[c] = 0.5 * weights[c] + 0.5 * nxt.get(c, 0.0)
        if completion and partial:
            best = max(matches, key=matches.get)
            weights["=" + best] = 0.6 * matches[best] / total
    if history is not None and len(history) and completion:
        if not partial:
            guess = history.next_word(text)
            if guess:
                weights["=" + guess[0]] = 0.6 * guess[1]
        if not text:
            msg = history.best_message()
            if msg:
                weights["#" + msg[0]] = 0.6 * msg[1]
    return weights


def label(symbol: str) -> str:
    if symbol == " ":
        return "space"
    if symbol.startswith("="):
        return symbol[1:]
    if symbol.startswith("#"):
        return f'"{symbol[1:]}"'
    return symbol


@dataclass
class Spelling:
    """State of the spelling board: three groups plus back."""

    k: int = 3
    completion: bool = True
    text: str = ""
    path: list = field(default_factory=list)
    BACK: int = 3
    history: Optional[History] = None

    def code(self) -> dict[str, tuple[int, ...]]:
        return huffman(symbol_weights(self.text, self.completion, self.history), self.k)

    def groups(self) -> dict[int, list[str]]:
        """Symbols reachable through each direction from the current step."""
        out: dict[int, list[str]] = {d: [] for d in range(self.k)}
        n = len(self.path)
        for s, c in sorted(self.code().items(), key=lambda kv: len(kv[1])):
            if list(c[:n]) == self.path and len(c) > n:
                out[c[n]].append(s)
        return out

    def options(self, show: int = 5) -> dict[int, str]:
        out = {}
        for d, syms in self.groups().items():
            names = [label(s) for s in syms]
            out[d] = (names[0] if len(names) == 1 else
                      " ".join(names[:show]) + (f" +{len(names) - show}" if len(names) > show else ""))
        out[self.BACK] = "back" if self.path else "delete"
        return out

    def select(self, d: int) -> Optional[str]:
        """Apply one choice. Returns the symbol typed, if any."""
        if d == self.BACK:
            if self.path:
                self.path.pop()
            elif self.text:
                self.text = self.text[:-1]
            return None
        self.path.append(d)
        for s, c in self.code().items():
            if list(c) == self.path:
                self.path = []
                if s.startswith("#"):
                    self.text = s[1:] + " "
                elif s.startswith("="):
                    partial = self.text.split(" ")[-1]
                    self.text = self.text[: len(self.text) - len(partial)] + s[1:] + " "
                else:
                    self.text += s
                return s
        if not any(list(c[: len(self.path)]) == self.path for c in self.code().values()):
            self.path.pop()  # an empty branch: nothing there
        return None


def next_choice(board: Spelling, target: str) -> int:
    """What a person aiming for ``target`` chooses next: the group holding the
    next letter (or the whole word, when it is offered), or back after a
    mistake."""
    if not target.startswith(board.text) or len(board.text) >= len(target):
        return board.BACK
    code = board.code()
    partial = board.text.split(" ")[-1]
    start = len(board.text) - len(partial)
    word = target[start:].split(" ")[0]
    want = target[len(board.text)]
    if board.completion and ("=" + word) in code:
        want = "=" + word
    if not board.text and ("#" + target) in code:
        want = "#" + target
    c = code[want]
    n = len(board.path)
    if list(c[:n]) != board.path:
        return board.BACK
    return c[n]


def spell(target: str, decide: Callable[[int], Optional[int]], *, seconds_per_attempt=4.5,
          max_minutes=20.0, k=3, completion=True, history: History | None = None) -> dict:
    """Simulate spelling ``target``.

    ``decide(intended)`` performs one attempt and returns the direction the
    decoder settled on, or ``None`` when it is not sure yet.
    """
    board = Spelling(k=k, completion=completion, history=history)
    attempts = choices = 0
    max_attempts = int(max_minutes * 60 / seconds_per_attempt)
    while attempts < max_attempts and board.text.rstrip() != target:
        intended = next_choice(board, target)
        attempts += 1
        got = decide(intended)
        if got is None:
            continue
        choices += 1
        board.select(got)
    done = board.text.rstrip() == target
    correct = len(target) if done else len(os_common_prefix(board.text, target))
    minutes = attempts * seconds_per_attempt / 60
    return {"done": done, "attempts": attempts, "choices": choices, "minutes": minutes,
            "correct_chars": correct, "chars_per_minute": correct / minutes if minutes else 0.0,
            "text": board.text}


def os_common_prefix(a: str, b: str) -> str:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]
