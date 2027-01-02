"""How much faster is spelling when the board remembers earlier messages?

People who communicate with a spelling board say many of the same things
every day. :class:`reverse_bci.speller.spelling.History` keeps what the
person has finished writing, offers the likeliest earlier message before
the first letter and the likeliest next word after each space.

This script simulates days of use. Each day is 40 messages drawn from the
10 everyday sentences used by ``spell_replay``, with the first sentence
most frequent (weights 1/rank, an assumption; real users' repetition should
be measured in the live test). Every message is spelled by a simulated
person with a decoder that picks the intended direction with a given
accuracy, and the board learns only from messages already finished that
day. Reported: choices per character and, at the measured MiniRocket pace
(4.5 s per attempt), characters per minute. The first time a sentence comes
up is reported separately, to check that the history does not slow down
new messages.

Run::

    python -m reverse_bci.experiments.spelling_memory --out results/spelling_memory.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reverse_bci.speller.spell_replay import SENTENCES
from reverse_bci.speller.spelling import History, spell

SECONDS = 4.5


def decider(accuracy, rng):
    def decide(intended):
        if rng.random() < accuracy:
            return intended
        return int(rng.choice([d for d in range(4) if d != intended]))
    return decide


def simulate(accuracy=1.0, days=20, per_day=40, seed=0):
    rng = np.random.default_rng(seed)
    w = 1.0 / np.arange(1, len(SENTENCES) + 1)
    w /= w.sum()
    rows = {m: {"chars": 0, "choices": 0, "attempts": 0, "new_chars": 0, "new_attempts": 0}
            for m in ("no memory", "memory")}
    for _ in range(days):
        msgs = [SENTENCES[i] for i in rng.choice(len(SENTENCES), per_day, p=w)]
        for mode in rows:
            hist, seen = History(), set()
            r = np.random.default_rng(rng.integers(1 << 30))
            for m in msgs:
                out = spell(m, decider(accuracy, r), seconds_per_attempt=SECONDS,
                            history=hist if mode == "memory" else None)
                row = rows[mode]
                row["chars"] += out["correct_chars"]
                row["choices"] += out["choices"]
                row["attempts"] += out["attempts"]
                if m not in seen:
                    row["new_chars"] += out["correct_chars"]
                    row["new_attempts"] += out["attempts"]
                seen.add(m)
                if out["done"]:
                    hist.add(m)
    return {mode: {"choices_per_char": r["choices"] / r["chars"],
                   "chars_per_minute": r["chars"] / (r["attempts"] * SECONDS / 60),
                   "first_time_chars_per_minute": r["new_chars"] / (r["new_attempts"] * SECONDS / 60)}
            for mode, r in rows.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/spelling_memory.json")
    a = ap.parse_args(argv)
    out = {f"decoder {int(acc * 100)}% right": simulate(acc) for acc in (1.0, 0.95, 0.85)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
