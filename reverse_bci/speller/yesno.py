"""A yes / no answer from a person's own two best words.

On recorded spoken words, two mouth electrodes tell apart the best pair of
words at 95% on a new day when the pair is picked on the calibration days
alone (``docs/MUSCLE.md``). This module does the same live:

- :func:`pick_pair` tries every pair of the four calibration words, holding
  out each calibration day in turn, and keeps the pair that is told apart
  best. Pairs vary between people, so this is done for each person.
- :class:`YesNoDecoder` is trained on that pair only and says nothing when
  it is unsure, so the person says the word again rather than being
  misheard.
- :func:`ask` runs one question: attempts until a confident answer, or
  gives up after ``max_attempts``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .board import DIRECTIONS


def _lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def pair_accuracy(F, y, day, pair, factory=None) -> float:
    """Accuracy telling ``pair`` apart, each calibration day held out in turn."""
    factory = factory or _lda
    keep = np.isin(y, pair)
    F, y, day = F[keep], y[keep], day[keep]
    right = 0
    for d in np.unique(day):
        te = day == d
        right += int((factory().fit(F[~te], y[~te]).predict(F[te]) == y[te]).sum())
    return right / len(y)


def pick_pair(F, y, day, factory=None) -> tuple[tuple[int, int], float]:
    """The pair of words this person's calibration days tell apart best."""
    F, y, day = np.asarray(F, float), np.asarray(y), np.asarray(day)
    if len(np.unique(day)) < 2:
        raise ValueError("need at least two calibration days to pick a pair")
    scores = {p: pair_accuracy(F, y, day, p, factory) for p in itertools.combinations(sorted(np.unique(y)), 2)}
    best = max(scores, key=scores.get)
    return (int(best[0]), int(best[1])), scores[best]


@dataclass
class Answer:
    said: Optional[str]          # "Yes", "No", or None when unsure
    confidence: float
    word: int


class YesNoDecoder:
    def __init__(self, yes_word: int, no_word: int, factory: Optional[Callable] = None):
        self.factory = factory or _lda
        if yes_word == no_word:
            raise ValueError("yes and no must be different words")
        self.yes_word, self.no_word = int(yes_word), int(no_word)
        self._model = None

    def fit(self, F, y) -> "YesNoDecoder":
        F, y = np.asarray(F, float), np.asarray(y)
        keep = np.isin(y, [self.yes_word, self.no_word])
        if len(np.unique(y[keep])) < 2:
            raise ValueError("calibration has no attempts of one of the two words")
        self._model = self.factory().fit(F[keep], y[keep])
        return self

    def answer(self, f, threshold: float = 0.9) -> Answer:
        p = self._model.predict_proba(np.asarray(f, float)[None])[0]
        k = int(np.argmax(p))
        word = int(self._model.classes_[k])
        said = None
        if p[k] >= threshold:
            said = "Yes" if word == self.yes_word else "No"
        return Answer(said, float(p[k]), word)

    def instructions(self) -> str:
        return (f"Say '{DIRECTIONS[self.yes_word]}' for Yes "
                f"and '{DIRECTIONS[self.no_word]}' for No.")


def ask(next_features: Callable[[], Optional[np.ndarray]], decoder: YesNoDecoder,
        threshold: float = 0.9, max_attempts: int = 3,
        show: Callable[[str], None] = print) -> Optional[str]:
    """Attempt until a confident answer; ``None`` if none came."""
    for attempt in range(1, max_attempts + 1):
        f = next_features()
        if f is None:
            return None
        a = decoder.answer(f, threshold)
        if a.said:
            show(f"   {a.said}  ({a.confidence:.0%} sure)")
            return a.said
        if attempt < max_attempts:
            show(f"   Not sure ({a.confidence:.0%}). Please say it again.")
    show("   I could not tell. Let's try the question again later.")
    return None


def replay_person(F, y, day, threshold=0.9, max_attempts=3, factory=None):
    """Replay each recorded day as live use, trained on the other days.

    Every recorded attempt of the two chosen words is used, in order, as the
    person's answers to questions: attempts continue until a confident
    answer or ``max_attempts``. Returns the share of answers that were right,
    attempts per answer, and how many questions got no answer.
    """
    right = answered = attempts = unanswered = 0
    from .rocket import for_day
    F_all = F
    for d in np.unique(day):
        F = np.asarray(for_day(F_all, d), float)
        tr = day != d
        (yes, no), _ = pick_pair(F[tr], y[tr], day[tr], factory)
        dec = YesNoDecoder(yes, no, factory).fit(F[tr], y[tr])
        for w in (yes, no):
            pool = list(np.flatnonzero(~tr & (y == w)))
            while pool:
                said = None
                for _ in range(max_attempts):
                    if not pool:
                        break
                    attempts += 1
                    said = dec.answer(F[pool.pop(0)], threshold).said
                    if said:
                        break
                if said is None:
                    unanswered += 1
                    continue
                answered += 1
                right += int((said == "Yes") == (w == yes))
    return {"right": right / max(answered, 1), "attempts per answer": attempts / max(answered, 1),
            "questions with no answer": unanswered, "answers": answered}


def main(argv=None):
    """Replay recorded days of ds003626 through the yes / no mode."""
    import argparse
    import json
    import os
    from pathlib import Path
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    from reverse_bci.experiments.usefulness import _load
    from .app import features
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--condition", default="pronounced", choices=["pronounced", "inner_speech"])
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--decoder", default="filterbank", choices=["filterbank", "minirocket"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    people = {}
    for s in a.subjects:
        G, y, day, sfreq, gch = _load(a.data, s, a.condition, signals="exg")
        G = G[:, [gch.index("EXG7"), gch.index("EXG8")]]
        if a.decoder == "minirocket":
            from .rocket import features_by_day, ridge_proba
            F, factory = features_by_day(G, day, sfreq), ridge_proba
        else:
            F, factory = np.array([features(e, sfreq) for e in G]), None
        people[str(s)] = r = replay_person(F, y, day, a.threshold, a.max_attempts, factory)
        print(f"person {s:2d}: right {r['right']:6.1%}, {r['attempts per answer']:.2f} attempts per answer, "
              f"{r['questions with no answer']} questions unanswered")
    acc = np.array([r["right"] for r in people.values()])
    att = np.array([r["attempts per answer"] for r in people.values()])
    text = (f"Yes / no replay, {a.condition}, two mouth electrodes, {a.decoder}, confidence {a.threshold}: "
            f"right {acc.mean():.1%} (lowest person {acc.min():.1%}), {att.mean():.2f} attempts per answer")
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"people": people, "summary": text}, indent=1))


if __name__ == "__main__":
    main()
