"""Measure the whole speller on recorded EEG, as a person would use it.

For each person and each recorded day, the decoder is trained on their other
days only. A simulated user then tries to say random phrases from the board.
Each attempt they make is a real recorded trial of the direction they would
choose next, taken in recording order from that day and never reused. When
the speller says a wrong phrase, they undo it; when it opens the wrong menu,
they go back.

Settings (decided before running, the same trials and phrases for each):

- ``fixed``: the decoder from earlier days, no adaptation.
- ``warm-up``: 16 cued trials at the start of the day re-centre the decoder
  and are added to its training data; it also re-centres on every attempt.
- ``warm-up + learning``: as above, and every choice the person keeps is
  added to the training data with the label the speller decoded. It never
  sees the true label of a trial it was not told.

Run::

    python -m reverse_bci.speller.replay --data /path/to/ds003626 \
        --condition pronounced --jobs 4 --out results/speller/pronounced.json

Add ``--sensors mouth`` to decode from the two electrodes nearest the mouth
instead of the 128 scalp electrodes (see :mod:`reverse_bci.experiments.muscle`).
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from reverse_bci.selector import EvidenceAccumulator
from reverse_bci.speller.board import Board, default_board
from reverse_bci.speller.decoder import AdaptiveDecoder
from reverse_bci.speller.rocket import DECODERS, for_day, replay_features
from reverse_bci.speller.session import SpellerSession

SETTINGS = ("fixed", "warm-up", "warm-up + learning")
N_WARM = 16


def replay_day(F, y, ses, today, setting, board: Board, *, seed=0, threshold=0.9,
               max_attempts=6, n_warm=N_WARM, factory=None):
    """Simulate one day of use. Returns counts for that day.

    ``F`` may be a dict from day to features (see :func:`rocket.for_day`).
    """
    F, y, ses = np.asarray(for_day(F, today), float), np.asarray(y), np.asarray(ses)
    past = ses != today
    dec = (AdaptiveDecoder(factory=factory) if factory else AdaptiveDecoder()).fit(
        F[past], y[past], ses[past])
    adapt = setting != "fixed"
    dec.start_day(adapt=adapt)
    day = np.flatnonzero(ses == today)
    if adapt:
        for i in day[:n_warm]:
            dec.learn(F[i], y[i], seen=False)
    queues = {c: deque(i for i in day[n_warm:] if y[i] == c) for c in range(4)}

    rng = np.random.default_rng(seed)
    phrases = board.phrases()
    todo = [phrases[k] for k in rng.integers(len(phrases), size=500)]
    sess = SpellerSession(board)
    log = []  # (phrase, was it the one they wanted) for each phrase still said
    acc = EvidenceAccumulator(4, threshold, max_attempts, "abstain")
    pending = []
    n = dict(attempts=0, attempts_right=0, selections=0, selections_right=0, gave_up=0,
             wrong_phrases_said=0, learned=0, learned_right=0)
    while True:
        undo_first = bool(log) and not log[-1][1]
        d = sess.next_direction_toward(todo[0], undo_first)
        if not queues[d]:
            break                     # no recorded attempts of that word left today
        i = queues[d].popleft()
        n["attempts"] += 1
        p = dec.predict_proba(F[i])
        n["attempts_right"] += int(p.argmax() == d)
        if adapt:
            dec.observe(F[i])
        pending.append(i)
        choice = acc.update(p)
        if choice is None:
            if acc.attempts >= max_attempts:
                acc.reset()
                pending = []
                n["gave_up"] += 1
            continue
        acc.reset()
        n["selections"] += 1
        n["selections_right"] += int(choice == d)
        ev = sess.select(choice, pending)
        pending = []
        if setting == "warm-up + learning":
            for trials, label in ev.confirmed:
                for t in trials:
                    dec.learn(F[t], label)
                    n["learned"] += 1
                    n["learned_right"] += int(label == y[t])
        if ev.kind == "spoke":
            right = ev.phrase == todo[0].label
            log.append((ev.phrase, right))
            if right:
                todo.pop(0)
            else:
                n["wrong_phrases_said"] += 1
        elif ev.kind == "undid":
            phrase, right = log.pop()
            if right:                 # undid a phrase they wanted: say it again
                todo.insert(0, board.find(phrase))
    n["phrases_kept_right"] = sum(r for _, r in log)
    n["phrases_kept_wrong"] = sum(not r for _, r in log)
    n["warm_up_trials"] = n_warm if adapt else 0
    return n


def summarise_person(days, seconds_per_attempt):
    t = {k: sum(d[k] for d in days) for k in days[0]}
    minutes = t["attempts"] * seconds_per_attempt / 60
    minutes_all = (t["attempts"] + t["warm_up_trials"]) * seconds_per_attempt / 60
    return {
        **t,
        "attempt_accuracy": t["attempts_right"] / max(t["attempts"], 1),
        "selection_accuracy": t["selections_right"] / max(t["selections"], 1),
        "phrases_per_minute": t["phrases_kept_right"] / minutes if minutes else 0.0,
        "phrases_per_minute_with_warm_up": t["phrases_kept_right"] / minutes_all if minutes_all else 0.0,
        "share_of_said_phrases_right": (t["phrases_kept_right"] /
                                        max(t["phrases_kept_right"] + t["phrases_kept_wrong"], 1)),
        "learned_label_accuracy": t["learned_right"] / t["learned"] if t["learned"] else None,
    }


def _job(args):
    subject, a = args
    from reverse_bci.experiments.muscle import load_sensors
    X, y, ses, sfreq, _ = load_sensors(a.data, subject, a.condition, getattr(a, "sensors", "eeg"))
    F, factory = replay_features(X, ses, sfreq, getattr(a, "decoder", "filterbank"))
    board = Board.from_json(a.board) if a.board else default_board()
    out = {}
    for setting in SETTINGS:
        days = [replay_day(F, y, ses, s, setting, board, seed=1000 * subject + int(s),
                           threshold=a.threshold, max_attempts=a.max_attempts, factory=factory)
                for s in np.unique(ses)]
        out[setting] = summarise_person(days, a.seconds_per_attempt)
    return subject, out


def summarise(results):
    from scipy.stats import wilcoxon
    subs = sorted(results)
    lines = ["Phrase speller replayed on recorded data (each day decoded by a model trained on the "
             "person's other days)"]
    keys = [("attempt_accuracy", "one attempt right", 100, "%"),
            ("selection_accuracy", "choices right", 100, "%"),
            ("phrases_per_minute", "right phrases/min", 1, ""),
            ("phrases_per_minute_with_warm_up", "  incl. warm-up", 1, ""),
            ("share_of_said_phrases_right", "said phrases right", 100, "%")]
    for setting in SETTINGS:
        r = [results[s][setting] for s in subs]
        parts = [f"{label} {np.mean([x[k] for x in r]) * mult:5.2f}{unit}" for k, label, mult, unit in keys]
        lines.append(f"  {setting:20s} " + " | ".join(parts))
        lines.append(f"  {'':20s} people with at least one right phrase per 2 minutes: "
                     f"{sum(x['phrases_per_minute'] >= 0.5 for x in r)}/{len(r)}")
        la = [x["learned_label_accuracy"] for x in r if x["learned_label_accuracy"] is not None]
        if la:
            lines.append(f"  {'':20s} labels it learned from were right {np.mean(la) * 100:4.1f}% of the time")
    base = np.array([results[s]["fixed"]["phrases_per_minute"] for s in subs])
    for setting in SETTINGS[1:]:
        v = np.array([results[s][setting]["phrases_per_minute"] for s in subs])
        d = v - base
        p = float(wilcoxon(d, alternative="greater").pvalue) if len(d) > 1 and np.any(d) else float("nan")
        lines.append(f"  {setting} vs fixed: right phrases/min higher for {int((d > 0).sum())}/{len(d)}, "
                     f"p={p:.3f}")
    return "\n".join(lines)


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--condition", default="pronounced", choices=["pronounced", "inner_speech", "visualized"])
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--sensors", default="eeg", choices=["eeg", "face", "mouth"],
                   help="eeg: 128 scalp electrodes; face: the 8 external electrodes; "
                        "mouth: the 2 external electrodes nearest the mouth (EXG7, EXG8)")
    p.add_argument("--decoder", default="filterbank", choices=DECODERS,
                   help="filterbank: band power with LDA; minirocket: MiniRocket kernels with ridge")
    p.add_argument("--board", default=None, help="JSON phrase board (default: built-in)")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--max-attempts", type=int, default=6)
    p.add_argument("--seconds-per-attempt", type=float, default=4.5,
                   help="time one attempt takes (assumed)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as ex:
        results = dict(ex.map(_job, [(s, a) for s in a.subjects]))
    text = summarise(results)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"condition": a.condition, "sensors": a.sensors, "threshold": a.threshold, "max_attempts": a.max_attempts,
                   "seconds_per_attempt": a.seconds_per_attempt,
                   "results": {str(k): v for k, v in results.items()}, "summary": text},
                  open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
