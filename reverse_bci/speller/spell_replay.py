"""Replay free spelling on recorded days (see :mod:`reverse_bci.speller.spelling`).

For each person and each recorded day, the decoder is trained on their other
days. A simulated person then spells everyday sentences. Every attempt they
make is a real recorded attempt of the word they would say, drawn at random
(with replacement, since a day holds only about 12 attempts per word) from
the held-out day. Attempts are combined until the decoder is 90% sure, as on
the phrase board; left goes back or deletes after any mistake. By default the
decoder is re-centred on the held-out day's attempts, without their labels,
as a short unlabelled warm-up would do live; ``--fixed`` turns that off.

Run::

    python -m reverse_bci.speller.spell_replay --data /path/to/ds003626 \\
        --sensors mouth --out results/speller/spelling_mouth.json
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from reverse_bci.selector import EvidenceAccumulator
from reverse_bci.speller.decoder import AdaptiveDecoder
from reverse_bci.speller.spelling import spell

SENTENCES = [
    "i need water",
    "please call my daughter",
    "my back hurts",
    "turn off the light",
    "i am tired",
    "thank you for coming",
    "can you open the window",
    "i love you",
    "where is my phone",
    "please change my position",
]


def decider(F, y, rng, decoder, threshold=0.9, max_attempts=6):
    pools = {c: np.flatnonzero(y == c) for c in range(4)}
    acc = EvidenceAccumulator(4, threshold, max_attempts, "abstain")

    def decide(intended):
        f = F[rng.choice(pools[intended])]
        choice = acc.update(decoder.predict_proba(f))
        if choice is None:
            if acc.attempts >= max_attempts:
                acc.reset()
            return None
        acc.reset()
        return int(choice)
    return decide


def replay_person(F, y, ses, *, completion=True, recentre=True, seed=0, sentences=SENTENCES,
                  max_minutes=10.0):
    rng = np.random.default_rng(seed)
    rows = []
    for today in np.unique(ses):
        past, now = ses != today, ses == today
        dec = AdaptiveDecoder().fit(F[past], y[past], ses[past])
        dec.start_day(adapt=recentre)
        if recentre:
            # Re-centre once on the day's attempts, without their labels. The
            # attempts a person makes while spelling are not balanced across
            # the four words, so re-centring on them as they come would bias it.
            for f in F[now]:
                dec.observe(f)
        decide = decider(F[now], y[now], rng, dec)
        for s in sentences:
            rows.append(spell(s, decide, completion=completion, max_minutes=max_minutes))
    minutes = sum(r["minutes"] for r in rows)
    chars = sum(r["correct_chars"] for r in rows)
    return {"chars_per_minute": chars / minutes, "words_per_minute": chars / 5 / minutes,
            "sentences_finished": float(np.mean([r["done"] for r in rows])),
            "minutes_per_sentence": minutes / len(rows)}


def _job(args):
    subject, data, condition, sensors, completion, recentre = args
    from reverse_bci.experiments.usefulness import _load, filterbank_logvar
    if sensors == "eeg":
        X, y, ses, sfreq, _ = _load(data, subject, condition)
    else:
        X, y, ses, sfreq, ch = _load(data, subject, condition, signals="exg")
        X = X[:, [ch.index("EXG7"), ch.index("EXG8")]]
    F = filterbank_logvar(X, sfreq)
    return subject, replay_person(F, y, ses, completion=completion, recentre=recentre, seed=subject)


def main(argv=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--condition", default="pronounced", choices=["pronounced", "inner_speech"])
    ap.add_argument("--sensors", default="mouth", choices=["mouth", "eeg"])
    ap.add_argument("--no-completion", action="store_true", help="letters only, no whole-word choices")
    ap.add_argument("--fixed", action="store_true", help="no re-centring on the day")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    jobs = [(s, a.data, a.condition, a.sensors, not a.no_completion, not a.fixed) for s in a.subjects]
    with ProcessPoolExecutor(a.jobs) as ex:
        people = {str(s): r for s, r in ex.map(_job, jobs)}
    cpm = np.array([r["chars_per_minute"] for r in people.values()])
    fin = np.array([r["sentences_finished"] for r in people.values()])
    text = (f"Free spelling, {a.condition}, {a.sensors}, "
            f"{'with' if not a.no_completion else 'without'} word completion, "
            f"{'fixed decoder' if a.fixed else 're-centred on the day'}: "
            f"{cpm.mean():.1f} correct characters per minute (lowest person {cpm.min():.1f}, "
            f"about {cpm.mean() / 5:.1f} words per minute); {fin.mean():.0%} of sentences finished "
            f"within 10 minutes")
    for s, r in people.items():
        print(f"person {s:>2}: {r['chars_per_minute']:.1f} chars/min, finished {r['sentences_finished']:.0%}")
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"people": people, "summary": text,
                                           "sentences": SENTENCES}, indent=1))


if __name__ == "__main__":
    main()
