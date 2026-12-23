"""Can other people's recordings replace a new person's calibration?

Two mouth electrodes (EXG7 + EXG8) decode which of 4 spoken words a person
says at 86% on a new day, after about 5 minutes of that person's own
calibration (``docs/MUSCLE.md``). Calibration is a burden, above all for
someone who tires quickly. This experiment asks how much of it the other
people's recordings can replace.

For every person and every recording day held out in turn:

- ``others only``: an LDA trained on the other 9 people, no labelled
  attempts from the new person at all;
- ``own k per word``: only the new person's own k attempts per word on each
  of their other days, as in a normal calibration;
- ``others + own k per word``: both together, the new person's attempts
  repeated so that they weigh as much as all the other people together.

Features are filter-bank log power of the two mouth channels. Each recording
day is standardised with its own mean and spread, which needs no labels, so
a new person's first unlabelled attempts are enough to do it live.

Run::

    python -m reverse_bci.experiments.transfer --data /path/to/ds003626 \\
        --out results/muscle/transfer.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from reverse_bci.experiments.usefulness import _load, filterbank_logvar, lda

MOUTH = ["EXG7", "EXG8"]
KS = (0, 1, 2, 4, 8)


def standardise_days(F, day):
    """Z-score features within each recording day (no labels used)."""
    Z = np.empty_like(F)
    for d in np.unique(day):
        m = day == d
        Z[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-8)
    return Z


def pick_per_word(y, idx, k, rng):
    """``k`` random indices per word from ``idx``."""
    out = []
    for c in np.unique(y):
        pool = idx[y[idx] == c]
        out.append(rng.choice(pool, min(k, len(pool)), replace=False))
    return np.concatenate(out) if out else np.zeros(0, int)


def evaluate(people, ks=KS, weight=0, repeats=10, seed=0):
    """Accuracy per person for every setup. ``people`` maps id -> (Z, y, day).

    ``weight=0`` repeats the new person's attempts until they weigh as much as
    the other people's together; any other value repeats them that many times.
    """
    rng = np.random.default_rng(seed)
    ids = sorted(people)
    out = {}
    for p in ids:
        Z, y, day = people[p]
        others_Z = np.concatenate([people[q][0] for q in ids if q != p])
        others_y = np.concatenate([people[q][1] for q in ids if q != p])
        base = lda().fit(others_Z, others_y)
        res = {"others only": float((base.predict(Z) == y).mean())}
        for k in ks:
            if k == 0:
                continue
            own, both = [], []
            for _ in range(repeats):
                r_own = r_both = n = 0
                for d in np.unique(day):
                    te = day == d
                    tr_idx = np.concatenate([pick_per_word(y, np.flatnonzero(day == e), k, rng)
                                             for e in np.unique(day) if e != d])
                    m_own = lda().fit(Z[tr_idx], y[tr_idx])
                    r_own += int((m_own.predict(Z[te]) == y[te]).sum())
                    w = weight if weight else max(1, round(len(others_y) / len(tr_idx)))
                    Xb = np.concatenate([others_Z] + [Z[tr_idx]] * w)
                    yb = np.concatenate([others_y] + [y[tr_idx]] * w)
                    r_both += int((lda().fit(Xb, yb).predict(Z[te]) == y[te]).sum())
                    n += int(te.sum())
                own.append(r_own / n)
                both.append(r_both / n)
            res[f"own {k} per word"] = float(np.mean(own))
            res[f"others + own {k} per word"] = float(np.mean(both))
        out[str(p)] = res
    return out


def summarise(results, condition):
    people = sorted(results, key=int)
    keys = list(results[people[0]])
    lines = [f"Other people's recordings instead of calibration ({condition}, 2 mouth electrodes, "
             "new day, chance 25%)"]
    for k in keys:
        acc = np.array([results[p][k] for p in people])
        lines.append(f"  {k:28s} {acc.mean():6.1%}  lowest {acc.min():6.1%}")
    for k in [k for k in keys if k.startswith("own ")]:
        a = np.array([results[p][k] for p in people])
        b = np.array([results[p]["others + " + k] for p in people])
        if np.any(a != b):
            pval = float(wilcoxon(b - a, alternative="greater").pvalue)
            lines.append(f"  others + {k} vs {k}: better for {(b > a).sum()}/{len(people)}, p={pval:.3f}")
    return "\n".join(lines)


def load_people(data, subjects, condition):
    people = {}
    for s in subjects:
        G, y, day, sfreq, gch = _load(data, s, condition, signals="exg")
        F = filterbank_logvar(G[:, [gch.index(c) for c in MOUTH]], sfreq)
        people[s] = (standardise_days(F, day), y, day)
    return people


def main(argv=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--conditions", nargs="+", default=["pronounced"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    results, texts = {}, []
    for c in a.conditions:
        results[c] = evaluate(load_people(a.data, a.subjects, c))
        texts.append(summarise(results[c], c))
    text = "\n".join(texts)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"results": results, "summary": text}, indent=1))


if __name__ == "__main__":
    main()
