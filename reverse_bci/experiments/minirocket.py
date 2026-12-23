"""Does MiniRocket read the two mouth electrodes better than band power?

The filter-bank decoder used so far keeps how much power each electrode has in
each frequency band over the whole attempt, and so loses *when* the muscles
fire. MiniRocket (Dempster, Schmidt and Webb, 2021, implemented in the
open-source ``aeon`` library) keeps that timing with thousands of fixed
convolution kernels and a ridge classifier on top. Like the frozen encoders in
TRIBE, only the small classifier on top is trained, which suits the 25 to 30
attempts per word that a person records in a day.

For each person, each recording day is decoded by a model that never saw it:
the kernels are fitted on the other days' signals and the classifier on their
labels. Reported per person:

- ``filterbank``: band power with shrinkage LDA (the earlier decoder).
- ``minirocket``: MiniRocket kernels with a ridge classifier.
- ``... re-centred``: the speller's adaptive decoder, which standardises each
  day on that day's own attempts without their labels.
- ``minirocket, shuffled labels``: the same with the words shuffled within
  each day, which must give chance (25%).

Run::

    python -m reverse_bci.experiments.minirocket --data /path/to/ds003626 \\
        --jobs 4 --out results/muscle/minirocket.json
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from reverse_bci.experiments.muscle import load_sensors
from reverse_bci.experiments.usefulness import filterbank_logvar, lda
from reverse_bci.speller.decoder import AdaptiveDecoder, _lda
from reverse_bci.speller.rocket import RocketFeatures, ridge_proba

VARIANTS = ["filterbank", "minirocket", "filterbank re-centred", "minirocket re-centred",
            "minirocket, shuffled labels"]


def _adaptive(F, y, ses, tr, te, factory):
    dec = AdaptiveDecoder(factory=factory).fit(F[tr], y[tr], ses[tr])
    dec.start_day(adapt=True)
    for f in F[te]:
        dec.observe(f)
    return np.array([np.argmax(dec.predict_proba(f)) for f in F[te]])


def analyse(X, y, ses, sfreq, seed=0):
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for d in np.unique(ses):
        shuffled[ses == d] = rng.permutation(y[ses == d])
    Fb = filterbank_logvar(X, sfreq)
    right = dict.fromkeys(VARIANTS, 0)
    for today in np.unique(ses):
        tr, te = ses != today, ses == today
        Fr = RocketFeatures(sfreq, seed=seed).fit(X[tr]).transform(X)
        right["filterbank"] += int((lda().fit(Fb[tr], y[tr]).predict(Fb[te]) == y[te]).sum())
        right["minirocket"] += int((ridge_proba().fit(Fr[tr], y[tr]).predict(Fr[te]) == y[te]).sum())
        right["minirocket, shuffled labels"] += int(
            (ridge_proba().fit(Fr[tr], shuffled[tr]).predict(Fr[te]) == shuffled[te]).sum())
        for name, F, factory in (("filterbank", Fb, _lda), ("minirocket", Fr, ridge_proba)):
            pred = _adaptive(F, y, ses, tr, te, factory)
            right[f"{name} re-centred"] += int((pred == y[te]).sum())
    out = {k: v / len(y) for k, v in right.items()}
    out["trials"] = int(len(y))
    return out


def _job(args):
    subject, data, condition, sensors = args
    X, y, ses, sfreq, _ = load_sensors(data, subject, condition, sensors)
    return subject, analyse(X, y, ses, sfreq, seed=subject)


def summarise(results, condition, sensors):
    subs = sorted(results, key=int)
    lines = [f"MiniRocket against band power ({condition}, {sensors}, each day decoded by a model "
             "that never saw it; chance 25%)"]
    for v in VARIANTS:
        a = np.array([results[s][v] for s in subs])
        lines.append(f"  {v:30s} {a.mean():6.1%}  lowest person {a.min():6.1%}")
    for new, old in (("minirocket", "filterbank"), ("minirocket re-centred", "filterbank re-centred")):
        a = np.array([results[s][new] for s in subs])
        b = np.array([results[s][old] for s in subs])
        p = float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
        lines.append(f"  {new} vs {old}: better for {int((a > b).sum())}/{len(a)} people, p={p:.3f}")
    return "\n".join(lines)


def main(argv=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--conditions", nargs="+", default=["pronounced", "inner_speech"])
    ap.add_argument("--sensors", default="mouth", choices=["mouth", "face"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = {}
    for c in a.conditions:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = {str(s): r for s, r in ex.map(_job, [(s, a.data, c, a.sensors) for s in a.subjects])}
        out[c] = {"people": res, "summary": summarise(res, c, a.sensors)}
        print(out[c]["summary"], flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
