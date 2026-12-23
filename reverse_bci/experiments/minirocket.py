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


def _heldout(X, y, ses, sfreq, seed, channels=None, target_hz=None):
    from scipy.signal import resample_poly
    if channels is not None:
        X = X[:, channels]
    if target_hz:
        X, sfreq = resample_poly(X, target_hz, int(sfreq), axis=-1), float(target_hz)
    right = 0
    for today in np.unique(ses):
        tr, te = ses != today, ses == today
        F = RocketFeatures(sfreq, seed=seed).fit(X[tr]).transform(X)
        right += int((ridge_proba().fit(F[tr], y[tr]).predict(F[te]) == y[te]).sum())
    return right / len(y)


HARDWARE = {
    "2 electrodes": {},
    "EXG7 only": {"channels": [0]},
    "EXG8 only": {"channels": [1]},
    "2 electrodes, 125 Hz": {"target_hz": 125},
    "2 electrodes, 100 Hz": {"target_hz": 100},
}


def hardware(X, y, ses, sfreq, seed=0):
    out = {k: _heldout(X, y, ses, sfreq, seed, **kw) for k, kw in HARDWARE.items()}
    for name, ch in (("EXG7 only, band power", [0]), ("EXG8 only, band power", [1])):
        F = filterbank_logvar(X[:, ch], sfreq)
        right = sum(int((lda().fit(F[ses != t], y[ses != t]).predict(F[ses == t]) == y[ses == t]).sum())
                    for t in np.unique(ses))
        out[name] = right / len(y)
    return out


def _std_days(F, ses):
    Z = np.empty_like(F)
    for d in np.unique(ses):
        m = ses == d
        Z[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-8)
    return Z


def no_calibration(people, sfreq, rounds=2, weight=5):
    """Each person decoded from the others only, then after self-training."""
    out = {}
    for i, (X, y, ses) in enumerate(people):
        others = [p for j, p in enumerate(people) if j != i]
        Xo = np.concatenate([p[0] for p in others])
        yo = np.concatenate([p[1] for p in others])
        so = np.concatenate([p[2] + 100 * j for j, p in enumerate(others)])
        rocket = RocketFeatures(sfreq, seed=0).fit(Xo)
        Zo, Zt = _std_days(rocket.transform(Xo), so), _std_days(rocket.transform(X), ses)
        p = ridge_proba().fit(Zo, yo).predict_proba(Zt)
        first = float((p.argmax(1) == y).mean())
        for _ in range(rounds):
            sure = p.max(1) >= np.median(p.max(1))
            guess = p.argmax(1)
            model = ridge_proba().fit(np.r_[Zo, np.repeat(Zt[sure], weight, 0)],
                                      np.r_[yo, np.repeat(guess[sure], weight)])
            p = model.predict_proba(Zt)
        out[str(i + 1)] = {"others only": first, "others, then self-training": float((p.argmax(1) == y).mean())}
    return out


def _hardware_job(args):
    subject, data = args
    X, y, ses, sfreq, _ = load_sensors(data, subject, "pronounced", "mouth")
    return subject, hardware(X, y, ses, sfreq, seed=subject)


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


def _summarise_simple(results, analysis):
    subs = sorted(results, key=int)
    keys = list(results[subs[0]])
    lines = [f"MiniRocket, {analysis}, spoken words, each day held out (chance 25%)"]
    for k in keys:
        a = np.array([results[s][k] for s in subs])
        lines.append(f"  {k:32s} {a.mean():6.1%}  lowest person {a.min():6.1%}")
    if analysis == "no-calibration":
        a = np.array([results[s][keys[1]] for s in subs])
        b = np.array([results[s][keys[0]] for s in subs])
        lines.append(f"  self-training better for {int((a > b).sum())}/{len(a)} people, "
                     f"p={float(wilcoxon(a, b).pvalue):.3f}")
    return "\n".join(lines)


def main(argv=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--conditions", nargs="+", default=["pronounced", "inner_speech"])
    ap.add_argument("--sensors", default="mouth", choices=["mouth", "face"])
    ap.add_argument("--analysis", default="decoders", choices=["decoders", "hardware", "no-calibration"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = {}
    if a.analysis != "decoders":
        if a.analysis == "hardware":
            with ProcessPoolExecutor(a.jobs) as ex:
                res = {str(s): r for s, r in ex.map(_hardware_job, [(s, a.data) for s in a.subjects])}
        else:
            loaded = [load_sensors(a.data, s, "pronounced", "mouth") for s in a.subjects]
            res = no_calibration([(X, y, ses) for X, y, ses, _, _ in loaded], loaded[0][3])
        out = {"people": res, "summary": _summarise_simple(res, a.analysis)}
        print(out["summary"])
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(out, indent=1))
        return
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
