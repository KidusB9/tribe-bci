"""Does the two-electrode decoder hold up when the setup is not perfect?

At home, electrodes are put on by a carer, not a technician. They sit a
little further from the muscle on some days, one of them comes loose, the
room has mains hum, or the cable picks up noise. None of that is in the
lab recordings, so this script adds it to the held-out day only and asks
how much accuracy is lost, and whether simple changes to training win it
back.

Damage applied to every trial of the held-out day (the training days stay
clean):

- ``clean``: nothing changed.
- ``one electrode weaker``: one electrode at half amplitude, as when it sits
  further from the muscle (EXG7 and EXG8 each in turn, averaged).
- ``both electrodes stronger``: both at twice the amplitude (a board with
  a different gain).
- ``mains hum``: 60 Hz plus harmonics, as strong as the signal itself.
- ``broadband noise``: white noise at the signal's own power (0 dB SNR).
- ``one electrode dead``: one electrode reads zero (each in turn, averaged).

Training variants (MiniRocket and ridge in every case):

- ``plain``: as in ``minirocket.py``.
- ``per-trial scaling``: each electrode of each trial divided by its own
  standard deviation, in training and testing, so overall gain cancels.
- ``augmented``: per-trial scaling, plus training copies with random gain
  on each electrode (0.5 to 2), added noise and an electrode set to zero.
- ``augmented, no noise``: the same without the added noise.
- ``fallback`` (dead electrode only): the contact check finds the dead
  electrode and the board switches to a decoder trained on the other one.

All variants remove mains hum with the same notch filter as the live app,
since the app always has one available.

Run::

    python -m reverse_bci.experiments.robustness --data /path/to/ds003626 \\
        --jobs 4 --out results/robustness.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from reverse_bci.experiments.muscle import load_sensors
from reverse_bci.speller.app import remove_mains
from reverse_bci.speller.rocket import RocketFeatures, per_trial_scale, ridge_proba

MAINS = 60.0
DAMAGE = ("clean", "one electrode weaker", "both electrodes stronger", "mains hum",
          "broadband noise", "one electrode dead")
TRAINING = ("plain", "per-trial scaling", "augmented", "augmented, no noise")


def damage(X, kind, sfreq, rng, channel=0):
    """A damaged copy of X (trials, channels, samples)."""
    X = np.array(X, dtype=np.float64, copy=True)
    power = X.std(axis=(0, 2), keepdims=True)
    if kind == "one electrode weaker":
        X[:, channel] *= 0.5
    elif kind == "both electrodes stronger":
        X *= 2.0
    elif kind == "mains hum":
        t = np.arange(X.shape[-1]) / sfreq
        hum = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) / k
                  for k, f in enumerate(np.arange(MAINS, sfreq / 2, MAINS), 1))
        X += power * hum / np.sqrt(np.mean(hum ** 2))
    elif kind == "broadband noise":
        X += power * rng.standard_normal(X.shape)
    elif kind == "one electrode dead":
        X[:, channel] = 0.0
    return X


def augment(X, y, rng, copies=2, noise=True):
    """Training copies with random per-electrode gain, added noise and dropped electrodes."""
    out, labels = [X], [y]
    power = X.std(axis=(0, 2), keepdims=True)
    for _ in range(copies):
        A = X * rng.uniform(0.5, 2.0, size=X.shape[:2] + (1,))
        if noise:
            A = A + power * rng.uniform(0, 1, size=(len(X), 1, 1)) * rng.standard_normal(X.shape)
        drop = rng.random(len(X)) < 0.2
        A[drop, rng.integers(0, X.shape[1], drop.sum())] = 0.0
        out.append(A)
        labels.append(y)
    return np.concatenate(out), np.concatenate(labels)


def analyse(data_dir, subject, seed=0):
    X, y, ses, sfreq, _ = load_sensors(data_dir, subject, "pronounced", "mouth")
    X = remove_mains(X, sfreq, MAINS)
    rng = np.random.default_rng(seed)
    acc = {t: {d: [] for d in DAMAGE} for t in TRAINING}
    for today in np.unique(ses):
        tr, te = ses != today, ses == today
        tests = {}
        for d in DAMAGE:
            chans = (0, 1) if d in ("one electrode weaker", "one electrode dead") else (0,)
            tests[d] = [remove_mains(damage(X[te], d, sfreq, rng, c), sfreq, MAINS) for c in chans]
        for t in TRAINING:
            prep = (lambda Z: Z) if t == "plain" else per_trial_scale
            Xtr, ytr = X[tr], y[tr]
            if t.startswith("augmented"):
                Xtr, ytr = augment(Xtr, ytr, rng, noise=t == "augmented")
            Xtr = prep(Xtr)
            rf = RocketFeatures(sfreq, seed=seed).fit(Xtr)
            clf = ridge_proba().fit(rf.transform(Xtr), ytr)
            for d, versions in tests.items():
                a = np.mean([(clf.predict(rf.transform(prep(V))) == y[te]).mean() for V in versions])
                acc[t][d].append((float(a), int(te.sum())))
        # Fallback for a dead electrode: the contact check finds it, and the
        # board switches to a decoder trained on the other electrode alone.
        fb = []
        for c in (0, 1):
            keep = [1 - c]
            Xtr = X[tr][:, keep]
            rf = RocketFeatures(sfreq, seed=seed).fit(Xtr)
            clf = ridge_proba().fit(rf.transform(Xtr), y[tr])
            fb.append((clf.predict(rf.transform(X[te][:, keep])) == y[te]).mean())
        acc.setdefault("fallback", {"one electrode dead": []})["one electrode dead"].append(
            (float(np.mean(fb)), int(te.sum())))
    out = {t: {d: sum(a * n for a, n in v) / sum(n for _, n in v) for d, v in dd.items()}
           for t, dd in acc.items()}
    return subject, out


def _job(args):
    return analyse(*args)


def summarise(res):
    subs = sorted(res)
    out = {}
    for t in TRAINING:
        out[t] = {}
        for d in DAMAGE:
            v = np.array([res[s][t][d] for s in subs])
            out[t][d] = {"mean": float(v.mean()), "min": float(v.min())}
    v = np.array([res[s]["fallback"]["one electrode dead"] for s in subs])
    out["fallback to the other electrode"] = {"one electrode dead": {"mean": float(v.mean()), "min": float(v.min())}}
    tests = {}
    for t in TRAINING[1:]:
        for d in DAMAGE:
            a = np.array([res[s][t][d] for s in subs])
            b = np.array([res[s]["plain"][d] for s in subs])
            tests[f"{t} vs plain, {d}"] = float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0
    out["wilcoxon_p"] = tests
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results/robustness.json")
    a = ap.parse_args(argv)
    jobs = [(a.data, s) for s in a.subjects]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            res = dict(ex.map(_job, jobs))
    else:
        res = dict(map(_job, jobs))
    res = {f"sub-{s:02d}": v for s, v in res.items()}
    out = {"per_subject": res, "summary": summarise(res)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
