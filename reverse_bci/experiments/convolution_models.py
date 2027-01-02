"""Other random-convolution models from aeon against MiniRocket, for the lowest scorers.

MultiRocket and Hydra (both in aeon, BSD-3) are newer relatives of
MiniRocket. Each is fitted on two recording days and tested on the third,
on the two mouth electrodes, spoken words, with per-trial scaling, and read
with the same ridge classifier. ``minirocket+hydra`` averages the two
models' probabilities; ``minirocket x3 seeds`` averages three MiniRockets.

Run::

    python -m reverse_bci.experiments.convolution_models --data /path/to/ds003626 \\
        --out results/convolution_models.json

Processes are not used: Hydra runs on torch, which crashed in forked workers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import wilcoxon

from reverse_bci.experiments.muscle import load_sensors
from reverse_bci.speller.rocket import TARGET_HZ, RocketFeatures, per_trial_scale, ridge_proba

MODELS = ("minirocket", "multirocket", "hydra", "minirocket+hydra", "minirocket x3 seeds")


def analyse(data_dir, subject):
    from aeon.transformations.collection.convolution_based import HydraTransformer, MultiRocket
    X, y, ses, sfreq, _ = load_sensors(data_dir, subject, "pronounced", "mouth")
    X = per_trial_scale(X)
    Xr = per_trial_scale(resample_poly(X, TARGET_HZ, int(sfreq), axis=-1))
    right = dict.fromkeys(MODELS, 0)
    for today in np.unique(ses):
        tr, te = ses != today, ses == today
        feats = {
            "minirocket": RocketFeatures(sfreq, seed=0).fit(X[tr]).transform(X),
            "multirocket": np.asarray(MultiRocket(n_kernels=10_000, random_state=0, n_jobs=1)
                                      .fit(Xr[tr]).transform(Xr)),
            "hydra": np.asarray(HydraTransformer(random_state=0, n_jobs=1).fit(Xr[tr]).transform(Xr), float),
        }
        P = {}
        for k, F in feats.items():
            clf = ridge_proba().fit(F[tr], y[tr])
            P[k], cls = clf.predict_proba(F[te]), clf.classes_
            right[k] += int((cls[P[k].argmax(1)] == y[te]).sum())
        right["minirocket+hydra"] += int((cls[(P["minirocket"] + P["hydra"]).argmax(1)] == y[te]).sum())
        p = P["minirocket"].copy()
        for seed in (1, 2):
            F = RocketFeatures(sfreq, seed=seed).fit(X[tr]).transform(X)
            p += ridge_proba().fit(F[tr], y[tr]).predict_proba(F[te])
        right["minirocket x3 seeds"] += int((cls[p.argmax(1)] == y[te]).sum())
    return {k: v / len(y) for k, v in right.items()}


def summarise(res):
    base = np.array([res[s]["minirocket"] for s in sorted(res)])
    out = {}
    for k in MODELS:
        v = np.array([res[s][k] for s in sorted(res)])
        d = v - base
        out[k] = {"mean": float(v.mean()), "min": float(v.min()),
                  "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                  "wilcoxon_p_vs_minirocket": float(wilcoxon(d).pvalue) if np.any(d) else 1.0}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out", default="results/convolution_models.json")
    a = ap.parse_args(argv)
    res = {f"sub-{s:02d}": analyse(a.data, s) for s in a.subjects}
    out = {"per_subject": res, "summary": summarise(res)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
