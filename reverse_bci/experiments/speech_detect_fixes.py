"""Fewer false starts when the person records only a minute of sitting still.

``speech_detect.py --analysis calibration`` showed that with 10 still
periods per calibration day the detector fires about once a minute during
silence, against 0.2 times with all silent trials. This script compares two
fixes on held-out days, for 10 and 20 still periods per day: repeating the
still windows so both classes weigh the same in training ("balanced"), and
a stricter trigger (p >= 0.95 on three windows in a row, which adds 0.25 s).

Run::

    python -m reverse_bci.experiments.speech_detect_fixes --data /path/to/ds003626 \\
        --jobs 4 --out results/speech_detect_fixes.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from reverse_bci.experiments.speech_detect import (
    _detector_probs,
    _load_mouth,
    triggers,
    windows,
)

# name, still periods per training day, balanced, threshold, windows in a row
VARIANTS = [
    ("10 still", 10, False, 0.8, 2),
    ("10 still, balanced", 10, True, 0.8, 2),
    ("10 still, stricter trigger", 10, False, 0.95, 3),
    ("10 still, balanced, stricter", 10, True, 0.95, 3),
    ("20 still, balanced", 20, True, 0.8, 2),
    ("20 still, balanced, stricter", 20, True, 0.95, 3),
]



def job(args):
    data_dir, s = args
    Xs, ses_s, Xq, ses_q, sfreq = _load_mouth(data_dir, s)
    Ws, _ = windows(Xs, sfreq)
    Wq, _ = windows(Xq, sfreq)
    rng = np.random.default_rng(100 + s)
    out = {v[0]: [0, 0] for v in VARIANTS}
    for today in np.unique(ses_s):
        te_s, te_q = ses_s == today, ses_q == today
        Wte = np.concatenate([Ws[te_s], Wq[te_q]])
        cache = {}
        for name, n, balanced, thr, run in VARIANTS:
            if (n, balanced) not in cache:
                keep = np.concatenate([rng.choice(np.flatnonzero(ses_q == d), n, replace=False)
                                       for d in np.unique(ses_q[~te_q])])
                Wneg = Wq[keep]
                if balanced:
                    Wneg = np.repeat(Wneg, int(np.ceil((~te_s).sum() / len(keep))), axis=0)
                Wtr = np.concatenate([Ws[~te_s], Wneg])
                ytr = np.r_[np.ones((~te_s).sum(), int), np.zeros(len(Wneg), int)]
                cache[(n, balanced)] = _detector_probs("minirocket", Wtr, ytr, Wte, sfreq, 0)
            P, k = cache[(n, balanced)], int(te_s.sum())
            out[name][0] += sum(bool(triggers(p, thr, run)) for p in P[:k])
            out[name][1] += sum(len(triggers(p, thr, run)) for p in P[k:])
    minutes = len(Xq) * (Xq.shape[-1] / sfreq) / 60
    return s, {k: (v[0] / len(Xs), v[1] / minutes) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/speech_detect_fixes.json")
    a = ap.parse_args(argv)
    with ProcessPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(job, [(a.data, s) for s in range(1, 11)]))
    summary = {}
    for name, *_ in VARIANTS:
        d = np.array([res[s][name][0] for s in res])
        f = np.array([res[s][name][1] for s in res])
        summary[name] = {"detected_mean": float(d.mean()), "detected_min": float(d.min()),
                         "false_per_min_mean": float(f.mean()), "false_per_min_max": float(f.max())}
    out = {"per_subject": {f"sub-{s:02d}": {k: {"detected": v[0], "false_triggers_per_min": v[1]}
                                            for k, v in r.items()} for s, r in res.items()},
           "summary": summary}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
