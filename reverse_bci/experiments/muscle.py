"""How much of the decoded signal is brain, and how much is face muscle?

Nieto et al. (2022) recorded 8 external electrodes (EXG1-EXG8) around the
eyes and mouth alongside the 128 scalp electrodes. They are stored next to
the EEG in ``derivatives/sub-XX/ses-YY/sub-XX_ses-YY_exg-epo.fif``. EXG1 and
EXG2 carry the same signal with opposite sign. When people say the word
aloud, power above 30 Hz rises most on EXG7 and EXG8 (about 13 and 34 times
the inner-speech level, median over people), so those two sit closest to the
muscles used to speak.

For each person, condition and sensor set, a filter-bank LDA is trained on
two recording days and tested on the third:

- ``eeg``: the 128 scalp electrodes, as everywhere else in this project.
- ``face``: the 8 external electrodes alone.
- ``mouth``: EXG7 and EXG8 alone, the two most speech-responsive sensors.
- ``eeg + face``: both together.
- ``eeg minus face``: scalp EEG after removing, at every time point, what a
  linear map from the 8 external electrodes predicts (fitted on the training
  days only).
- ``eeg minus face, 1-30 Hz, central``: the same, keeping only slow rhythms
  on the half of the cap furthest from the face.

Run::

    python -m reverse_bci.experiments.muscle --data /path/to/ds003626 \\
        --jobs 4 --out results/muscle/sensors.json

The ``exg-epo.fif`` files are part of the OpenNeuro derivatives; download
them next to the ``eeg-epo.fif`` files.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from reverse_bci.experiments.usefulness import (
    _load,
    bandpass,
    central_and_outer,
    filterbank_logvar,
    lda,
    session_heldout_accuracy,
)

LOW_BANDS = [(1, 4), (4, 8), (8, 13), (13, 30)]
MOUTH = ["EXG7", "EXG8"]
# name: (file kind, channels or None for all)
SENSORS = {"eeg": ("eeg", None), "face": ("exg", None), "mouth": ("exg", MOUTH)}
VARIANTS = ["eeg", "face", "mouth", "eeg + face", "eeg minus face",
            "eeg minus face, 1-30 Hz, central"]


def load_sensors(data_dir, subject, condition, sensors="eeg"):
    """Trials from one sensor set: X, labels, day of each trial, sampling rate, channel names."""
    kind, channels = SENSORS[sensors]
    X, y, ses, sfreq, ch = _load(data_dir, subject, condition, signals=kind)
    if channels:
        idx = [ch.index(c) for c in channels]
        X, ch = X[:, idx], [ch[i] for i in idx]
    return X, y, ses, sfreq, ch


def remove_linear(E, G, train):
    """Subtract from E (trials, channels, time) what a least-squares map from G predicts.

    The map is fitted on the ``train`` trials only, over all their samples.
    """
    A = G[train].transpose(0, 2, 1).reshape(-1, G.shape[1])
    B = E[train].transpose(0, 2, 1).reshape(-1, E.shape[1])
    W, *_ = np.linalg.lstsq(A, B, rcond=None)
    return E - np.einsum("ngt,gc->nct", G, W)


def analyse(E, G, y, ses, sfreq, ch_names, mouth_idx):
    central, _ = central_and_outer(ch_names)
    Fe = filterbank_logvar(E, sfreq)
    Fg = filterbank_logvar(G, sfreq)
    out = {
        "eeg": session_heldout_accuracy(Fe, y, ses, lda),
        "face": session_heldout_accuracy(Fg, y, ses, lda),
        "mouth": session_heldout_accuracy(filterbank_logvar(G[:, mouth_idx], sfreq), y, ses, lda),
        "eeg + face": session_heldout_accuracy(np.c_[Fe, Fg], y, ses, lda),
    }
    Eb, Gb = bandpass(E, 0.5, 100, sfreq), bandpass(G, 0.5, 100, sfreq)
    right = {"eeg minus face": 0, "eeg minus face, 1-30 Hz, central": 0}
    for day in np.unique(ses):
        tr, te = ses != day, ses == day
        clean = remove_linear(Eb, Gb, tr)
        for name, F in (("eeg minus face", filterbank_logvar(clean, sfreq)),
                        ("eeg minus face, 1-30 Hz, central",
                         filterbank_logvar(clean[:, central], sfreq, LOW_BANDS))):
            right[name] += int((lda().fit(F[tr], y[tr]).predict(F[te]) == y[te]).sum())
    out.update({k: v / len(y) for k, v in right.items()})
    return {k: float(v) for k, v in out.items()}


def _job(args):
    subject, condition, data = args
    E, y, ses, sfreq, ch = _load(data, subject, condition)
    G, yg, sesg, _, gch = _load(data, subject, condition, signals="exg")
    if not (np.array_equal(y, yg) and np.array_equal(ses, sesg)):
        raise ValueError(f"subject {subject}: EEG and external trials do not match")
    return subject, condition, analyse(E, G, y, ses, sfreq, ch, [gch.index(c) for c in MOUTH])


def summarise(results):
    lines = ["Brain or face muscle? One attempt, 4 words, chance 25%, each day held out"]
    for condition, people in results.items():
        lines.append(f"  {condition}")
        for v in VARIANTS:
            acc = np.array([people[s][v] for s in sorted(people)])
            p = float(wilcoxon(acc - 0.25, alternative="greater").pvalue) if len(acc) > 1 else float("nan")
            lines.append(f"    {v:34s} {acc.mean():6.1%}  above chance for {(acc > 0.25).sum()}/{len(acc)}"
                         f"  p={p:.3f}")
    return "\n".join(lines)


def main(argv=None):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--conditions", nargs="+", default=["pronounced", "inner_speech"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    jobs = [(s, c, a.data) for c in a.conditions for s in a.subjects]
    with ProcessPoolExecutor(a.jobs) as ex:
        done = list(ex.map(_job, jobs))
    results = {}
    for s, c, r in done:
        results.setdefault(c, {})[str(s)] = r
    text = summarise(results)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump({"results": results, "summary": text}, fh, indent=1)


if __name__ == "__main__":
    main()
