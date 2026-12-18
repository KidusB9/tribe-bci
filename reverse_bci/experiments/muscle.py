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
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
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


def _bands_for(sfreq):
    return [b for b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60), (60, 100)] if b[0] < sfreq / 2 - 1]


def calibration_subset(y, ses, train, n, rng):
    """Indices of ``n`` random training trials per word from each training day."""
    picked = []
    for day in np.unique(ses[train]):
        for c in np.unique(y):
            pool = train[(ses[train] == day) & (y[train] == c)]
            picked.append(rng.choice(pool, min(n, len(pool)), replace=False))
    return np.concatenate(picked)


def practical(G, y, ses, sfreq, gch, seed=0):
    """What a two-electrode setup needs (see the module docstring)."""
    rng = np.random.default_rng(seed)
    mouth = [gch.index(c) for c in MOUTH]
    F = filterbank_logvar(G[:, mouth], sfreq)
    days = np.unique(ses)
    out = {}
    for n in (2, 4, 8):
        accs = []
        for _ in range(10):
            right = 0
            for t in days:
                tr = calibration_subset(y, ses, np.flatnonzero(ses != t), n, rng)
                right += int((lda().fit(F[tr], y[tr]).predict(F[ses == t]) == y[ses == t]).sum())
            accs.append(right / len(y))
        out[f"{n} attempts per word per training day"] = float(np.mean(accs))
    out["all attempts"] = float(session_heldout_accuracy(F, y, ses, lda))
    right = 0
    for t in days:
        tr = ses == [d for d in days if d != t][-1]
        right += int((lda().fit(F[tr], y[tr]).predict(F[ses == t]) == y[ses == t]).sum())
    out["one training day"] = right / len(y)
    for fs in (200, 128):
        Gr = resample_poly(G[:, mouth], fs, int(sfreq), axis=-1)
        out[f"{fs} Hz"] = float(session_heldout_accuracy(filterbank_logvar(Gr, fs, _bands_for(fs)), y, ses, lda))
    # EXG2 is EXG1 with the sign flipped, so it is left out of the pairs.
    single = {c: filterbank_logvar(G[:, [i]], sfreq) for i, c in enumerate(gch) if c != "EXG2"}
    pairs = list(itertools.combinations(sorted(single), 2))

    def pair_features(p):
        return np.c_[single[p[0]], single[p[1]]]
    right = 0
    for t in days:
        tr = ses != t
        best = max(pairs, key=lambda p: session_heldout_accuracy(pair_features(p)[tr], y[tr], ses[tr], lda))
        Fp = pair_features(best)
        right += int((lda().fit(Fp[tr], y[tr]).predict(Fp[~tr]) == y[~tr]).sum())
    out["best pair for each person, picked on training days"] = right / len(y)
    return out


def _practical_job(args):
    subject, condition, data = args
    G, y, ses, sfreq, gch = _load(data, subject, condition, signals="exg")
    return subject, condition, practical(G, y, ses, sfreq, gch, seed=subject)


def summarise_practical(results):
    lines = ["What two face electrodes need (EXG7 + EXG8, one attempt, chance 25%, each day held out)"]
    for condition, people in results.items():
        lines.append(f"  {condition}")
        for k in people[sorted(people)[0]]:
            acc = np.array([people[s][k] for s in sorted(people)])
            lines.append(f"    {k:52s} {acc.mean():6.1%}  lowest {acc.min():6.1%}")
    return "\n".join(lines)


WORDS = ["up", "down", "right", "left"]


def yes_no(G, y, ses, sfreq, gch, thresholds=(0.5, 0.8, 0.9, 0.95)):
    """Two-answer accuracy for every pair of words, on EXG7 + EXG8 alone.

    For each pair, an LDA is trained on two days and tested on the third.
    With a confidence threshold, the board says nothing when the larger of the
    two probabilities is below it, so the person repeats the word; we report
    how often an answer is given and how often a given answer is right.
    """
    mouth = [gch.index(c) for c in MOUTH]
    F = filterbank_logvar(G[:, mouth], sfreq)
    out = {}
    for a, b in itertools.combinations(sorted(np.unique(y)), 2):
        keep = np.isin(y, [a, b])
        Fp, yp, sp = F[keep], y[keep], ses[keep]
        prob = np.zeros(len(yp))
        pred = np.zeros(len(yp), dtype=yp.dtype)
        for t in np.unique(sp):
            tr, te = sp != t, sp == t
            m = lda().fit(Fp[tr], yp[tr])
            P = m.predict_proba(Fp[te])
            prob[te] = P.max(1)
            pred[te] = m.classes_[P.argmax(1)]
        row = {}
        for th in thresholds:
            said = prob >= th
            row[f"{th:.2f}"] = {"answered": float(said.mean()),
                                "right when answered": float((pred[said] == yp[said]).mean()) if said.any() else float("nan")}
        out[f"{WORDS[int(a)]} / {WORDS[int(b)]}"] = row
    # Picking the best pair after seeing every day would flatter it, so also
    # pick each person's pair on the training days only.
    pairs = list(itertools.combinations(sorted(np.unique(y)), 2))
    right = total = 0
    for t in np.unique(ses):
        tr = ses != t

        def score(p):
            k = tr & np.isin(y, p)
            return session_heldout_accuracy(F[k], y[k], ses[k], lda)
        best = max(pairs, key=score)
        k_tr, k_te = tr & np.isin(y, best), ~tr & np.isin(y, best)
        right += int((lda().fit(F[k_tr], y[k_tr]).predict(F[k_te]) == y[k_te]).sum())
        total += int(k_te.sum())
    out["pair picked on training days"] = {"right": right / total}
    return out


def _yesno_job(args):
    subject, condition, data = args
    G, y, ses, sfreq, gch = _load(data, subject, condition, signals="exg")
    return subject, condition, yes_no(G, y, ses, sfreq, gch)


def summarise_yesno(results):
    lines = ["Yes / no from two face electrodes (EXG7 + EXG8, each day held out, chance 50%)"]
    for condition, people in results.items():
        lines.append(f"  {condition}")
        subj = sorted(people)
        picked = np.array([people[s]["pair picked on training days"]["right"] for s in subj])
        lines.append(f"    each person's best pair, picked on training days: right {picked.mean():6.1%} "
                     f"(lowest person {picked.min():6.1%})")
        for pair in people[subj[0]]:
            if pair == "pair picked on training days":
                continue
            lines.append(f"    {pair}")
            for th in people[subj[0]][pair]:
                ans = np.array([people[s][pair][th]["answered"] for s in subj])
                ok = np.array([people[s][pair][th]["right when answered"] for s in subj])
                lines.append(f"      confidence >= {th}: answers {ans.mean():6.1%} of attempts, "
                             f"right {np.nanmean(ok):6.1%} (lowest person {np.nanmin(ok):6.1%})")
    return "\n".join(lines)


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
    ap.add_argument("--analyses", nargs="+", default=["sensors"], choices=["sensors", "practical", "yesno"])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    jobs = [(s, c, a.data) for c in a.conditions for s in a.subjects]
    texts, results = [], {}
    for analysis, job, summary in (("sensors", _job, summarise),
                                   ("practical", _practical_job, summarise_practical),
                                   ("yesno", _yesno_job, summarise_yesno)):
        if analysis not in a.analyses:
            continue
        with ProcessPoolExecutor(a.jobs) as ex:
            done = list(ex.map(job, jobs))
        part = {}
        for s, c, r in done:
            part.setdefault(c, {})[str(s)] = r
        results[analysis] = part
        texts.append(summary(part))
    if a.analyses == ["sensors"]:
        results = results["sensors"]
    text = "\n".join(texts)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump({"results": results, "summary": text}, fh, indent=1)


if __name__ == "__main__":
    main()
