"""Is a sentence-category decoder reading the sentence, or the clock?

Run on Chisco (Zhang et al., 2024; OpenNeuro ds005170): people read and then
imagined saying Chinese sentences, each labeled with one of 39 semantic
categories. Sentences from the same category tend to come close together in
a run, and EEG drifts slowly during a run. So if trials are split at random,
a test trial usually has training trials of the same category recorded
seconds before or after it, and a decoder can score well by recognising
*when* a trial was recorded rather than *what* was imagined.

This script measures that directly, separately for each person:

1. ``eeg``: filter-bank log-variance features (6 bands, 125 channels) with a
   shrinkage LDA.
2. ``time only``: no EEG at all. Predicts the category of the nearest
   training trial in time within the same run. If this matches or beats the
   EEG decoder, the split is leaking time.
3. ``shifted labels``: the EEG decoder trained and tested on labels rolled
   inside each run by a random offset. Neighbouring trials still share
   categories but each label is now paired with the wrong trial's EEG, so
   any score above chance can only come from time.

Each is scored with three splits: trials at random (5 folds), whole runs held
out (5 folds) and whole recording sessions (days) held out.

Step 1, features (needs ``mne``; about 10 minutes per person)::

    python -m reverse_bci.experiments.chisco features --data /path/to/ds005170 \
        --textmaps textmaps.json --sessions runs_to_ses.txt --subject 01 \
        --out feats_sub-01.npz

``textmaps.json`` maps each sentence to its category and ships with the
Chisco code release. Step 2, the test::

    python -m reverse_bci.experiments.chisco evaluate feats_sub-0*.npz \
        --out results/chisco/sentence_category.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60), (60, 100)]
SCHEMES = ("random", "run", "session")


def _run_number(path):
    return int(re.search(r"run-0*(\d+)", path).group(1))


def extract(data: str, subject: str, textmaps: str, out: str, sessions: str | None = None) -> None:
    """Filter-bank log-variance features for every imagined-speech epoch.

    The preprocessed files in ``derivatives/preprocessed_fif`` do not name the
    session, so ``sessions`` can give a text file with one ``run session``
    pair per line (taken from the raw BIDS folders). Without it every run is
    in session 0 and the session split is skipped.
    """
    import glob

    import mne
    from scipy.signal import butter, sosfiltfilt

    with open(textmaps, encoding="utf-8") as fh:
        tm = json.load(fh)
    files = glob.glob(str(Path(data) / f"sub-{subject}" / "**" / "*imagine*_eeg.fif"),
                      recursive=True)
    files.sort(key=_run_number)
    run_to_ses = {}
    if sessions:
        with open(sessions) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) == 2:
                    ses, run = (int(x) for x in parts)
                    run_to_ses[run] = ses
    F, Y, RUN, SES, POS = [], [], [], [], []
    for f in files:
        run = _run_number(f)
        e = mne.read_epochs(f, preload=True, verbose="ERROR")
        fs = e.info["sfreq"]
        sos = [butter(4, b, btype="band", fs=fs, output="sos") for b in BANDS]
        X = e.get_data()
        words = list(e.metadata["Word"])
        F.append(np.concatenate([np.log(sosfiltfilt(s, X, axis=-1).var(-1) + 1e-30) for s in sos], 1))
        Y += [tm.get(w, -1) for w in words]
        RUN += [run] * len(words)
        SES += [run_to_ses.get(run, 0)] * len(words)
        POS += list(range(len(words)))
        print(subject, Path(f).name, len(words), flush=True)
    np.savez(out, F=np.concatenate(F), y=np.array(Y), run=np.array(RUN),
             ses=np.array(SES), pos=np.array(POS))


def _splits(scheme, y, run, ses):
    if scheme == "random":
        return list(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))
    if scheme == "run":
        return list(GroupKFold(5).split(y, y, run))
    return [(np.where(ses != s)[0], np.where(ses == s)[0]) for s in np.unique(ses)]


def _lda(F, y, tr, te):
    m = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    return m.fit(F[tr], y[tr]).predict(F[te])


def _nearest_in_time(y, run, pos, tr, te):
    fallback = np.bincount(y[tr]).argmax()
    out = np.full(len(te), fallback)
    for j, i in enumerate(te):
        same = tr[run[tr] == run[i]]
        if len(same):
            out[j] = y[same[np.argmin(np.abs(pos[same] - pos[i]))]]
    return out


def shift_within_runs(y, run, rng):
    """Roll the labels of each run by a random offset of a quarter to three quarters of its length."""
    out = y.copy()
    for r in np.unique(run):
        i = np.where(run == r)[0]
        n = len(i)
        out[i] = np.roll(y[i], rng.integers(max(1, n // 4), max(2, 3 * n // 4 + 1)))
    return out


def evaluate_person(F, y, run, ses, pos, n_shuffles=5, n_permutations=20, seed=0):
    keep = y >= 0
    F, y, run, ses, pos = F[keep], y[keep], run[keep], ses[keep], pos[keep]
    rng = np.random.default_rng(seed)
    res = {"trials": len(y), "categories": len(np.unique(y)),
           "chance_balanced": 1 / len(np.unique(y)), "majority": float(np.bincount(y).max() / len(y))}
    for scheme in SCHEMES:
        if scheme == "session" and len(np.unique(ses)) < 2:
            continue
        sp = _splits(scheme, y, run, ses)
        for name in ("eeg", "time_only"):
            pred = np.empty_like(y)
            for tr, te in sp:
                pred[te] = _lda(F, y, tr, te) if name == "eeg" else _nearest_in_time(y, run, pos, tr, te)
            res[f"{scheme}/{name}"] = {"accuracy": float((pred == y).mean()),
                                       "balanced_accuracy": float(balanced_accuracy_score(y, pred))}
        sh = []
        for _ in range(n_shuffles):
            ys = shift_within_runs(y, run, rng)
            pred = np.empty_like(ys)
            for tr, te in _splits(scheme, ys, run, ses):
                pred[te] = _lda(F, ys, tr, te)
            sh.append(float(balanced_accuracy_score(ys, pred)))
        res[f"{scheme}/eeg_shifted_labels"] = {"balanced_accuracy": float(np.mean(sh)), "each": sh}
    if n_permutations:
        real = res["run/eeg"]["balanced_accuracy"]
        null = []
        for _ in range(n_permutations):
            yp = rng.permutation(y)
            pred = np.empty_like(yp)
            for tr, te in _splits("run", yp, run, ses):
                pred[te] = _lda(F, yp, tr, te)
            null.append(float(balanced_accuracy_score(yp, pred)))
        res["run/eeg"]["permutation_p"] = (1 + sum(v >= real for v in null)) / (1 + len(null))
    return res


def summarise(people: dict) -> str:
    chance = np.mean([p["chance_balanced"] for p in people.values()])
    lines = [f"Chisco sentence categories: balanced accuracy (chance about {chance:.1%})"]
    for scheme in SCHEMES:
        row = []
        for name in ("eeg", "time_only", "eeg_shifted_labels"):
            v = [p[f"{scheme}/{name}"]["balanced_accuracy"] for p in people.values() if f"{scheme}/{name}" in p]
            if v:
                row.append(f"{name} {np.mean(v):6.1%}")
        lines.append(f"  {scheme:8s} " + " | ".join(row))
    ps = [p["run/eeg"].get("permutation_p") for p in people.values()]
    if all(x is not None for x in ps):
        lines.append("  runs held out, EEG permutation p per person: " + ", ".join(f"{x:.3f}" for x in ps))
    v = [p["run/eeg"]["balanced_accuracy"] - p["chance_balanced"] for p in people.values()]
    if len(v) > 1:
        lines.append(f"  runs held out, EEG above chance for {sum(x > 0 for x in v)}/{len(v)} people, "
                     f"Wilcoxon p={wilcoxon(v, alternative='greater').pvalue:.3f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--data", required=True)
    f.add_argument("--textmaps", required=True)
    f.add_argument("--subject", required=True)
    f.add_argument("--sessions", help="text file of 'session run' lines")
    f.add_argument("--out", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("files", nargs="+")
    e.add_argument("--shuffles", type=int, default=5)
    e.add_argument("--permutations", type=int, default=20)
    e.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "features":
        extract(a.data, a.subject, a.textmaps, a.out, a.sessions)
        return
    people = {}
    for path in a.files:
        z = np.load(path)
        name = re.search(r"sub-?(\w+?)\.npz", Path(path).name)
        people[name.group(1) if name else Path(path).stem] = evaluate_person(
            z["F"], z["y"], z["run"], z["ses"], z["pos"], n_shuffles=a.shuffles, n_permutations=a.permutations)
    text = summarise(people)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump({"people": people, "summary": text}, fh, indent=1)


if __name__ == "__main__":
    main()
