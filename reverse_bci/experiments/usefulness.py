"""Would this decoder help a person communicate? Four checks.

Run on Nieto et al. (2022) "Thinking out loud" (OpenNeuro ds003626):

    python -m reverse_bci.experiments.usefulness --data /path/to/ds003626 \
        --condition pronounced --jobs 4 --out results/usefulness_pronounced.json

Every number comes from training on some recording sessions and testing on a
session the model never saw, separately for each person.

1. ``source``: which frequency bands and which electrodes carry the signal.
   Activity above about 30 Hz near the edge of the cap is dominated by face
   and jaw muscles, so a decoder that only works there is reading movement,
   not thought. Muscle activity also spreads to central electrodes, so a
   high-band result there is not proof of brain signal either.
2. ``selector``: the 4-option selector in :mod:`reverse_bci.selector`, which
   lets the person repeat an attempt until the decoder is confident. Reports
   accuracy per selection, how often it gives up, and bits per minute.
3. ``yesno``: a personal yes/no. For each person, the two words that are
   easiest to tell apart are picked using only their training sessions.
4. ``transfer``: whether other people's recordings can replace calibration
   for a new user (feature alignment to the user's own unlabeled session,
   then 0-8 labeled trials per word from them).
5. ``sameday``: how much a test within one sitting overstates accuracy on
   another day. Each session is scored by 5-fold cross-validation inside it
   (shuffled, as a quick demo would be) and by a model trained on it and
   tested on the other sessions.
6. ``warmup``: a short warm-up at the start of each new day
   (:mod:`reverse_bci.warmup`). The first trials of the test session are used
   to re-centre the features and as extra labeled training data; only the
   trials after them are scored, the same trials for every setting.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reverse_bci.riemannian import (TangentSpaceClassifier, covariances,
                                    log_euclidean_mean, tangent_vectors)
from reverse_bci.selector import (EvidenceAccumulator, apply_temperature,
                                  fit_temperature, simulate_selections)
from reverse_bci.warmup import first_trials, replay_day, warmup_proba

N_CLASSES = 4
FILTER_BANK = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60), (60, 100)]
SOURCE_VARIANTS = {
    # name: (band, electrodes)
    "all bands, all electrodes": ((0.5, 100), "all"),
    "1-30 Hz, all electrodes": ((1, 30), "all"),
    "30-100 Hz, all electrodes": ((30, 100), "all"),
    "1-30 Hz, central half": ((1, 30), "central"),
    "1-30 Hz, outer half": ((1, 30), "outer"),
    "30-100 Hz, central half": ((30, 100), "central"),
}


# ---------------------------------------------------------------- features

def bandpass(X: np.ndarray, lo: float, hi: float, sfreq: float) -> np.ndarray:
    sos = butter(4, [lo, min(hi, sfreq / 2 - 1)], btype="band", fs=sfreq, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def filterbank_logvar(X: np.ndarray, sfreq: float, bands=FILTER_BANK) -> np.ndarray:
    """Log power per electrode in each band: (trials, bands * electrodes)."""
    return np.concatenate(
        [np.log(bandpass(X, lo, hi, sfreq).var(axis=-1) + 1e-30) for lo, hi in bands], axis=1)


def central_and_outer(ch_names) -> tuple[np.ndarray, np.ndarray]:
    """Split electrodes into the half nearest the top of the head and the rest."""
    import mne
    pos = mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"]
    xyz = np.array([pos[c] for c in ch_names])
    polar = np.arccos(xyz[:, 2] / np.linalg.norm(xyz, axis=1))
    order = np.argsort(polar)
    half = len(order) // 2
    return np.sort(order[:half]), np.sort(order[half:])


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


MODELS = {
    # name: (factory, uses raw signals instead of filter-bank features)
    "logvar-lda": (lda, False),
    "ts-lr": (TangentSpaceClassifier, True),
}


# ---------------------------------------------------------------- helpers

def fold_proba(Ztr, ytr, ses_tr, Zte, factory, classes, calibrate=True):
    """Fit on the training sessions and return calibrated test probabilities.

    The temperature is fitted on cross-session predictions *inside* the
    training sessions, so the test trials are never used.
    """
    T = 1.0
    if calibrate and len(np.unique(ses_tr)) > 1:
        oof = np.zeros((len(ytr), len(classes)))
        for s in np.unique(ses_tr):
            m = factory().fit(Ztr[ses_tr != s], ytr[ses_tr != s])
            oof[ses_tr == s] = m.predict_proba(Ztr[ses_tr == s])
        T = fit_temperature(oof, ytr, classes)
    return apply_temperature(factory().fit(Ztr, ytr).predict_proba(Zte), T)


def session_heldout_proba(Z, y, ses, factory, classes, calibrate=True):
    """Probabilities for every trial from a model that never saw its session."""
    proba = np.zeros((len(y), len(classes)))
    for test in np.unique(ses):
        tr = ses != test
        proba[ses == test] = fold_proba(Z[tr], y[tr], ses[tr], Z[ses == test], factory,
                                        classes, calibrate)
    return proba


def session_heldout_accuracy(Z, y, ses, factory):
    correct = 0
    for test in np.unique(ses):
        tr = ses != test
        correct += (factory().fit(Z[tr], y[tr]).predict(Z[ses == test]) == y[ses == test]).sum()
    return correct / len(y)


# ---------------------------------------------------------------- analyses

def analyse_source(X, y, ses, sfreq, ch_names, models):
    central, outer = central_and_outer(ch_names)
    picks = {"all": slice(None), "central": central, "outer": outer}
    out = {}
    for name, ((lo, hi), where) in SOURCE_VARIANTS.items():
        Xv = X[:, picks[where]]
        Xf = Xv if (lo, hi) == (0.5, 100) else bandpass(Xv, lo, hi, sfreq)
        bands = [b for b in FILTER_BANK if b[0] >= lo and b[1] <= hi]
        F = filterbank_logvar(Xv, sfreq, bands)
        out[name] = {m: float(session_heldout_accuracy(Xf if MODELS[m][1] else F, y, ses, MODELS[m][0]))
                     for m in models}
    return out


SELECTOR_SETTINGS = {
    "one attempt": dict(threshold=0.999999, max_attempts=1, on_timeout="guess"),
    "always 5 attempts": dict(threshold=0.999999, max_attempts=5, on_timeout="guess"),
    "stop at 80%": dict(threshold=0.8, max_attempts=8, on_timeout="abstain"),
    "stop at 90%": dict(threshold=0.9, max_attempts=8, on_timeout="abstain"),
    "stop at 95%": dict(threshold=0.95, max_attempts=8, on_timeout="abstain"),
}


def analyse_selector(X, F, y, ses, models, seconds_per_attempt, seed):
    out = {}
    for m in models:
        factory, raw = MODELS[m]
        proba = session_heldout_proba(X if raw else F, y, ses, factory, np.arange(N_CLASSES))
        res = {}
        for name, kw in SELECTOR_SETTINGS.items():
            st = simulate_selections(proba, y, np.arange(N_CLASSES),
                                     EvidenceAccumulator(N_CLASSES, **kw), seconds_per_attempt,
                                     groups=ses, n_decisions_per_class=250, seed=seed)
            res[name] = st.__dict__
        out[m] = res
    return out


def analyse_yesno(X, F, y, ses, models, seconds_per_attempt, seed):
    pairs = list(itertools.combinations(range(N_CLASSES), 2))
    out = {}
    for m in models:
        factory, raw = MODELS[m]
        Z = X if raw else F
        correct = total = 0
        P, Y, G, chosen = [], [], [], []
        for test in np.unique(ses):
            tr = ses != test
            # choose the pair with cross-session accuracy inside the training sessions
            score = {}
            for pr in pairs:
                k = tr & np.isin(y, pr)
                score[pr] = session_heldout_accuracy(Z[k], y[k], ses[k], factory)
            pr = max(score, key=score.get)
            chosen.append([int(c) for c in pr])
            k = tr & np.isin(y, pr)
            te = (ses == test) & np.isin(y, pr)
            p = fold_proba(Z[k], y[k], ses[k], Z[te], factory, np.array(pr))
            correct += (np.array(pr)[p.argmax(1)] == y[te]).sum()
            total += te.sum()
            P.append(p)
            Y.append((y[te] == pr[1]).astype(int))
            G.append(ses[te])
        P, Y, G = np.concatenate(P), np.concatenate(Y), np.concatenate(G)
        res = {"single_attempt_accuracy": correct / total, "n_trials": int(total),
               "pairs_chosen": chosen}
        for th in (0.8, 0.9, 0.95):
            st = simulate_selections(P, Y, np.arange(2), EvidenceAccumulator(2, th, 8),
                                     seconds_per_attempt, groups=G,
                                     n_decisions_per_class=500, seed=seed)
            res[f"stop at {int(th * 100)}%"] = st.__dict__
        out[m] = res
    return out


def _align_features(F, ref):
    return (F - F[ref].mean(0)) / (F[ref].std(0) + 1e-8)


def _recentred_tangent(C, ref):
    return tangent_vectors(C, log_euclidean_mean(C[ref]))


def analyse_transfer(target, data, models, seed):
    """Train on everyone else; adapt to the target with its first session.

    ``data`` maps subject -> (trial covariances, filter-bank features, labels,
    sessions).
    """
    rng = np.random.default_rng(seed)
    _, F, y, ses = data[target]
    cal = ses == ses.min()
    test = ~cal
    others = [s for s in data if s != target]
    out = {}
    for m in models:
        raw = MODELS[m][1]
        if raw:
            C = {s: data[s][0] for s in data}
            Zo = np.concatenate([_recentred_tangent(C[s], np.ones(len(data[s][2]), bool)) for s in others])
            Zt = _recentred_tangent(C[target], cal)

            def model():
                return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        else:
            Zo = np.concatenate([_align_features(data[s][1], np.ones(len(data[s][2]), bool)) for s in others])
            Zt = _align_features(F, cal)
            model = lda
        yo = np.concatenate([data[s][2] for s in others])
        res = {}
        for k in (0, 1, 2, 4, 8):
            accs = []
            for _ in range(5 if k else 1):
                pick = (np.concatenate([rng.choice(np.flatnonzero(cal & (y == c)), k, replace=False)
                                        for c in range(N_CLASSES)]) if k else np.array([], int))
                # the user's own trials count ten times as much as anyone else's
                Ztr = np.concatenate([Zo] + [Zt[pick]] * 10)
                ytr = np.concatenate([yo] + [y[pick]] * 10)
                accs.append(float((model().fit(Ztr, ytr).predict(Zt[test]) == y[test]).mean()))
            res[f"others + {k} own per word"] = float(np.mean(accs))
        for k in (4, 8, None):
            accs = []
            for _ in range(5 if k else 1):
                pick = (np.flatnonzero(cal) if k is None else np.concatenate(
                    [rng.choice(np.flatnonzero(cal & (y == c)), k, replace=False) for c in range(N_CLASSES)]))
                accs.append(float((model().fit(Zt[pick], y[pick]).predict(Zt[test]) == y[test]).mean()))
            res[f"own only, {'whole session' if k is None else f'{k} per word'}"] = float(np.mean(accs))
        out[m] = res
    return out


def analyse_sameday(F, y, ses, seed):
    from sklearn.model_selection import StratifiedKFold
    same, other = [], []
    for s in np.unique(ses):
        m = ses == s
        Fs, ys = F[m], y[m]
        k = min(5, int(np.bincount(ys).min()))
        hit = 0
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(Fs, ys):
            hit += int((lda().fit(Fs[tr], ys[tr]).predict(Fs[te]) == ys[te]).sum())
        same.append(hit / len(ys))
        other.append(float((lda().fit(Fs, ys).predict(F[~m]) == y[~m]).mean()))
    return {"same sitting": float(np.mean(same)), "another day": float(np.mean(other))}


WARMUP_SCORE_FROM = 16  # score only trials after the first 16 of each session
WARMUP_SETTINGS = {
    # name: (warm-up trials, re-centre, use their labels)
    "no warm-up": (0, False, False),
    "re-centre on 16, no labels": (16, True, False),
    "warm-up of 4": (4, True, True),
    "warm-up of 8": (8, True, True),
    "warm-up of 16": (16, True, True),
}


def _ts_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


def _warmup_features(kind, F, C, ses, today):
    if kind == "logvar":
        return F
    # tangent space at the mean of the earlier days only
    return tangent_vectors(C, log_euclidean_mean(C[ses != today]))


def _warmup_day(kind, F, C, y, ses, today, n_warm, rec, lab, classes, past=None):
    """Probabilities for the scored trials of ``today``, trained on ``past`` sessions."""
    past = np.unique(ses) if past is None else past
    m = np.isin(ses, past)
    Fm, Cm, ym, sm = F[m], (C[m] if C is not None else None), y[m], ses[m]
    Z = _warmup_features(kind, Fm, Cm, sm, today)
    warm = first_trials(sm, n_warm) & (sm == today) if n_warm else np.zeros(len(ym), bool)
    factory = lda if kind == "logvar" else _ts_lr
    p = warmup_proba(Z, ym, sm, today, warm, factory, use_recentre=rec, use_labels=lab,
                     classes=classes)
    day = np.flatnonzero(sm == today)
    scored = np.arange(len(day)) >= WARMUP_SCORE_FROM
    keep = scored if classes is None else scored & np.isin(ym[day], classes)
    return p[keep], ym[day][keep]


def _warmup_proba_all(kind, F, C, y, ses, setting, classes=None):
    """Calibrated probabilities for every scored trial, one test session at a time."""
    n_warm, rec, lab = WARMUP_SETTINGS[setting]
    cls = np.arange(N_CLASSES) if classes is None else np.asarray(classes)
    P, Y, G = [], [], []
    for today in np.unique(ses):
        train = [s for s in np.unique(ses) if s != today]
        # temperature from the same procedure run inside the training sessions
        oof_p, oof_y = [], []
        if len(train) > 1:
            for t in train:
                p, yy = _warmup_day(kind, F, C, y, ses, t, n_warm, rec, lab, classes, past=train)
                oof_p.append(p)
                oof_y.append(yy)
        T = fit_temperature(np.concatenate(oof_p), np.concatenate(oof_y), cls) if oof_p else 1.0
        p, yy = _warmup_day(kind, F, C, y, ses, today, n_warm, rec, lab, classes)
        P.append(apply_temperature(p, T))
        Y.append(yy)
        G.append(np.full(len(yy), today))
    return np.concatenate(P), np.concatenate(Y), np.concatenate(G)


def analyse_warmup(X, F, y, ses, models, seconds_per_attempt, seed):
    C = covariances(X) if any(MODELS[m][1] for m in models) else None
    out = {}
    for m in models:
        kind = "tangent" if MODELS[m][1] else "logvar"
        res = {}
        for name in WARMUP_SETTINGS:
            P, Y, _ = _warmup_proba_all(kind, F, C, y, ses, name)
            res[name] = {"accuracy": float((P.argmax(1) == Y).mean()), "n_trials": int(len(Y))}
        # keep learning from each word once it has been decoded and confirmed
        hit = n = 0
        for today in np.unique(ses):
            Z = _warmup_features(kind, F, C, ses, today)
            pred, true = replay_day(Z, y, ses, today, WARMUP_SCORE_FROM,
                                    lda if kind == "logvar" else _ts_lr)
            hit += int((pred == true).sum())
            n += len(true)
        res["warm-up of 16, then learn during use"] = {"accuracy": hit / max(n, 1), "n_trials": n}
        # what the person gets with a warm-up of 16
        P, Y, G = _warmup_proba_all(kind, F, C, y, ses, "warm-up of 16")
        for sel in ("one attempt", "stop at 95%"):
            st = simulate_selections(P, Y, np.arange(N_CLASSES),
                                     EvidenceAccumulator(N_CLASSES, **SELECTOR_SETTINGS[sel]),
                                     seconds_per_attempt, groups=G, n_decisions_per_class=250,
                                     seed=seed)
            res[f"selector, {sel}"] = st.__dict__
        # personal yes/no: the pair is chosen on the training sessions only
        pairs = list(itertools.combinations(range(N_CLASSES), 2))
        correct = total = 0
        for today in np.unique(ses):
            tr = ses != today
            score = {pr: float((lambda P, Y: (np.array(pr)[P.argmax(1)] == Y).mean())(
                *_warmup_proba_all(kind, F[tr], None if C is None else C[tr], y[tr], ses[tr],
                                   "warm-up of 16", pr)[:2])) for pr in pairs}
            pr = max(score, key=score.get)
            p, yy = _warmup_day(kind, F, C, y, ses, today, 16, True, True, pr)
            correct += int((np.array(pr)[p.argmax(1)] == yy).sum())
            total += len(yy)
        res["yes/no, one attempt"] = {"accuracy": correct / max(total, 1), "n_trials": total}
        out[m] = res
    return out


# ---------------------------------------------------------------- driver

def _load(data_dir, subject, condition, signals="eeg"):
    from reverse_bci.training.inner_speech_dataset import InnerSpeechDataset
    ds = InnerSpeechDataset(data_dir=data_dir, subjects=[subject], condition=condition,
                            t_start=0.5, t_end=3.5, normalize=False, signals=signals)
    X = np.asarray(ds.eeg_data, dtype=np.float64)
    return X, np.asarray(ds.labels), np.asarray(ds.session_ids), ds.sfreq, list(ds.ch_names)


def _per_subject(args):
    subject, a = args
    X, y, ses, sfreq, ch = _load(a.data, subject, a.condition)
    F = filterbank_logvar(X, sfreq)
    out = {"n_trials": int(len(y))}
    if "source" in a.analyses:
        out["source"] = analyse_source(X, y, ses, sfreq, ch, a.models)
    if "selector" in a.analyses:
        out["selector"] = analyse_selector(X, F, y, ses, a.models, a.seconds_per_attempt, subject)
    if "yesno" in a.analyses:
        out["yesno"] = analyse_yesno(X, F, y, ses, a.models, a.seconds_per_attempt, subject)
    if "sameday" in a.analyses:
        out["sameday"] = analyse_sameday(F, y, ses, subject)
    if "warmup" in a.analyses:
        out["warmup"] = analyse_warmup(X, F, y, ses, a.models, a.seconds_per_attempt, subject)
    return subject, out


def _transfer_job(args):
    target, a = args
    data = {}
    for s in a.subjects:
        X, y, ses, sfreq, _ = _load(a.data, s, a.condition)
        data[s] = (covariances(X), filterbank_logvar(X, sfreq), y, ses)
        del X
    return target, analyse_transfer(target, data, a.models, target)


def _group(values, chance):
    v = np.asarray(values, dtype=float)
    p = float(wilcoxon(v - chance, alternative="greater").pvalue) if np.any(v != chance) else 1.0
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "wilcoxon_p": p}


def summarise(results, a):
    subs = sorted(results)
    lines = []
    if "source" in a.analyses:
        lines.append("Signal source (one attempt, 4 words, chance 25%)")
        for v in SOURCE_VARIANTS:
            for m in a.models:
                g = _group([results[s]["source"][v][m] for s in subs], 0.25)
                lines.append(f"  {v:28s} {m:11s} {g['mean']*100:5.1f}%  p={g['wilcoxon_p']:.3f}")
    if "selector" in a.analyses:
        lines.append("4-word selector (accuracy of selections made; bits/min with undo)")
        for m in a.models:
            for name in SELECTOR_SETTINGS:
                r = [results[s]["selector"][m][name] for s in subs]
                lines.append(
                    f"  {m:11s} {name:18s} acc {np.mean([x['accuracy'] for x in r])*100:5.1f}%  "
                    f"gives up {np.mean([x['abstain_rate'] for x in r])*100:4.1f}%  "
                    f"attempts {np.mean([x['mean_attempts'] for x in r]):4.2f}  "
                    f"utility {np.mean([x['utility_bits_per_min'] for x in r]):4.2f} b/min "
                    f"(>0 for {sum(x['utility_bits_per_min'] > 0 for x in r)}/{len(r)})")
    if "yesno" in a.analyses:
        lines.append("Personal yes/no (chance 50%)")
        for m in a.models:
            r = [results[s]["yesno"][m] for s in subs]
            g = _group([x["single_attempt_accuracy"] for x in r], 0.5)
            n_sig = sum(binomtest(int(round(x["single_attempt_accuracy"] * x["n_trials"])), x["n_trials"],
                                  0.5, alternative="greater").pvalue < 0.05 for x in r)
            lines.append(f"  {m:11s} one attempt {g['mean']*100:5.1f}%  p={g['wilcoxon_p']:.4f}  "
                         f"{n_sig}/{len(r)} people above chance alone")
            for th in ("stop at 80%", "stop at 90%", "stop at 95%"):
                acc = [x[th]["accuracy"] for x in r]
                lines.append(f"  {m:11s} {th:12s} acc {np.mean(acc)*100:5.1f}%  "
                             f"gives up {np.mean([x[th]['abstain_rate'] for x in r])*100:4.1f}%  "
                             f"attempts {np.mean([x[th]['mean_attempts'] for x in r]):4.2f}  "
                             f"80%+ for {sum(v >= 0.8 for v in acc)}/{len(r)}")
    if "sameday" in a.analyses:
        same = np.array([results[s]["sameday"]["same sitting"] for s in subs])
        other = np.array([results[s]["sameday"]["another day"] for s in subs])
        d = same - other
        p = float(wilcoxon(d, alternative="greater").pvalue) if len(d) > 1 and np.any(d) else float("nan")
        lines.append("Tested in the same sitting vs on another day (filter-bank LDA, chance 25%)")
        lines.append(f"  same sitting {same.mean()*100:5.1f}%   another day {other.mean()*100:5.1f}%   "
                     f"higher for {int((d > 0).sum())}/{len(d)}, p={p:.4f}")
    if "warmup" in a.analyses:
        lines.append(f"Daily warm-up (scored on trials after the first {WARMUP_SCORE_FROM} of each "
                     "session; chance 25%, yes/no 50%)")
        for m in a.models:
            base = [results[s]["warmup"][m]["no warm-up"]["accuracy"] for s in subs]
            for key in results[subs[0]]["warmup"][m]:
                r = [results[s]["warmup"][m][key] for s in subs]
                acc = [x["accuracy"] for x in r]
                extra = ""
                if key == "warm-up of 16, then learn during use":
                    w16 = [results[s]["warmup"][m]["warm-up of 16"]["accuracy"] for s in subs]
                    d = np.array(acc) - np.array(w16)
                    p = (float(wilcoxon(d, alternative="greater").pvalue)
                         if len(d) > 1 and np.any(d != 0) else float("nan"))
                    extra = (f"  better than warm-up of 16 alone for {int((d > 0).sum())}/{len(d)}, "
                             f"p={p:.3f}")
                if key in WARMUP_SETTINGS and key != "no warm-up":
                    better = sum(a_ > b_ for a_, b_ in zip(acc, base))
                    d = np.array(acc) - np.array(base)
                    p = (float(wilcoxon(d, alternative="greater").pvalue)
                         if len(d) > 1 and np.any(d != 0) else float("nan"))
                    extra = f"  better than no warm-up for {better}/{len(acc)}, p={p:.3f}"
                if key.startswith("selector"):
                    extra = (f"  gives up {np.mean([x['abstain_rate'] for x in r])*100:4.1f}%  "
                             f"utility {np.mean([x['utility_bits_per_min'] for x in r]):4.2f} b/min "
                             f"(>0 for {sum(x['utility_bits_per_min'] > 0 for x in r)}/{len(r)})")
                if key.startswith("yes/no"):
                    extra = f"  80%+ for {sum(v >= 0.8 for v in acc)}/{len(acc)}"
                lines.append(f"  {m:11s} {key:28s} {np.mean(acc)*100:5.1f}%{extra}")
    if "transfer" in a.analyses:
        lines.append("Calibration: other people's data vs the user's own (chance 25%)")
        for m in a.models:
            for key in results[subs[0]]["transfer"][m]:
                g = _group([results[s]["transfer"][m][key] for s in subs], 0.25)
                lines.append(f"  {m:11s} {key:28s} {g['mean']*100:5.1f}%  p={g['wilcoxon_p']:.3f}")
    return "\n".join(lines)


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True)
    p.add_argument("--condition", default="pronounced", choices=["pronounced", "inner_speech", "visualized"])
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--analyses", nargs="+", default=["source", "selector", "yesno", "transfer"],
                   choices=["source", "selector", "yesno", "transfer", "sameday", "warmup"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--seconds-per-attempt", type=float, default=4.5,
                   help="time one attempt takes, used for bits per minute (assumed)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    results = {s: {} for s in a.subjects}
    with ProcessPoolExecutor(a.jobs) as ex:
        if set(a.analyses) - {"transfer"}:
            for s, r in ex.map(_per_subject, [(s, a) for s in a.subjects]):
                results[s].update(r)
        if "transfer" in a.analyses:
            for s, r in ex.map(_transfer_job, [(s, a) for s in a.subjects]):
                results[s]["transfer"] = r
    text = summarise(results, a)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"condition": a.condition, "seconds_per_attempt": a.seconds_per_attempt,
                   "results": {str(k): v for k, v in results.items()}, "summary": text},
                  open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
