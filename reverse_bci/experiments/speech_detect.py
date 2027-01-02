"""Can two mouth electrodes tell when someone is trying to speak at all?

A live speller cannot wait for a cue: it has to notice on its own that the
person has started to mouth a word, and stay quiet the rest of the time.
Otherwise it types words out of idle moments.

ds003626 has no long stretches of free rest, but it does have thousands of
seconds in which people sit in front of the same screen, think of one of
the four words and keep their mouth still: the inner-speech and visualized
trials. Those are the hardest kind of "not speaking" for a detector, since
the person is attending and preparing the word, only not moving. Spoken
trials are the positive class.

For each person and each recording day held out in turn:

1. Both conditions are cut into 1-second windows every 0.25 s over the
   0.5 to 3.5 s action interval (9 windows per trial).
2. A detector is trained on the windows from the other two days. Two
   detectors are compared: MiniRocket with ridge, and a plain baseline of
   log power from 30 to 100 Hz on each electrode with LDA (a simple muscle
   "voice activity detector").
3. On the held-out day a trial counts as a trigger when two windows in a
   row reach the probability threshold. We report the share of spoken
   trials that trigger, how soon the trigger comes, and how many false
   triggers per minute the silent trials produce.
4. A gated 5-way decoder (four words or "no speech") is scored on all
   held-out trials: the word decoder from ``minirocket.py`` is only asked
   when the detector triggers.
5. Control: the same pipeline with the speaking and silent labels shuffled
   within each training day should fall to chance.

Caveat: in this dataset spoken and silent trials come from different runs
of the same day, so the detector could in principle pick up something about
the run. Holding out whole days rules out memorising a session, and the
shuffled control rules out leakage in the pipeline, but only a live test
with free rest can confirm the false-trigger rate.

Run::

    python -m reverse_bci.experiments.speech_detect --data /path/to/ds003626 \\
        --jobs 4 --out results/speech_detect.json

``--analysis calibration`` asks how much of the person's own "sitting
still" recording the detector needs: it keeps all spoken attempts from the
training days but only 5 or 10 silent trials per training day (the live
app records 10 still periods per calibration day by default), and also
tests a detector trained only on the other nine people.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

from reverse_bci.experiments.muscle import load_sensors
from reverse_bci.experiments.usefulness import lda
from reverse_bci.speller.rocket import RocketFeatures, ridge_proba

WIN_S, STEP_S = 1.0, 0.25
THRESHOLDS = (0.5, 0.8, 0.9)
SILENT = ("inner_speech", "visualized")


def windows(X, sfreq, win_s=WIN_S, step_s=STEP_S):
    """(trials, ch, T) -> (trials, n_windows, ch, win) and the window start times (s)."""
    win, step = round(win_s * sfreq), round(step_s * sfreq)
    starts = np.arange(0, X.shape[-1] - win + 1, step)
    W = np.stack([X[..., s:s + win] for s in starts], axis=1)
    return W, starts / sfreq


def hf_logpower(W, sfreq, band=(30.0, 100.0)):
    """Log power in the muscle band, one value per electrode. W: (n, ch, t)."""
    hi = min(band[1], 0.45 * sfreq)
    sos = butter(4, [band[0], hi], btype="band", fs=sfreq, output="sos")
    return np.log(np.mean(sosfiltfilt(sos, W, axis=-1) ** 2, axis=-1) + 1e-20)


def triggers(p, thr, run=2):
    """Trigger onsets in one trial's window probabilities: `run` windows in a row at or above thr."""
    above = np.asarray(p) >= thr
    onsets, count = [], 0
    for i, a in enumerate(above):
        count = count + 1 if a else 0
        if count == run:
            onsets.append(i)
    return onsets


def score_day(p_speak, p_silent, starts, thr, run=2):
    """Detection rate, median latency (s after 0.5 s action onset) and false triggers."""
    hit, lat = 0, []
    for p in p_speak:
        on = triggers(p, thr, run)
        if on:
            hit += 1
            lat.append(starts[on[0]] + WIN_S)  # decision available at window end
    false = sum(len(triggers(p, thr, run)) for p in p_silent)
    return hit, lat, false


def _detector_probs(kind, Wtr, ytr, Wte, sfreq, seed):
    n_te = len(Wte)
    a, b = Wtr.reshape(-1, *Wtr.shape[2:]), Wte.reshape(-1, *Wte.shape[2:])
    yw = np.repeat(ytr, Wtr.shape[1])
    if kind == "minirocket":
        rf = RocketFeatures(sfreq, n_kernels=5_000, seed=seed).fit(a)
        clf = ridge_proba().fit(rf.transform(a), yw)
        p = clf.predict_proba(rf.transform(b))[:, list(clf.classes_).index(1)]
    else:
        clf = lda().fit(hf_logpower(a, sfreq), yw)
        p = clf.predict_proba(hf_logpower(b, sfreq))[:, list(clf.classes_).index(1)]
    return p.reshape(n_te, Wte.shape[1])


def analyse(data_dir, subject, seed=0):
    Xs, ys, ses_s, sfreq, _ = load_sensors(data_dir, subject, "pronounced", "mouth")
    silent = [load_sensors(data_dir, subject, c, "mouth") for c in SILENT]
    Xq = np.concatenate([s[0] for s in silent])
    ses_q = np.concatenate([s[2] for s in silent])
    Ws, starts = windows(Xs, sfreq)
    Wq, _ = windows(Xq, sfreq)
    rng = np.random.default_rng(seed)

    minutes_silent = len(Xq) * (Xq.shape[-1] / sfreq) / 60.0
    out = {"n_spoken": len(Xs), "n_silent": len(Xq),
           "silent_minutes": float(minutes_silent)}
    gate_right = {t: 0 for t in THRESHOLDS}
    for kind in ("minirocket", "band power", "minirocket, shuffled"):
        acc = {t: {"hit": 0, "lat": [], "false": 0} for t in THRESHOLDS}
        for today in np.unique(ses_s):
            tr_s, te_s = ses_s != today, ses_s == today
            tr_q, te_q = ses_q != today, ses_q == today
            Wtr = np.concatenate([Ws[tr_s], Wq[tr_q]])
            ytr = np.r_[np.ones(tr_s.sum(), int), np.zeros(tr_q.sum(), int)]
            if kind.endswith("shuffled"):
                days = np.r_[ses_s[tr_s], ses_q[tr_q]]
                for d in np.unique(days):
                    m = days == d
                    ytr[m] = rng.permutation(ytr[m])
            det = "band power" if kind == "band power" else "minirocket"
            P = _detector_probs(det, Wtr, ytr, np.concatenate([Ws[te_s], Wq[te_q]]), sfreq, seed)
            Ps, Pq = P[:te_s.sum()], P[te_s.sum():]
            if kind == "minirocket":
                # Gated 5-way decoding: word decoder on whole spoken trials.
                rf = RocketFeatures(sfreq, seed=seed).fit(Xs[tr_s])
                words = ridge_proba().fit(rf.transform(Xs[tr_s]), ys[tr_s]).predict(rf.transform(Xs[te_s]))
            for t in THRESHOLDS:
                h, lat, f = score_day(Ps, Pq, starts, t)
                acc[t]["hit"] += h
                acc[t]["lat"] += lat
                acc[t]["false"] += f
                if kind == "minirocket":
                    fired_s = np.array([bool(triggers(p, t)) for p in Ps])
                    fired_q = np.array([bool(triggers(p, t)) for p in Pq])
                    gate_right[t] += int((fired_s & (words == ys[te_s])).sum() + (~fired_q).sum())
        out[kind] = {
            str(t): {
                "detected": acc[t]["hit"] / len(Xs),
                "median_latency_s": float(np.median(acc[t]["lat"])) if acc[t]["lat"] else None,
                "false_triggers_per_min": acc[t]["false"] / minutes_silent,
            } for t in THRESHOLDS}
    n_all = len(Xs) + len(Xq)
    out["gated 5-way"] = {str(t): gate_right[t] / n_all for t in THRESHOLDS}
    out["gated 5-way chance"] = float(len(Xq) / n_all)  # always answering "no speech"
    return subject, out


def _job(args):
    return analyse(*args)


STILL_PER_DAY = (5, 10)


def _load_mouth(data_dir, subject):
    Xs, _, ses_s, sfreq, _ = load_sensors(data_dir, subject, "pronounced", "mouth")
    silent = [load_sensors(data_dir, subject, c, "mouth") for c in SILENT]
    return (Xs, ses_s, np.concatenate([q[0] for q in silent]),
            np.concatenate([q[2] for q in silent]), sfreq)


def _score(P_s, P_q, starts, minutes, n_speak, thr=0.8):
    h, lat, f = score_day(P_s, P_q, starts, thr)
    return h, f


def analyse_calibration(data, subject, seed=0, others_per_person=20):
    Xs, ses_s, Xq, ses_q, sfreq = data[subject]
    Ws, starts = windows(Xs, sfreq)
    Wq, _ = windows(Xq, sfreq)
    rng = np.random.default_rng(seed + subject)
    variants = [f"{n} still periods per day" for n in STILL_PER_DAY] + ["all silent trials", "other people only"]
    hit, false = dict.fromkeys(variants, 0), dict.fromkeys(variants, 0)
    # Detector from the other nine people, fitted once.
    oW, oy = [], []
    for s, (xs, _, xq, _, _) in data.items():
        if s == subject:
            continue
        i = rng.choice(len(xs), min(others_per_person, len(xs)), replace=False)
        j = rng.choice(len(xq), min(others_per_person, len(xq)), replace=False)
        oW += [windows(xs[i], sfreq)[0], windows(xq[j], sfreq)[0]]
        oy += [np.ones(len(i), int), np.zeros(len(j), int)]
    oW, oy = np.concatenate(oW), np.concatenate(oy)
    for today in np.unique(ses_s):
        te_s, te_q = ses_s == today, ses_q == today
        Wte = np.concatenate([Ws[te_s], Wq[te_q]])
        for v in variants:
            if v == "other people only":
                P = _detector_probs("minirocket", oW, oy, Wte, sfreq, seed)
            else:
                keep = []
                for d in np.unique(ses_q[~te_q]):
                    idx = np.flatnonzero(ses_q == d)
                    n = len(idx) if v == "all silent trials" else int(v.split()[0])
                    keep += list(rng.choice(idx, min(n, len(idx)), replace=False))
                keep = np.array(keep)
                Wtr = np.concatenate([Ws[~te_s], Wq[keep]])
                ytr = np.r_[np.ones((~te_s).sum(), int), np.zeros(len(keep), int)]
                P = _detector_probs("minirocket", Wtr, ytr, Wte, sfreq, seed)
            h, f = _score(P[:te_s.sum()], P[te_s.sum():], starts, None, None)
            hit[v] += h
            false[v] += f
    minutes = len(Xq) * (Xq.shape[-1] / sfreq) / 60.0
    return subject, {v: {"detected": hit[v] / len(Xs), "false_triggers_per_min": false[v] / minutes}
                     for v in variants}


def _cal_job(args):
    return analyse_calibration(*args)


def summarise_calibration(res):
    subs = sorted(res)
    out = {}
    for v in res[subs[0]]:
        d = np.array([res[s][v]["detected"] for s in subs])
        f = np.array([res[s][v]["false_triggers_per_min"] for s in subs])
        out[v] = {"detected_mean": float(d.mean()), "detected_min": float(d.min()),
                  "false_per_min_mean": float(f.mean()), "false_per_min_max": float(f.max())}
    return out


def summarise(results, thr="0.8"):
    subs = sorted(results)
    summ = {}
    for kind in ("minirocket", "band power", "minirocket, shuffled"):
        det = np.array([results[s][kind][thr]["detected"] for s in subs])
        fa = np.array([results[s][kind][thr]["false_triggers_per_min"] for s in subs])
        summ[kind] = {"detected_mean": float(det.mean()), "detected_min": float(det.min()),
                      "false_per_min_mean": float(fa.mean()), "false_per_min_max": float(fa.max())}
    g = np.array([results[s]["gated 5-way"][thr] for s in subs])
    c = np.array([results[s]["gated 5-way chance"] for s in subs])
    summ["gated 5-way"] = {"mean": float(g.mean()), "min": float(g.min()),
                           "chance_mean": float(c.mean()),
                           "wilcoxon_p": float(wilcoxon(g - c, alternative="greater").pvalue)}
    mr = np.array([results[s]["minirocket"][thr]["detected"] for s in subs])
    bp = np.array([results[s]["band power"][thr]["detected"] for s in subs])
    summ["threshold"] = float(thr)
    summ["minirocket_vs_band_power_detected_p"] = (
        float(wilcoxon(mr - bp).pvalue) if np.any(mr != bp) else 1.0)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results/speech_detect.json")
    ap.add_argument("--analysis", default="main", choices=["main", "calibration"])
    a = ap.parse_args(argv)
    if a.analysis == "calibration":
        data = {s: _load_mouth(a.data, s) for s in a.subjects}
        jobs = [(data, s) for s in a.subjects]
        res = {}
        with ProcessPoolExecutor(max(1, a.jobs)) as ex:
            for s, v in ex.map(_cal_job, jobs):
                res[s] = v
                print(s, json.dumps(v), flush=True)
        res = {f"sub-{s:02d}": v for s, v in res.items()}
        out = {"per_subject": res, "summary": summarise_calibration(res)}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(json.dumps(out["summary"], indent=2))
        return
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
