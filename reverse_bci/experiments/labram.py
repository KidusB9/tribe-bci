"""Does a pretrained EEG foundation model decode imagined words?

LaBraM (Jiang, Zhao and Lu, ICLR 2024) is a transformer pretrained on about
2,500 hours of EEG from many studies. Its released base weights are MIT
licensed and are not included here: download ``labram-base.pth`` from the
``checkpoints`` folder of https://github.com/935963004/LaBraM and pass it with
``--weights``. The model code is braindecode's ``Labram``.

The 128 BioSemi electrodes of ds003626 are matched to the nearest of LaBraM's
named positions (72 within 8 degrees), filtered at 0.1 to 75 Hz with a 50 Hz
notch, resampled to 200 Hz and scaled to units of 100 microvolts, as LaBraM
expects. Each 3-second attempt becomes 3 one-second patches per electrode.

Two ways to use it, each recording day decoded by a model that never saw it:

- ``probe``: the frozen model's output tokens, averaged per electrode, read by
  a regularised logistic regression; also with the words shuffled within each
  day, which must give chance.
- ``finetune``: the last two transformer blocks and a new output layer trained
  on the person's other days for 25 epochs.

Run::

    python -m reverse_bci.experiments.labram --data /path/to/ds003626 \\
        --weights labram-base.pth --out results/labram.json
"""
from __future__ import annotations

import argparse
import copy
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
from scipy.stats import wilcoxon

SFREQ_IN, N_TIMES = 256, 600
CONDITIONS = ("pronounced", "inner_speech")


def _unit_sphere(P):
    A = np.c_[2 * P, np.ones(len(P))]
    centre = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
    Q = P - centre
    return Q / np.linalg.norm(Q, axis=1, keepdims=True)


def match_electrodes(ch_names, max_degrees=8.0):
    """Pairs (LaBraM name, BioSemi name), each electrode used at most once."""
    import mne
    from braindecode.models.labram import _LABRAM_TARGET_CHS_TUPLES
    names = [n for n, _ in _LABRAM_TARGET_CHS_TUPLES]
    C = _unit_sphere(np.array([p for _, p in _LABRAM_TARGET_CHS_TUPLES]))
    pos = mne.channels.make_standard_montage("biosemi128").get_positions()["ch_pos"]
    B = _unit_sphere(np.array([pos[c] for c in ch_names]))
    best = []
    for i, n in enumerate(names):
        j = int(np.argmax(B @ C[i]))
        best.append((float(np.degrees(np.arccos(np.clip(C[i] @ B[j], -1, 1)))), n, j))
    used, pairs = set(), []
    for d, n, j in sorted(best):
        if d <= max_degrees and j not in used:
            used.add(j)
            pairs.append((n, ch_names[j]))
    return pairs


def load_weights(path):
    """Load the released checkpoint without running code from it.

    ``weights_only`` loading is kept; only numpy scalars and the saved
    command-line arguments are allowed besides tensors.
    """
    import argparse as _argparse

    import torch
    allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
               np._core.multiarray.scalar, np.dtype,
               _argparse.Namespace, np.dtypes.Float64DType, np.dtypes.Float32DType,
               np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for k, v in ck.get("model", ck).items():
        if not k.startswith("student.") or not hasattr(v, "shape"):
            continue
        k = (k[len("student."):].replace("pos_embed", "position_embedding")
             .replace("time_embed", "temporal_embedding")
             .replace("patch_embed.", "patch_embed.temporal_conv.")
             .replace("mlp.fc1", "mlp.0").replace("mlp.fc2", "mlp.2"))
        out[k] = v
    return out


def build(weights, n_chans):
    from braindecode.models import Labram
    m = Labram(n_chans=n_chans, n_outputs=4, n_times=N_TIMES, sfreq=200)
    missing, _ = m.load_state_dict(weights, strict=False)
    if [k for k in missing if not k.startswith("final_layer")]:
        raise RuntimeError(f"weights do not fit the model: missing {missing}")
    return m.eval()


def prepare(X, sfreq=SFREQ_IN):
    sos = butter(4, [0.1, 75], btype="band", fs=sfreq, output="sos")
    X = sosfiltfilt(sos, X, axis=-1)
    b, a = iirnotch(50, 30, fs=sfreq)
    X = filtfilt(b, a, X, axis=-1)
    X = resample_poly(X, 25, 32, axis=-1)[..., :N_TIMES]
    return (X * 1e6 / 100).astype(np.float32)


def _std_days(F, ses):
    Z = np.empty_like(F)
    for d in np.unique(ses):
        m = ses == d
        Z[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-8)
    return Z


def _shuffled(y, ses, rng):
    out = y.copy()
    for d in np.unique(ses):
        out[ses == d] = rng.permutation(y[ses == d])
    return out


def probe(tokens, y, ses, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = _std_days(tokens, ses)
    ys = _shuffled(y, ses, np.random.default_rng(seed))
    right = right_sh = 0
    for t in np.unique(ses):
        tr, te = ses != t, ses == t
        for labels, counter in ((y, "r"), (ys, "s")):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
            hit = int((clf.fit(F[tr], labels[tr]).predict(F[te]) == labels[te]).sum())
            if counter == "r":
                right += hit
            else:
                right_sh += hit
    return right / len(y), right_sh / len(y)


def finetune(model, cached, y, ses, k=10, epochs=25, seed=0):
    import torch
    torch.manual_seed(seed)
    Y = torch.as_tensor(y, dtype=torch.long)
    right = 0
    for t in np.unique(ses):
        tr = torch.as_tensor(ses != t)
        blocks, norm = copy.deepcopy(model.blocks[k:]), copy.deepcopy(model.norm)
        fc = copy.deepcopy(model.fc_norm)
        head = torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(model.embed_dim, 4))
        body = list(blocks.parameters()) + list(norm.parameters()) + (list(fc.parameters()) if fc else [])
        opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-3}],
                                weight_decay=0.05)

        def forward(x, train):
            for b in blocks:
                b.train(train)
            head.train(train)
            for b in blocks:
                x = b(x)
            x = norm(x)[:, 1:].mean(1)
            return head(fc(x) if fc is not None else x)
        idx = torch.nonzero(tr).flatten()
        for _ in range(epochs):
            perm = idx[torch.randperm(len(idx))]
            for i in range(0, len(perm), 16):
                b = perm[i:i + 16]
                loss = torch.nn.functional.cross_entropy(forward(cached[b], True), Y[b], label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            right += int((forward(cached[~tr], False).argmax(1) == Y[~tr]).sum())
    return right / len(y)


def run_person(data, subject, condition, weights, k=10, do_finetune=True):
    import torch
    from reverse_bci.experiments.usefulness import _load
    X, y, ses, _, ch = _load(data, subject, condition)
    pairs = match_electrodes(ch)
    names, bios = [p[0] for p in pairs], [p[1] for p in pairs]
    X = prepare(X[:, [ch.index(b) for b in bios]])
    model = build(weights, len(names))
    cache = {}
    model.blocks[k].register_forward_pre_hook(lambda mod, args: cache.__setitem__("x", args[0].detach()))
    tokens, cached = [], []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            r = model(torch.from_numpy(X[i:i + 32]), ch_names=names, return_features=True)
            tokens.append(r["tokens"].mean(2).flatten(1).numpy())
            cached.append(cache["x"])
    acc, acc_sh = probe(np.concatenate(tokens).astype(float), y, ses, seed=subject)
    out = {"probe": acc, "probe, shuffled labels": acc_sh, "electrodes": len(names)}
    if do_finetune:
        out["fine-tuned last blocks"] = finetune(model, torch.cat(cached), y, ses, k=k, seed=subject)
    return out


def summarise(results, condition):
    subs = sorted(results, key=int)
    lines = [f"LaBraM, {condition}, each day decoded by a model that never saw it (chance 25%)"]
    for key in [k for k in results[subs[0]] if k != "electrodes"]:
        a = np.array([results[s][key] for s in subs])
        p = float(wilcoxon(a - 0.25, alternative="greater").pvalue) if np.any(a != 0.25) else 1.0
        lines.append(f"  {key:24s} {a.mean():6.1%}  lowest {a.min():6.1%}  above chance "
                     f"{int((a > 0.25).sum())}/{len(a)}  p={p:.3f}")
    return "\n".join(lines)


def main(argv=None):
    import torch
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help="labram-base.pth from the LaBraM repository")
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--no-finetune", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    weights = load_weights(a.weights)
    out = {}
    for c in a.conditions:
        res = {}
        for s in a.subjects:
            res[str(s)] = run_person(a.data, s, c, weights, do_finetune=not a.no_finetune)
            print(c, s, {k: round(v, 3) for k, v in res[str(s)].items()}, flush=True)
        out[c] = {"people": res, "summary": summarise(res, c)}
        print(out[c]["summary"], flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
