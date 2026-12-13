#!/usr/bin/env python3
"""
Benchmark of Reverse BCI decoders on clinical EEG (OpenNeuro ds003626).

Models: LDA and SVM on hand-made features, a Riemannian tangent-space
classifier, EEGNet and ShallowConvNet.

Evaluation:
* ``--cv kfold``   shuffled stratified k-fold (default)
* ``--cv session`` leave one recording session out: train on the other
  sessions, test on an unseen one, as a real user would
* ``--cv subject`` leave one subject out (with ``--pooled``)
* every model gets accuracy, balanced accuracy, Cohen's kappa and a
  binomial p-value on its pooled out-of-fold predictions
* ``--permutations N`` re-runs the whole cross-validation N times with
  shuffled labels for a permutation p-value that holds even when CV is
  biased below chance
* several subjects are evaluated one by one and summarised with a bootstrap
  95% CI and a Wilcoxon signed-rank test against chance

The test fold is never used for any training decision.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import binomtest
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from reverse_bci.evaluation import (
    chance_threshold,
    cross_val_predict,
    group_statistics,
    make_splits,
    permutation_test,
    score_predictions,
)
from reverse_bci.riemannian import TangentSpaceClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reverse_bci.benchmark")


# =====================================================================
# Feature extraction for classical baselines
# =====================================================================

def extract_bandpower_features(X: np.ndarray, sfreq: float = 256.0) -> np.ndarray:
    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    features = []
    for trial in X:
        freqs, psd = welch(trial, fs=sfreq, nperseg=min(256, trial.shape[-1]))
        feat = []
        for low, high in bands:
            band_mask = (freqs >= low) & (freqs < high)
            band_power = psd[:, band_mask].mean(axis=-1)
            feat.append(band_power)
        feat.append(psd.mean(axis=-1))  # Total power
        feat.append(psd.std(axis=-1))   # Power variability
        features.append(np.concatenate(feat))
    return np.array(features)


def extract_temporal_features(X: np.ndarray) -> np.ndarray:
    features = []
    for trial in X:
        feat = []
        feat.append(trial.mean(axis=-1))
        feat.append(trial.std(axis=-1))
        feat.append(np.percentile(trial, 75, axis=-1) - np.percentile(trial, 25, axis=-1))
        # Zero-crossing rate
        zcr = np.sum(np.diff(np.sign(trial), axis=-1) != 0, axis=-1) / trial.shape[-1]
        feat.append(zcr)
        # Hjorth parameters
        d1 = np.diff(trial, axis=-1)
        d2 = np.diff(d1, axis=-1)
        activity = trial.var(axis=-1)
        mobility = np.sqrt(d1.var(axis=-1) / (activity + 1e-10))
        complexity = np.sqrt(d2.var(axis=-1) / (d1.var(axis=-1) + 1e-10)) / (mobility + 1e-10)
        feat.extend([activity, mobility, complexity])
        features.append(np.concatenate(feat))
    return np.array(features)


# =====================================================================
# EEGNet (compact deep learning model)
# =====================================================================

class CompactEEGNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes, F1=16, D=2, F2=32, dropout=0.5):
        super().__init__()
        self.temporal_conv = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.spatial_conv = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 8))
        self.drop1 = nn.Dropout(dropout)
        self.sep_conv = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.pointwise = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            flat_dim = self._features(dummy).shape[1]
        self.classifier = nn.Linear(flat_dim, n_classes)

    def _features(self, x):
        x = self.bn1(self.temporal_conv(x))
        x = torch.nn.functional.elu(self.bn2(self.spatial_conv(x)))
        x = self.drop1(self.pool1(x))
        x = self.sep_conv(x)
        x = torch.nn.functional.elu(self.bn3(self.pointwise(x)))
        x = self.drop2(self.pool2(x))
        return x.flatten(1)

    def forward(self, x):
        return self.classifier(self._features(x.unsqueeze(1)))


class ShallowConvNet(nn.Module):
    """Shallow ConvNet from Schirrmeister et al. (2017). Better for frequency features."""
    def __init__(self, n_channels, n_samples, n_classes, n_filters=40):
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filters, (1, 25), bias=False)
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            x = self.temporal(dummy)
            x = self.spatial(x)
            x = self.bn(x)
            x = x.pow(2)
            x = self.pool(x)
            x = torch.log(torch.clamp(x, min=1e-7))
            flat_dim = x.flatten(1).shape[1]
        self.classifier = nn.Linear(flat_dim, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.spatial(self.temporal(x))
        x = self.bn(x)
        x = x.pow(2)
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-7))
        x = self.drop(x.flatten(1))
        return self.classifier(x)


# =====================================================================
# Training helpers
# =====================================================================

def train_neural_fold(model, X_train, y_train, X_test, device,
                      n_epochs=150, lr=1e-3, batch_size=16, weight_decay=0.01,
                      val_fraction=0.0, seed=0):
    """Train on one CV fold and return predictions for ``X_test``.

    The test fold is never looked at during training. By default the
    weights after the last epoch are used. With ``val_fraction > 0`` a
    stratified slice of the *training* fold is held out and the epoch with
    the best accuracy on that slice is kept instead.

    (An earlier version picked the epoch with the best accuracy on the test
    fold itself, which reports the maximum of many noisy test scores and
    overstates accuracy.)
    """
    model = model.to(device)

    X_val = y_val = None
    if val_fraction > 0:
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_fraction,
            stratify=y_train, random_state=seed,
        )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)

    best_acc = -1.0
    best_state = None

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # Augmentation: noise + time shift
            xb = xb + torch.randn_like(xb) * 0.05
            shift = torch.randint(-6, 7, (1,)).item()
            if shift != 0:
                xb = torch.roll(xb, shift, dims=-1)

            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # Checkpoint selection on the validation slice only (never the test fold)
        if X_val is not None and (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                xv = torch.tensor(X_val, dtype=torch.float32).to(device)
                acc = (model(xv).argmax(dim=-1).cpu().numpy() == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X_test, dtype=torch.float32).to(device)
        preds = model(xt).argmax(dim=-1).cpu().numpy()
    return preds


def binomial_pvalue(n_correct: int, n_total: int, n_classes: int) -> float:
    """One-sided binomial test of pooled CV predictions against chance."""
    return binomtest(int(n_correct), int(n_total), 1.0 / n_classes,
                     alternative="greater").pvalue


# =====================================================================
# Main benchmark
# =====================================================================

def build_models(n_channels, n_samples, n_classes, neural=True):
    """name -> (kind, feature set, factory). Factories return a fresh model."""
    models = {
        "LDA (bandpower)": ("classical", "bandpower",
            lambda: Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())])),
        "LDA (combined)": ("classical", "combined",
            lambda: Pipeline([("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())])),
        "SVM-RBF (combined)": ("classical", "combined",
            lambda: Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=1.0))])),
        "Riemannian TS+LR": ("classical", "raw", lambda: TangentSpaceClassifier()),
    }
    if neural:
        models["EEGNet"] = ("neural", "raw",
                            lambda: CompactEEGNet(n_channels, n_samples, n_classes))
        models["ShallowConvNet"] = ("neural", "raw",
                                    lambda: ShallowConvNet(n_channels, n_samples, n_classes))
    return models


def make_fit_predict(kind, factory, device, n_epochs, val_fraction, seed):
    """Wrap a model factory as fit_predict(X_train, y_train, X_test) -> preds."""
    if kind == "classical":
        def fit_predict(X_tr, y_tr, X_te):
            return factory().fit(X_tr, y_tr).predict(X_te)
    else:
        counter = {"fold": 0}

        def fit_predict(X_tr, y_tr, X_te):
            torch.manual_seed(seed + counter["fold"])
            counter["fold"] += 1
            return train_neural_fold(factory(), X_tr, y_tr, X_te, device,
                                     n_epochs=n_epochs, batch_size=16,
                                     val_fraction=val_fraction, seed=seed)
    return fit_predict


def evaluate_dataset(X, y, groups, sfreq, args, device, label=""):
    """Run every model on one dataset and return per-model results."""
    n_channels, n_samples = X.shape[1], X.shape[2]
    n_classes = len(np.unique(y))
    feature_sets = {"raw": X}
    feature_sets["bandpower"] = extract_bandpower_features(X, sfreq=sfreq)
    feature_sets["combined"] = np.hstack([feature_sets["bandpower"], extract_temporal_features(X)])

    splits = make_splits(y, scheme=args.cv, groups=groups,
                         n_folds=args.n_folds, seed=args.seed)
    smallest_test = min(len(te) for _, te in splits)
    out = {}
    models = build_models(n_channels, n_samples, n_classes, neural=not args.no_neural)
    for name, (kind, feat_key, factory) in models.items():
        t0 = time.time()
        Xf = feature_sets[feat_key]
        fit_predict = make_fit_predict(kind, factory, device, args.epochs,
                                       args.val_fraction, args.seed)
        preds = cross_val_predict(fit_predict, Xf, y, splits)
        res = score_predictions(y, preds)
        res["fold_accuracy"] = [float((preds[te] == y[te]).mean()) for _, te in splits]
        res["binomial_p"] = float(binomial_pvalue(res["n_correct"], len(y), n_classes))
        if args.permutations > 0 and (kind == "classical" or args.permute_neural):
            perm = permutation_test(fit_predict, Xf, y, splits,
                                    n_permutations=args.permutations,
                                    groups=groups if args.cv != "kfold" else None,
                                    seed=args.seed, observed_preds=preds)
            res["permutation_p"] = perm.p_value
            res["permutation_p_below"] = perm.p_below
            res["null_mean"] = perm.null_mean
            res["null_95th"] = perm.null_95th
        if res.get("permutation_p_below", 1.0) < 0.05:
            logger.warning("  %s%s is below its shuffled-label null (p = %.3f): check for "
                           "drift or ordering effects that the splits break.",
                           label, name, res["permutation_p_below"])
        res["seconds"] = round(time.time() - t0, 1)
        out[name] = res
        logger.info("  %s%-22s acc %5.1f%%  bal %5.1f%%  kappa %+.3f  binom p %.3f%s",
                    label, name, 100 * res["accuracy"], 100 * res["balanced_accuracy"],
                    res["kappa"], res["binomial_p"],
                    f"  perm p {res['permutation_p']:.3f} (null mean {100 * res['null_mean']:.1f}%)"
                    if "permutation_p" in res else "")
    return out, {"n_trials": int(len(y)), "n_folds": len(splits),
                 "smallest_test_fold": int(smallest_test),
                 "fold_chance_threshold": chance_threshold(smallest_test, n_classes)}


def main():
    parser = argparse.ArgumentParser(description="Benchmark BCI on clinical EEG")
    parser.add_argument("--data", required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--condition", default="inner_speech",
                        choices=["inner_speech", "pronounced", "visualized", "all"])
    parser.add_argument("--cv", default="kfold", choices=["kfold", "session", "subject"],
                        help="kfold: shuffled stratified k-fold. session: leave one "
                             "recording session out (train on the others). subject: "
                             "leave one subject out (needs --pooled and 2+ subjects).")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--per-subject", action="store_true",
                        help="Evaluate each subject separately and report group "
                             "statistics across subjects (default when several "
                             "subjects are given without --pooled).")
    parser.add_argument("--pooled", action="store_true",
                        help="Pool all subjects' trials into one dataset (the "
                             "earlier behaviour).")
    parser.add_argument("--permutations", type=int, default=0,
                        help="Label-shuffled reruns of the whole CV per model, for "
                             "a permutation p-value. Classical models only unless "
                             "--permute-neural is set.")
    parser.add_argument("--permute-neural", action="store_true")
    parser.add_argument("--no-neural", action="store_true",
                        help="Skip EEGNet and ShallowConvNet (fast run).")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.0,
                        help="Hold out this share of each training fold to pick the "
                             "best epoch (0 = use the final epoch). The test fold is "
                             "never used for selection.")
    parser.add_argument("--out", default="checkpoints/benchmark/results.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")

    from reverse_bci.training.inner_speech_dataset import InnerSpeechDataset

    def load(subjects):
        ds = InnerSpeechDataset(data_dir=args.data, subjects=subjects,
                                condition=args.condition, t_start=0.5, t_end=3.5,
                                normalize=True)
        return ds.eeg_data, ds.labels, ds.subject_ids, ds.session_ids, ds.sfreq

    per_subject = not args.pooled and (args.per_subject or len(args.subjects) > 1)
    if args.cv == "subject" and per_subject:
        parser.error("--cv subject needs --pooled")

    logger.info("=" * 70)
    logger.info("CLINICAL EEG BENCHMARK | condition=%s | cv=%s | subjects=%s | %s",
                args.condition, args.cv, args.subjects,
                "per-subject" if per_subject else "pooled")
    logger.info("=" * 70)

    report = {"condition": args.condition, "cv": args.cv, "subjects": args.subjects,
              "mode": "per-subject" if per_subject else "pooled",
              "permutations": args.permutations, "seed": args.seed, "results": {}}
    n_classes = 4
    if per_subject:
        for sub in args.subjects:
            X, y, _, ses, sfreq = load([sub])
            n_classes = len(np.unique(y))
            logger.info("Subject %d: %d trials", sub, len(y))
            res, info = evaluate_dataset(X, y, ses, sfreq, args, device, label=f"sub-{sub:02d} ")
            report["results"][f"sub-{sub:02d}"] = {"info": info, "models": res}
        chance = 1.0 / n_classes
        report["group"] = {}
        logger.info("")
        logger.info("GROUP RESULTS across %d subjects (chance %.1f%%)", len(args.subjects), 100 * chance)
        logger.info("%-22s %7s  %-15s %6s  %10s", "Model", "Mean", "95% CI", "> chance", "Wilcoxon p")
        model_names = next(iter(report["results"].values()))["models"].keys()
        for name in model_names:
            accs = [r["models"][name]["accuracy"] for r in report["results"].values()]
            g = group_statistics(accs, chance)
            report["group"][name] = g
            logger.info("%-22s %6.1f%%  [%4.1f, %4.1f]%%  %3d/%-3d  %10.4f", name, 100 * g["mean"],
                        100 * g["ci95"][0], 100 * g["ci95"][1], g["n_above_chance"],
                        g["n_subjects"], g["wilcoxon_p"])
    else:
        X, y, subs, ses, sfreq = load(args.subjects)
        groups = subs if args.cv == "subject" else subs * 100 + ses
        res, info = evaluate_dataset(X, y, groups, sfreq, args, device)
        report["results"]["pooled"] = {"info": info, "models": res}
        logger.info("A single test fold of %d trials needs %.1f%% to beat chance (p<0.05).",
                    info["smallest_test_fold"], 100 * info["fold_chance_threshold"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved %s", out)


if __name__ == "__main__":
    main()
