# Earlier results, kept for the record

These results were produced before the evaluation fixes of December 2026.
They used test-fold epoch selection and shuffled 5-fold splits, which
overstate accuracy, so none of them should be cited as current. The current
protocol and results are in the [README](../README.md#benchmark) and
[INNOVATION.md](INNOVATION.md).

### Experiment 1: Pronounced Speech (N=100 trials)

> Sanity check: spoken words produce motor artifacts that make decoding easier. All models should succeed here.

| Model | Accuracy | Std | p-value | |
|:------|:---------|:----|:--------|:--|
| **ShallowConvNet** | **53.0%** | 7.5% | **< 0.001** | `███████████████████████████░░░░░░░░░░░░░░` |
| **EEGNet** | **49.0%** | 5.8% | **< 0.001** | `█████████████████████████░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 48.0% | 8.1% | < 0.001 | `████████████████████████░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 43.0% | 15.7% | < 0.001 | `██████████████████████░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 40.0% | 7.1% | < 0.001 | `████████████████████░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | - | - | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

With recording sessions held out, pronounced speech reaches 35to39% with the classical models, and most of that signal is in the 30to100 Hz band where muscle activity dominates (see [INNOVATION.md](INNOVATION.md)).


### Experiment 2: Inner Speech, Single Subject (N=200 trials)

> The real test: purely imagined speech with zero muscle activity. This is the hardest problem in BCI.

| Model | Accuracy | Std | p-value | Significant? | |
|:------|:---------|:----|:--------|:-------------|:--|
| **EEGNet** | **35.5%** | 8.0% | **0.0006** | **Yes** | `██████████████████░░░░░░░░░░░░░░░░░░░░░░░` |
| **ShallowConvNet** | **29.5%** | 3.7% | **0.084** | Marginal | `███████████████░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 26.5% | 5.6% | 0.337 | No | `█████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 24.0% | 5.6% | 0.654 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 24.0% | 3.4% | 0.654 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | - | - | - | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

With the fixed protocol, EEGNet averages 25.8% across all 10 subjects. It does not beat the classical models.


### Experiment 3: Inner Speech, Cross-Subject (N=440 trials, 2 subjects)

> The generalization test: does the neural signal survive across different human brains?

| Model | Accuracy | Std | p-value | Significant? | |
|:------|:---------|:----|:--------|:-------------|:--|
| **ShallowConvNet** | **30.9%** | 2.3% | **0.003** | **Yes** | `████████████████░░░░░░░░░░░░░░░░░░░░░░░░░` |
| **EEGNet** | **28.9%** | 4.5% | **0.036** | **Yes** | `██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 25.0% | 3.2% | 0.562 | No | `█████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 23.0% | 6.6% | 0.852 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 21.4% | 3.9% | 0.967 | No | `███████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | - | - | - | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

These two-subject numbers came from the earlier protocol. Training on other people does not transfer to a new person under the current checks (see [INNOVATION.md](INNOVATION.md)).


### The Accuracy Hierarchy

```
Pronounced Speech     ████████████████████████████  53.0%   (motor + speech signal)
Inner Speech (1 subj) ██████████████████            35.5%   (speech signal only)
Inner Speech (cross)  ████████████████              30.9%   (generalizable signal)
Chance Level          █████████████                 25.0%
```

Each step removes an "easy" signal source: first motor artifacts, then subject-specific patterns, and the accuracy drops accordingly. This was once read as evidence of a genuine neural speech signal; with recording sessions held out, inner speech is at chance, so it does not show that.


### Repetition Voting

Raw neural decoder output is noisy. If the user thinks the same word several times, the predictions for those attempts can be combined:

| Method | Accuracy | Decisions | Improvement |
|:-------|:---------|:----------|:------------|
| Raw single trial | 26.0% | 200 | - |
| Majority vote over 3 attempts | 28.1% | 64 | +2.1 pp |
| Probability averaging over 5 attempts | 30.0% | 40 | +4.0 pp |
| Majority vote over 7 attempts | 35.7% | 28 | +9.7 pp |
| Probability averaging over 7 attempts | 35.7% | 28 | +9.7 pp |

How this was measured (`experiment_lm_correction` in `reverse_bci/experiments/run_all.py`): out-of-fold predictions are grouped by their **true** word and voted in blocks of N. That models a user who repeats one intended word N times and a system that knows those N attempts belong together. No language model is involved in these numbers. With 28 decisions, 35.7% (10 correct) is not significantly above chance (one-sided binomial p = 0.14).


### Channel Downsample: The $800 vs $50,000 Question

We simulate consumer hardware by dropping channels from the 128-channel clinical data. Only speech-targeted electrode placements are tested.

| Configuration | Channels | Cost | Accuracy | p-value | Significant? |
|:-------------|:---------|:-----|:---------|:--------|:-------------|
| **8ch (Speech-Targeted)** | **8** | **$800** | **30.5%** | **0.045** | **Yes** |
| 4ch (Muse-class) | 4 | $250 | 28.0% | 0.18 | No |
| 16ch (OpenBCI Daisy) | 16 | $1,600 | 25.5% | 0.46 | No |
| 64ch (Research) | 64 | $25,000 | 28.0% | 0.18 | No |
| 128ch (Full Clinical) | 128 | $50,000 | 28.0% | 0.18 | No |

> **Measured with the earlier protocol.** Five configurations were compared, so 30.5% (p = 0.045) is not significant once that is taken into account (Bonferroni p = 0.23). These numbers do not show that fewer electrodes beat more.


### Few-Shot Calibration

New users need minimal calibration. Transfer learning with frozen convolutional layers:

| Calibration Trials | Time | Accuracy |
|:-------------------|:-----|:---------|
| 0 (zero-shot) | 0s | 24.2% |
| 5 trials | ~10s | 26.7% |
| **10 trials** | **~20s** | **28.2%** |
| 20 trials | ~40s | 27.7% |
| 40 trials | ~80s | 28.4% |

> **Measured with the earlier protocol.** With recording sessions held out, inner speech stays at chance even with a full calibration session, and other people's data does not replace calibration. See [INNOVATION.md](INNOVATION.md).
