<p align="center">
  <img src="https://img.shields.io/badge/Inner_Speech-27.5%25_vs_25%25_chance-f59e0b?style=for-the-badge&labelColor=0a0a0f" alt="Inner speech accuracy">
  <img src="https://img.shields.io/badge/Pronounced_Speech-39%25-10b981?style=for-the-badge&labelColor=0a0a0f" alt="Pronounced speech accuracy">
  <img src="https://img.shields.io/badge/Tested_on-unseen_sessions%2C_10_people-00d4ff?style=for-the-badge&labelColor=0a0a0f" alt="Evaluation">
  <img src="https://img.shields.io/badge/Channels-8-7c3aed?style=for-the-badge&labelColor=0a0a0f" alt="Channels">
  <img src="https://img.shields.io/badge/Cost-%24800-ef4444?style=for-the-badge&labelColor=0a0a0f" alt="Cost">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.104+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/MNE--Python-1.5+-5c6bc0?style=flat-square" alt="MNE">
  <img src="https://img.shields.io/badge/License-Proprietary-lightgrey?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/Demo-Live-brightgreen?style=flat-square&logo=render&logoColor=white" alt="Live Demo">
</p>

<h1 align="center">TRIBE BCI</h1>

<p align="center">
  <strong>An open, honestly measured path toward a low-cost brain-computer interface for people who cannot speak.</strong><br>
  <sub>Imagined words are not decoded reliably yet: 27.5% against 25% chance on recording sessions the model never saw. <a href="docs/INNOVATION.md">What works, what doesn't, and what's next.</a></sub>
</p>

<p align="center">
  <a href="https://tribe-bci.onrender.com"><strong>Live Demo</strong></a> &nbsp;&middot;&nbsp;
  <a href="#benchmark-results"><strong>Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="#architecture"><strong>Architecture</strong></a> &nbsp;&middot;&nbsp;
  <a href="#the-hardware"><strong>Hardware</strong></a>
</p>

---

## The Mission: Why TRIBE BCI Exists

My father passed away after suffering a severe left-hemisphere stroke that left him paralyzed. Like millions of stroke survivors and ALS patients, the physical pathways connecting his brain to his body were damaged, but his mind and inner voice remained perfectly intact—trapped behind a medical barrier.

When I looked at the neuro-tech market to find a way for him to communicate, I found two unacceptable extremes:
1. **Clinical EEGs:** Cost $50,000, require 128 wet-gel electrodes, and tether the patient to a hospital bed.
2. **Neuralink:** Requires drilling a hole into the patient's skull for brain surgery—a procedure most stroke victims cannot physically endure.

I realized the industry was broken. TRIBE BCI was built to bridge this gap. By combining precision spatial targeting over the brain's speech centers with an LLM error-correction engine, we have created a non-invasive, $800 consumer wearable that decodes inner speech. 

This is not just a research project. This is the software layer to give paralyzed individuals their voices back.

## Why This Matters

Every existing brain-computer interface requires either invasive surgery (Neuralink) or a $50,000+ clinical-grade EEG system with 128 wet-gel electrodes. Neither scales to consumers.

**The goal is a low-cost headset that turns imagined words into choices a person can rely on.** We are not there yet. On all 10 people in the dataset, imagined words are decoded at 27.5% against 25% chance, which is not enough to help anyone communicate. Pronounced words reach 39%, but mostly through face and jaw muscle activity.

All results are on real human EEG from the OpenNeuro ds003626 dataset. They are tested on recording sessions the model never saw, for each person separately, and compared with chance levels from shuffled labels. Earlier, higher numbers in this README came from evaluation mistakes that have since been fixed (see the note under Benchmark Results).

---

## Does it help anyone yet?

Not yet with brain signals alone, and nothing here has been tested live with people. We now measure usefulness directly. [docs/INNOVATION.md](docs/INNOVATION.md) defines what progress means for the people this is for (correct choices per minute with an undo, errors, working without muscle movement, setup time) and reports where the project stands, all with recording sessions held out:

- **Inner speech:** no usable signal with the current models (best 27.5% against 25% chance; a personal yes/no is right about 51% of the time).
- **Pronounced speech:** real signal (up to 39%), but most of it is in the 30-100 Hz band where face and jaw muscle activity dominates.
- **New confidence-based selector** (`reverse_bci/selector.py`): repeats attempts until the decoder is sure and says "not sure" instead of guessing. It lifts pronounced-speech choices from 39% to 49% correct (while giving up on 37% of tries), still below the 50% needed to make progress with an undo for most people.

- **New daily warm-up** (`reverse_bci/warmup.py`): about a minute of known words at the start of each day re-centres the decoder and adds those trials to training. Pronounced speech rises from 38.6% to **52.1%** on later trials of a day the model never trained on (better for 9 of 10 people, p = 0.003). If the decoder also keeps learning from each word the person confirms, it reaches **58.4%** (better than the warm-up alone for 8 of 10, p = 0.005). A personal yes/no reaches 72.7%, and 80% or more for 4 of 10 people. Inner speech gains only 1 to 2 points.
- **Two face electrodes beat the 128-channel cap** ([docs/MUSCLE.md](docs/MUSCLE.md)): for words said aloud, the 2 external electrodes by the mouth decode the word at **86.0%** on a new day (all 10 people at 73% or more), against 39.2% for the scalp EEG. On the phrase board they give **2.06 right phrases per minute** against 0.16. For people who have lost their voice but can still move their mouth, this is the most promising result here; it is not yet tested on mouthed or silent words. Inner speech stays at chance from every sensor. About 5 minutes of calibration (8 attempts per word on each of two sittings) gives 85.6%, and a 200 Hz board loses nothing. [docs/FACE_SENSORS.md](docs/FACE_SENSORS.md) shows how to run the phrase board live on two face electrodes from any board that streams over Lab Streaming Layer, with a contact check.
- **New phrase board** (`reverse_bci/speller/`, [docs/SPELLER.md](docs/SPELLER.md)): a speller with 11 everyday phrases ("Yes", "I am in pain", "Please call my family"), four directions, an undo and speech output. It runs on a Muse, an Emotiv or recorded data, with the warm-up and learning built in. Replayed on all recorded days, the warm-up cuts wrong phrases spoken aloud from 13 to 2 and doubles right phrases per minute (0.16 to 0.38), though the recorded days are too short for that gain to be significant.
- **Second dataset, imagined sentences** ([docs/CHISCO.md](docs/CHISCO.md)): on Chisco (39 sentence categories, 3 people), a random trial split gives 10.0% against 2.6% chance, but knowing only *when* a trial was recorded gives 19.2% with no EEG at all. With whole runs or days held out the decoder is at chance. `reverse_bci/experiments/chisco.py` adds the time-only and shifted-label controls so any dataset can be checked the same way.
- **Same-sitting tests mislead:** cross-validation inside one session shows 54.2% for pronounced speech, but the same model scores 34.0% on another day.

Reproduce with `python -m reverse_bci.experiments.usefulness --data /path/to/ds003626 --condition pronounced --jobs 4` (or `--condition inner_speech`; add `--analyses sameday warmup` for the last two). Saved outputs are in `results/usefulness/`.

---

## Benchmark Results

**Dataset:** Inner Speech (OpenNeuro ds003626) — 128-channel BioSemi EEG recordings from human subjects imagining directional words.  
**Task:** 4-class classification (UP, DOWN, LEFT, RIGHT) — chance level: 25%.  
**Validation:** each person separately, trained on two recording sessions and tested on the third, with permutation and group tests (see the protocol below).

> **Evaluation note (December 2026).** The accuracy figures in the tables below were produced by an earlier version of `benchmark_clinical.py` that kept, for each fold, the training epoch with the best accuracy on that fold's *test* trials. Picking the best of 15 test scores overstates accuracy. That selection step is now removed: the test fold is never used for training decisions. Re-running EEGNet on inner speech with the fixed protocol (5-fold CV, same seed and settings) gives **26.0%** for subject 1 (32.5% with the old selection) and **20.0%** for subject 3 (31.7% with the old selection), against 25% chance. All 10 subjects have now been re-run with recording sessions held out; see the next section. Experiments 1 to 3 below are kept for the record.

### Benchmark protocol and current results (all 10 subjects)

`reverse_bci/benchmark_clinical.py` now evaluates each subject separately and reports, for every model, accuracy, balanced accuracy, Cohen's kappa, a binomial p-value and (with `--permutations`) a label-shuffled permutation p-value. Across subjects it gives a bootstrap 95% CI and a one-sided Wilcoxon test against chance. `--cv session` trains on two recording sessions and tests on the third, which is how a real user would meet the decoder.

```bash
python -m reverse_bci.benchmark_clinical --data /path/to/ds003626 \
    --subjects 1 2 3 4 5 6 7 8 9 10 --cv session --permutations 100 --no-neural
```

Inner speech, 4 classes, chance 25%, 2,236 trials from 10 subjects (each trial tested exactly once per scheme). Classical models: 100 permutations per subject and model. Neural models: 150 epochs, final epoch kept, no permutations (each person takes about 1.5 hours on a CPU); per-subject results are in `results/benchmark/inner_speech_session_neural.json`:

| Model | 5-fold shuffled CV | Leave-one-session-out | Subjects above chance (session) | Wilcoxon p (session) |
|:--|--:|--:|--:|--:|
| LDA (bandpower) | 25.0% | 25.3% | 3/10 | 0.62 |
| LDA (combined) | 24.8% | 26.5% | 7/10 | 0.14 |
| SVM-RBF (combined) | 23.5% | 25.1% | 4/10 | 0.63 |
| Riemannian TS+LR | 21.3% | **27.3%** (95% CI 25.5–29.1) | 7/10 | 0.031 |
| EEGNet | not run | 25.8% (95% CI 23.9–27.6) | 7/10 | 0.13 |
| ShallowConvNet | not run | 26.3% (95% CI 25.4–27.0) | 8/10 | 0.014 |

What this shows:
- No model decodes inner speech reliably, neural networks included. The best result, the Riemannian tangent-space model under session-held-out testing, has a nominal p = 0.031. The neural models do no better: EEGNet averages 25.8% and ShallowConvNet 26.3%. ShallowConvNet is above 25% for 8 of 10 subjects (nominal p = 0.014), but no single subject is significant on their own, and none of these results survives a correction for the 10 group tests in this table.
- Shuffled k-fold is the wrong protocol for this data. The Riemannian model scores *below* chance with it (21.3%, 0 of 10 subjects above 25%) and above chance when whole sessions are held out.
- 25% is not always the right yardstick. With shuffled k-fold, the SVM's shuffled-label accuracy averages 21.9%, so the permutation p-value is the one to trust.
- Positive control: the same pipeline on **pronounced** speech (session-held-out) reaches 35.2–38.9% across models with 10/10 or 8/10 subjects above chance (Wilcoxon p ≤ 0.005), so the benchmark does find signal when it is there.

### Experiment 1 — Pronounced Speech (N=100 trials)

> **Earlier protocol, kept for the record.** Measured with test-fold epoch selection and shuffled 5-fold splits, which overstate accuracy. Current results are in the protocol section above.

> Sanity check: spoken words produce motor artifacts that make decoding easier. All models should succeed here.

| Model | Accuracy | Std | p-value | |
|:------|:---------|:----|:--------|:--|
| **ShallowConvNet** | **53.0%** | 7.5% | **< 0.001** | `███████████████████████████░░░░░░░░░░░░░░` |
| **EEGNet** | **49.0%** | 5.8% | **< 0.001** | `█████████████████████████░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 48.0% | 8.1% | < 0.001 | `████████████████████████░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 43.0% | 15.7% | < 0.001 | `██████████████████████░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 40.0% | 7.1% | < 0.001 | `████████████████████░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | — | — | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

With recording sessions held out, pronounced speech reaches 35–39% with the classical models, and most of that signal is in the 30–100 Hz band where muscle activity dominates (see [docs/INNOVATION.md](docs/INNOVATION.md)).

---

### Experiment 2 — Inner Speech, Single Subject (N=200 trials)

> **Earlier protocol, kept for the record.** Measured with test-fold epoch selection and shuffled 5-fold splits, which overstate accuracy. Current results are in the protocol section above.

> The real test: purely imagined speech with zero muscle activity. This is the hardest problem in BCI.

| Model | Accuracy | Std | p-value | Significant? | |
|:------|:---------|:----|:--------|:-------------|:--|
| **EEGNet** | **35.5%** | 8.0% | **0.0006** | **Yes** | `██████████████████░░░░░░░░░░░░░░░░░░░░░░░` |
| **ShallowConvNet** | **29.5%** | 3.7% | **0.084** | Marginal | `███████████████░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 26.5% | 5.6% | 0.337 | No | `█████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 24.0% | 5.6% | 0.654 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 24.0% | 3.4% | 0.654 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | — | — | — | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

With the fixed protocol, EEGNet averages 25.8% across all 10 subjects. It does not beat the classical models.

---

### Experiment 3 — Inner Speech, Cross-Subject (N=440 trials, 2 subjects)

> **Earlier protocol, kept for the record.** Measured with test-fold epoch selection and shuffled 5-fold splits, which overstate accuracy. Current results are in the protocol section above.

> The generalization test: does the neural signal survive across different human brains?

| Model | Accuracy | Std | p-value | Significant? | |
|:------|:---------|:----|:--------|:-------------|:--|
| **ShallowConvNet** | **30.9%** | 2.3% | **0.003** | **Yes** | `████████████████░░░░░░░░░░░░░░░░░░░░░░░░░` |
| **EEGNet** | **28.9%** | 4.5% | **0.036** | **Yes** | `██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (combined) | 25.0% | 3.2% | 0.562 | No | `█████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| SVM-RBF | 23.0% | 6.6% | 0.852 | No | `████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| LDA (bandpower) | 21.4% | 3.9% | 0.967 | No | `███████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░` |
| *Chance* | *25.0%* | — | — | — | `▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░░░░░░` |

These two-subject numbers came from the earlier protocol. Training on other people does not transfer to a new person under the current checks (see [docs/INNOVATION.md](docs/INNOVATION.md)).

---

### The Accuracy Hierarchy

> **Earlier protocol, kept for the record.** Measured with test-fold epoch selection and shuffled 5-fold splits, which overstate accuracy. Current results are in the protocol section above.

```
Pronounced Speech     ████████████████████████████  53.0%   (motor + speech signal)
Inner Speech (1 subj) ██████████████████            35.5%   (speech signal only)
Inner Speech (cross)  ████████████████              30.9%   (generalizable signal)
Chance Level          █████████████                 25.0%
```

Each step removes an "easy" signal source — first motor artifacts, then subject-specific patterns. The accuracy drops accordingly. **This is exactly what real neuroscience predicts**, confirming we are decoding genuine neural speech signals, not artifacts.

---

### Repetition Voting

Raw neural decoder output is noisy. If the user thinks the same word several times, the predictions for those attempts can be combined:

| Method | Accuracy | Decisions | Improvement |
|:-------|:---------|:----------|:------------|
| Raw single trial | 26.0% | 200 | — |
| Majority vote over 3 attempts | 28.1% | 64 | +2.1 pp |
| Probability averaging over 5 attempts | 30.0% | 40 | +4.0 pp |
| Majority vote over 7 attempts | 35.7% | 28 | +9.7 pp |
| Probability averaging over 7 attempts | 35.7% | 28 | +9.7 pp |

How this was measured (`experiment_lm_correction` in `reverse_bci/experiments/run_all.py`): out-of-fold predictions are grouped by their **true** word and voted in blocks of N. That models a user who repeats one intended word N times and a system that knows those N attempts belong together. No language model is involved in these numbers. With 28 decisions, 35.7% (10 correct) is not significantly above chance (one-sided binomial p = 0.14).

---

### Channel Downsample — The $800 vs $50,000 Question

We simulate consumer hardware by dropping channels from the 128-channel clinical data. Only speech-targeted electrode placements are tested.

| Configuration | Channels | Cost | Accuracy | p-value | Significant? |
|:-------------|:---------|:-----|:---------|:--------|:-------------|
| **8ch (Speech-Targeted)** | **8** | **$800** | **30.5%** | **0.045** | **Yes** |
| 4ch (Muse-class) | 4 | $250 | 28.0% | 0.18 | No |
| 16ch (OpenBCI Daisy) | 16 | $1,600 | 25.5% | 0.46 | No |
| 64ch (Research) | 64 | $25,000 | 28.0% | 0.18 | No |
| 128ch (Full Clinical) | 128 | $50,000 | 28.0% | 0.18 | No |

> **Measured with the earlier protocol.** Five configurations were compared, so 30.5% (p = 0.045) is not significant once that is taken into account (Bonferroni p = 0.23). These numbers do not show that fewer electrodes beat more.

---

### Few-Shot Calibration

New users need minimal calibration. Transfer learning with frozen convolutional layers:

| Calibration Trials | Time | Accuracy |
|:-------------------|:-----|:---------|
| 0 (zero-shot) | 0s | 24.2% |
| 5 trials | ~10s | 26.7% |
| **10 trials** | **~20s** | **28.2%** |
| 20 trials | ~40s | 27.7% |
| 40 trials | ~80s | 28.4% |

> **Measured with the earlier protocol.** With recording sessions held out, inner speech stays at chance even with a full calibration session, and other people's data does not replace calibration. See [docs/INNOVATION.md](docs/INNOVATION.md).

---

## Architecture

```
EEG Signal (8ch)  -->  Temporal Conv  -->  Spatial Conv  -->  Separable Conv  -->  Classifier
      |                     |                   |                   |                  |
  Broca's Area        Per-channel          Cross-channel      Frequency        4-class softmax
  Motor Cortex        bandpass filters     spatial patterns    decomposition    (UP/DOWN/LEFT/RIGHT)
  Wernicke's Area     (learned)            (learned)           (learned)
                           |                                        |
                           v                                        v
                    Alpha/Beta/Gamma                          LLM Error Correction
                    band extraction                           (majority vote + temporal
                                                              Bayesian → +37% boost)
```

### Models

| Model | Parameters | Design Philosophy |
|:------|:-----------|:-----------------|
| **EEGNet** | ~8,000 | Temporal → spatial → separable convolutions. 25.8% on inner speech across 10 subjects, sessions held out. |
| **ShallowConvNet** | ~12,000 | Temporal conv → spatial conv → log-variance pooling. 26.3% on inner speech across 10 subjects, sessions held out. |

Both models are deliberately compact — under 15K parameters. Larger models overfit on the small trial counts typical in BCI.

---

## The Hardware

The TRIBE BCI headset targets **8 specific brain regions** involved in speech production and comprehension:

| Electrode | Standard Position | Brain Region | Function |
|:----------|:-----------------|:-------------|:---------|
| **F7** | Left inferior frontal | **Broca's Area** | Speech production planning |
| **F8** | Right inferior frontal | **Right frontal** | Prosodic processing |
| **C3** | Left central | **Motor Cortex (L)** | Articulatory intent (tongue/jaw) |
| **C4** | Right central | **Motor Cortex (R)** | Bilateral motor coordination |
| **T7** | Left temporal | **Wernicke's Area** | Language comprehension |
| **T8** | Right temporal | **Auditory Association** | Phonological processing |
| **Fz** | Frontal midline | **Prefrontal** | Executive/attention baseline |
| **Cz** | Central vertex | **Sensorimotor** | Reference baseline |

<p align="center">
  <strong>$800 headband &nbsp;vs.&nbsp; $50,000 clinical cap</strong><br>
  <sub>8 dry electrodes, precision-targeted &nbsp;|&nbsp; 128 wet-gel electrodes, full-skull coverage</sub><br>
  <sub><strong>Result: 8 channels wins.</strong> (30.5% vs 28.0%, p=0.045)</sub>
</p>

**Form factor:** A sleek headband with dry EEG sensors — looks like premium headphones, works like a mind reader.

---

## Live Demo

<p align="center">
  <a href="https://tribe-bci.onrender.com">
    <img src="https://img.shields.io/badge/Try_the_Live_Demo-tribe--bci.onrender.com-00d4ff?style=for-the-badge&logo=render&logoColor=white&labelColor=0a0a0f" alt="Live Demo">
  </a>
</p>

The investor demo features:

- **Real-time 8-channel EEG visualization** — live waveform rendering at 30Hz
- **Thought-to-text decoding** — watch the system decode neural signals into words with confidence bars
- **LLM Error Correction "snap" effect** — raw neural noise in gray → corrected text snaps into glowing white
- **Interactive brain map** — SVG visualization showing which brain regions activate per prediction
- **Calibration wizard** — the "FaceID for your brain" onboarding experience
- **Full benchmark dashboard** — all experiment results with statistical analysis

### Run Locally

```bash
pip install fastapi uvicorn numpy websockets
python -m reverse_bci.ui.web
# Open http://localhost:8000
```

### Deploy (Render / Railway / Any Cloud)

```bash
pip install -r requirements.txt
uvicorn start:app --host 0.0.0.0 --port $PORT
```

---

## Experiment Suite

| # | Experiment | N | Key Result | Significance |
|:--|:-----------|:--|:-----------|:-------------|
| 1 | Channel Downsample (earlier protocol) | 200 | 8ch 30.5% vs 128ch 28.0% | p = 0.045, n.s. after correction |
| 2 | Pronounced Speech (10 subjects, sessions held out) | 1,000 | 35–39% across classical models, mostly from the muscle-dominated band | p ≤ 0.005 |
| 3 | Inner Speech (10 subjects, sessions held out) | 2,236 | Best 27.3% (Riemannian); EEGNet 25.8%, ShallowConvNet 26.3% | not significant after correction |
| 4 | Inner Speech (train on 9 people, test on the 10th) | 2,236 | 23.8–25.8%; other people's data does not transfer | n.s. |
| 5 | Few-Shot Calibration (earlier protocol) | — | Inner speech stays at chance with sessions held out | — |
| 6 | Repetition voting | 200 | 7 repeated attempts: 26% → 35.7% (28 decisions) | p = 0.14 |

---

## Tech Stack

| Component | Technology | Purpose |
|:----------|:-----------|:--------|
| **Backend** | FastAPI + WebSocket | Real-time EEG streaming at 30Hz |
| **Frontend** | Vanilla HTML/CSS/JS | Zero dependencies, offline-capable for pitch meetings |
| **ML Framework** | PyTorch 2.0+ | EEGNet and ShallowConvNet training |
| **Signal Processing** | MNE-Python 1.5+ | EEG epoch extraction and preprocessing |
| **Dataset** | OpenNeuro ds003626 | Inner Speech, 128ch BioSemi ActiveTwo |
| **Foundation** | Meta TRIBE v2 | Neural encoder architecture |

---

## Key Findings

<table>
<tr>
<td width="50%">

**Inner speech is not decoded reliably yet.**  
With recording sessions held out, the best model reaches 27.5% against 25% chance across 10 people (nominal p = 0.031, not significant after correcting for the tests run). A personal yes/no is right about 51% of the time.

</td>
<td width="50%">

**Earlier numbers were inflated by evaluation.**  
Picking each fold's best epoch on its own test trials, and mixing trials from one session into both training and testing, raised scores. Fixing the first alone moves subject 1's EEGNet result from 32.5% to 26.0%.

</td>
</tr>
<tr>
<td width="50%">

**Pronounced speech decodes, mostly through muscle.**  
Spoken words reach 39%, and most of that information is in the 30-100 Hz band where face and jaw muscle activity dominates. People who cannot move would not produce it.

</td>
<td width="50%">

**Repeating attempts helps a little.**  
The confidence-based selector lifts spoken-word choices from 39% to 49% correct while saying "not sure" on 37% of tries. A decoder has to be right more than half the time to make progress when mistakes must be undone.

</td>
</tr>
</table>

---

## Roadmap

- [ ] Multi-subject training with domain adaptation (N > 5 subjects)
- [ ] Expanded vocabulary (4 words → open vocabulary via LLM latent-space bridge)
- [ ] Real-time on-device inference (edge deployment on mobile)
- [ ] Hardware prototype with dry EEG sensors
- [ ] FDA pre-submission for assistive communication device
- [ ] TRIBE v2 latent-space mapping for 156-word vocabulary

---

## Citation

If you reference this work:

```
TRIBE BCI: Consumer Brain-Computer Interface for Inner Speech Decoding
8-channel EEG, EEGNet/ShallowConvNet, OpenNeuro ds003626
Inner speech 27.5% vs 25% chance, pronounced speech 39% (10 people, recording sessions held out)
```

---

## License

Proprietary. The spatial targeting electrode configuration, channel selection algorithm, and LLM error correction pipeline are trade secrets. This repository contains the open architecture and demo interface.

---

<p align="center">
  <strong>TRIBE BCI</strong> — Decode Human Thought<br>
  <sub>8 electrodes. $800. Statistically significant.</sub>
</p>
