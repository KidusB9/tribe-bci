<p align="center">
  <img src="https://img.shields.io/badge/Spoken_words%2C_2_face_electrodes-95%25_(chance_25%25)-10b981?style=for-the-badge&labelColor=0a0a0f" alt="Spoken words from two face electrodes">
  <img src="https://img.shields.io/badge/Yes%2Fno%2C_2_face_electrodes-99%25-10b981?style=for-the-badge&labelColor=0a0a0f" alt="Yes or no from two face electrodes">
  <img src="https://img.shields.io/badge/Inner_speech%2C_EEG-27.3%25_(chance_25%25)-f59e0b?style=for-the-badge&labelColor=0a0a0f" alt="Inner speech accuracy">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11+-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/FastAPI-0.104+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/MNE--Python-1.5+-5c6bc0?style=flat-square" alt="MNE">
  <img src="https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey?style=flat-square" alt="License: CC BY-NC 4.0">
  <img src="https://img.shields.io/badge/Demo-Live-brightgreen?style=flat-square&logo=render&logoColor=white" alt="Live Demo">
</p>

<h1 align="center">TRIBE BCI</h1>

<p align="center">
  <strong>Low-cost, honestly measured communication tools for people who cannot speak.</strong><br>
  <sub>All results are on recorded data, tested on recording days the system never trained on. Nothing here has been tested live with patients yet.</sub>
</p>

<p align="center">
  <a href="https://tribe-bci.onrender.com"><strong>Live Demo</strong></a> &nbsp;&middot;&nbsp;
  <a href="#results-at-a-glance"><strong>Results</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a> &nbsp;&middot;&nbsp;
  <a href="#hardware"><strong>Hardware</strong></a> &nbsp;&middot;&nbsp;
  <a href="#documentation"><strong>Docs</strong></a>
</p>

---

## Why TRIBE BCI exists

My father passed away after a severe left-hemisphere stroke that left him paralyzed. Like many stroke survivors and people with ALS, the pathways between his brain and his body were damaged while his mind stayed intact.

When I looked for a way for him to communicate, I found two extremes:

1. **Clinical EEG systems** cost tens of thousands of dollars, use up to 128 wet-gel electrodes and keep the patient in a hospital setting.
2. **Implanted interfaces** such as Neuralink require brain surgery, which many stroke survivors cannot undergo.

TRIBE BCI aims to close that gap with affordable, non-invasive hardware and software that is measured honestly, so that the people who depend on it can trust what it says.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.svg">
  <img src="docs/figures/pipeline-light.svg" alt="Pipeline: two face electrodes, any LSL board, signal features, personal decoder, confidence gate, phrase or yes / no spoken aloud" width="100%">
</picture>

---

## Results at a glance

Every number below holds out whole recording days: the system is trained on two days and tested on a third it never saw, separately for each of the 10 people in [OpenNeuro ds003626](https://openneuro.org/datasets/ds003626) (Nieto et al., 2022). Chance is 25% for 4 words and 50% for yes / no.

| What is decoded | Sensors | Result | Details |
|:--|:--|:--|:--|
| Which of 4 words a person **says aloud** | 2 electrodes beside the mouth | **95.2%** with MiniRocket, every person at 79% or more (band power: 86.0%) | [MINIROCKET.md](docs/MINIROCKET.md) |
| Telling when a person **starts to speak**, with no cue | 2 electrodes beside the mouth | **99.8%** of spoken attempts caught within 1.25 s, 0.21 false starts per minute of silence | [SPEECH_DETECTION.md](docs/SPEECH_DETECTION.md) |
| Spoken words when one electrode is **weaker** than in calibration | 2 electrodes beside the mouth | **94.9%**, the same as a clean day, with per-trial scaling (81.7% without) | [ROBUSTNESS.md](docs/ROBUSTNESS.md) |
| A **yes / no** answer, spoken | 2 electrodes beside the mouth | **99.0%** of answers right, 1.02 attempts per answer | [MINIROCKET.md](docs/MINIROCKET.md) |
| Phrases on the phrase board, spoken | 2 electrodes beside the mouth | **3.92** right phrases per minute, no warm-up (EEG: 0.16) | [MINIROCKET.md](docs/MINIROCKET.md) |
| **Any message, spelled** letter by letter with word prediction | 2 electrodes beside the mouth | **7.3** correct characters per minute, 8.3 re-centred on the day (EEG: 0.6) | [SPELLING.md](docs/SPELLING.md) |
| Spelling when the board **remembers earlier messages** | 2 electrodes beside the mouth, simulated days | **15.9** characters per minute against 8.4, if people repeat themselves as assumed | [SPELLING.md](docs/SPELLING.md#remembering-what-the-person-has-written) |
| Spoken words with **no calibration**, from other people's recordings | 2 electrodes beside the mouth | 64.6%; 78.8% after 8 of the person's own attempts | [MUSCLE.md](docs/MUSCLE.md#starting-without-calibration) |
| Which of 4 words a person says aloud | 128-channel EEG cap | 39.2%, mostly from face and jaw muscle activity | [INNOVATION.md](docs/INNOVATION.md) |
| Which of 4 words a person **only imagines** | 128-channel EEG cap | 27.3%, not reliably above chance | [Benchmark](#benchmark) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sensors-dark.svg">
  <img src="docs/figures/sensors-light.svg" alt="Accuracy for each sensor set and each person: two mouth electrodes 86.0% for spoken words, 128-channel EEG 39.2%, imagined words near 25% chance" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/yes_no-dark.svg">
  <img src="docs/figures/yes_no-light.svg" alt="Yes / no accuracy for each of 10 people with MiniRocket, mean 99.0%, lowest 93.6%" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/phrases_per_minute-dark.svg">
  <img src="docs/figures/phrases_per_minute-light.svg" alt="Right phrases per minute: EEG 0.16, or 0.38 with warm-up; two mouth electrodes 2.06, or 2.51 with warm-up; with MiniRocket 3.92" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/minirocket-dark.svg">
  <img src="docs/figures/minirocket-light.svg" alt="Accuracy for each of 10 people on a new day: band power 86.0%, MiniRocket 95.2%, better for every person" width="100%">
</picture>

What this means:

- **A stronger decoder from open-source time-series research.** MiniRocket, from the aeon library, keeps when the muscles fire rather than only how strongly. On the same two electrodes it lifts spoken words from 86.0% to 95.2%, better for all 10 people, and nearly doubles phrases per minute. See [MINIROCKET.md](docs/MINIROCKET.md).
- **The most useful result so far comes from face muscles, not the brain.** Two stick-on electrodes beside the mouth decode spoken words far better than a full EEG cap. This could help people who have lost their voice but can still move their mouth, such as after a laryngectomy or with dysarthria. It has not yet been tested on mouthed or silent words.
- **Imagined speech is not decoded yet.** No model in this repository decodes imagined words reliably from EEG: not the classical models, not neural networks, and not LaBraM, an EEG model pretrained on about 2,500 hours of recordings (26.5%, see [FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md)). Nothing here helps people who cannot move their face at all yet.
- **Beyond fixed phrases.** Spelling mode writes any message from the same four words at about one and a half words a minute, about twice that once it remembers the person's earlier messages, and a new person can start before calibrating, at 64.6%, from other people's recordings.
- **No cue needed.** The same two electrodes notice when someone starts to speak: 99.8% of attempts caught in 1.25 s, with about one false start every five minutes of silence, which is the basis for a self-paced mode. See [SPEECH_DETECTION.md](docs/SPEECH_DETECTION.md).
- **Holds up when the setup is not perfect.** Scaling each attempt removes the effect of an electrode that sits further from the muscle, and if one electrode fails, the other alone still gives 91.5%. See [ROBUSTNESS.md](docs/ROBUSTNESS.md).
- **Even one electrode works.** With MiniRocket, the single electrode under the chin reads spoken words at 92.8%, and a board sampling at 100 Hz loses nothing, so the cheapest single-channel muscle sensors become an option to test.
- **Calibration is short and the hardware is inexpensive.** About 5 minutes of calibration over two sittings gives 94.6% with MiniRocket (85.6% with band power).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/calibration-dark.svg">
  <img src="docs/figures/calibration-light.svg" alt="Accuracy against calibration attempts per word: 79.2% with 2, 85.6% with 8, 86.0% with all; lowest person 60.4% to 73.0%" width="100%">
</picture>

---

## Quick start

```bash
git clone https://github.com/KidusB9/tribe-bci.git
cd tribe-bci
pip install -r requirements.txt
pip install pylsl              # only for live devices
pip install aeon               # MiniRocket decoder, the default for live devices
```

**Replay a recorded day** through the phrase board, using the two mouth electrodes:

```bash
python -m reverse_bci.speller.app replay --data /path/to/ds003626 \
    --subject 4 --day 3 --sensors mouth --say "Please call my family"
```

**Use a live device** that streams over Lab Streaming Layer: check electrode contact, record a calibration session on each of two days, then use the phrase board or the yes / no mode.

```bash
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 check
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz calibrate --per-word 8
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz use        # phrase board
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz yesno      # yes / no answers
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz spell      # spell any message
```

[docs/FACE_SENSORS.md](docs/FACE_SENSORS.md) covers setup, electrode placement and safety. [docs/LIVE_TEST.md](docs/LIVE_TEST.md) describes a first live test.

**Reproduce the results:**

```bash
python -m reverse_bci.experiments.muscle --data /path/to/ds003626 \
    --analyses sensors practical yesno --jobs 4
python -m reverse_bci.speller.yesno --data /path/to/ds003626
python -m reverse_bci.speller.spell_replay --data /path/to/ds003626 --jobs 4
python -m reverse_bci.experiments.transfer --data /path/to/ds003626
python -m reverse_bci.experiments.minirocket --data /path/to/ds003626 --jobs 4
python -m reverse_bci.experiments.labram --data /path/to/ds003626 --weights labram-base.pth
python -m reverse_bci.experiments.usefulness --data /path/to/ds003626 \
    --condition pronounced --jobs 4
python -m reverse_bci.benchmark_clinical --data /path/to/ds003626 \
    --subjects 1 2 3 4 5 6 7 8 9 10 --cv session --permutations 100 --no-neural
```

Saved outputs are in `results/`, and `python docs/figures/make_figures.py` redraws every chart in this README from them. Run the tests with `python -m pytest tests`.

---

## What is in the repository

| Component | Location | Purpose |
|:--|:--|:--|
| Phrase board | `reverse_bci/speller/` | 11 everyday phrases chosen with four directions, an undo and speech output |
| Yes / no mode | `reverse_bci/speller/yesno.py` | Picks each person's two most distinct words and stays silent when unsure |
| Spelling mode | `reverse_bci/speller/spelling.py` | Any message from four words: letter groups, word prediction and undo |
| Adaptive decoder | `reverse_bci/speller/decoder.py`, `reverse_bci/warmup.py` | A one-minute daily warm-up, then learning from every choice the person keeps |
| Confidence selector | `reverse_bci/selector.py` | Repeats an attempt until the decoder is sure, instead of guessing |
| Device input | `reverse_bci/headsets/` | Lab Streaming Layer (any compatible board), Muse, Emotiv and a simulator |
| Benchmark | `reverse_bci/benchmark_clinical.py` | Per-person evaluation with recording days held out, permutation tests and group statistics |
| Experiments | `reverse_bci/experiments/` | Brain versus muscle analysis, usefulness measures and a leakage check for other datasets |
| Neural models | `reverse_bci/eeg_encoder.py` and related | EEGNet and ShallowConvNet baselines |
| Web demo | `reverse_bci/ui/web.py` | Demonstration interface (see [Live demo](#live-demo)) |

---

## Benchmark

`reverse_bci/benchmark_clinical.py` evaluates each person separately and reports accuracy, balanced accuracy, Cohen's kappa, a binomial p-value and a label-shuffled permutation p-value. Across people it reports a bootstrap 95% confidence interval and a one-sided Wilcoxon test against chance.

**Imagined speech**, 4 words, chance 25%, 2,236 trials from 10 people, recording days held out:

| Model | 5-fold shuffled CV | Recording day held out | People above chance | Wilcoxon p |
|:--|--:|--:|--:|--:|
| LDA (band power) | 25.0% | 25.3% | 3/10 | 0.62 |
| LDA (combined) | 24.8% | 26.5% | 7/10 | 0.14 |
| SVM-RBF (combined) | 23.5% | 25.1% | 4/10 | 0.63 |
| Riemannian tangent space + LR | 21.3% | **27.3%** (95% CI 25.5 to 29.1) | 7/10 | 0.031 |
| EEGNet | not run | 25.8% (95% CI 23.9 to 27.6) | 7/10 | 0.13 |
| ShallowConvNet | not run | 26.3% (95% CI 25.4 to 27.0) | 8/10 | 0.014 |

- No model decodes imagined speech reliably. No result survives correction for the number of tests in this table.
- Shuffled k-fold is the wrong protocol for this data: the Riemannian model scores below chance with it and above chance when whole days are held out.
- As a positive control, the same pipeline reaches 35.2% to 38.9% on **spoken** words, with 8 or 10 of 10 people above chance (Wilcoxon p ≤ 0.005), so the benchmark finds signal when it is there.

Other measurements, all with recording days held out ([INNOVATION.md](docs/INNOVATION.md)):

- **Daily warm-up:** about one minute of known words each day raises spoken-word EEG decoding from 38.6% to 52.1% (better for 9 of 10 people, p = 0.003), and to 58.4% when the decoder also learns from confirmed choices (p = 0.005). Imagined speech gains only 1 to 2 points.
- **Confidence selector:** lifts spoken-word EEG choices from 39% to 49% correct while answering "not sure" on 37% of attempts.
- **Same-day testing misleads:** cross-validation inside one sitting gives 54.2% for spoken words, while the same model scores 34.0% on another day.
- **Second dataset (Chisco, imagined sentences):** a random trial split gives 10.0% against 2.6% chance, but recording time alone gives 19.2% with no EEG. With runs or days held out, decoding is at chance ([CHISCO.md](docs/CHISCO.md)).

### Evaluation note

Results published in this README before December 2026 were inflated by two evaluation errors: each fold kept the training epoch that scored best on that fold's own test trials, and trials from one sitting were used for both training and testing. Both are fixed. The first fix alone moves subject 1's EEGNet result from 32.5% to 26.0%. The earlier tables are kept in [docs/EARLIER_RESULTS.md](docs/EARLIER_RESULTS.md) for the record and should not be cited.

---

## Hardware

### Two face electrodes (recommended for now)

Any battery-powered board with at least two channels that streams over Lab Streaming Layer can be used, such as the OpenBCI Ganglion or Cyton, BITalino or the Upside Down Labs Neuro PlayGround Lite. [docs/FACE_SENSORS.md](docs/FACE_SENSORS.md#hardware-that-fits) lists options with prices and sellers. None has been tested with this software yet.

### Planned EEG headband

The original design targets 8 scalp positions over speech-related areas:

| Electrode | Position | Region |
|:--|:--|:--|
| F7 | Left inferior frontal | Broca's area (speech planning) |
| F8 | Right inferior frontal | Prosody |
| C3, C4 | Left and right central | Motor cortex (articulation) |
| T7 | Left temporal | Wernicke's area (comprehension) |
| T8 | Right temporal | Auditory association |
| Fz | Frontal midline | Attention baseline |
| Cz | Central vertex | Sensorimotor reference |

In earlier measurements, these 8 channels were not significantly better than the full 128-channel cap, and with recording days held out, imagined speech is at chance even with all 128 channels. The headband remains a research direction, not a validated device.

---

## Live demo

<p align="center">
  <a href="https://tribe-bci.onrender.com">
    <img src="https://img.shields.io/badge/Try_the_Live_Demo-tribe--bci.onrender.com-00d4ff?style=for-the-badge&logo=render&logoColor=white&labelColor=0a0a0f" alt="Live Demo">
  </a>
</p>

The web demo shows the planned user experience: an 8-channel signal display, a calibration flow, a brain map and the benchmark dashboard. Its decoded words and confidence bars are simulated for illustration and are not produced by a decoder.

```bash
pip install fastapi uvicorn numpy websockets
python -m reverse_bci.ui.web          # open http://localhost:8000
```

To deploy on Render, Railway or another host:

```bash
pip install -r requirements.txt
uvicorn start:app --host 0.0.0.0 --port $PORT
```

---

## Documentation

| Document | Contents |
|:--|:--|
| [INNOVATION.md](docs/INNOVATION.md) | What progress means for the people this is for, and where the project stands |
| [MUSCLE.md](docs/MUSCLE.md) | Brain versus face muscle, what a two-electrode setup needs, yes / no accuracy |
| [FACE_SENSORS.md](docs/FACE_SENSORS.md) | Running the phrase board and yes / no mode on two face electrodes, and hardware options |
| [SPELLER.md](docs/SPELLER.md) | The phrase board, daily warm-up and learning during use |
| [SPELLING.md](docs/SPELLING.md) | Spelling any message with four words, and how fast it is |
| [MINIROCKET.md](docs/MINIROCKET.md) | The MiniRocket decoder, what it changes, and the other open-source tools tried |
| [SPEECH_DETECTION.md](docs/SPEECH_DETECTION.md) | Noticing when someone starts to speak, for use without a cue |
| [ROBUSTNESS.md](docs/ROBUSTNESS.md) | Weaker electrodes, mains hum, noise and a dead electrode |
| [FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md) | A pretrained EEG model (LaBraM) on imagined speech |
| [LIVE_TEST.md](docs/LIVE_TEST.md) | Protocol for a first live test |
| [CHISCO.md](docs/CHISCO.md) | Leakage check on a second dataset |
| [EARLIER_RESULTS.md](docs/EARLIER_RESULTS.md) | Results from before the evaluation fixes, kept for the record |

---

## Roadmap

- [x] Evaluation with recording days held out, permutation tests and group statistics
- [x] Phrase board with undo, speech output, daily warm-up and learning during use
- [x] Live input from any Lab Streaming Layer device, with an electrode contact check
- [x] Yes / no mode on two face electrodes
- [x] Spelling mode with word prediction, for messages beyond the phrase board
- [x] Starting a new person from other people's recordings, before calibration
- [x] MiniRocket decoder: 95.2% on spoken words from two electrodes, with no daily warm-up
- [x] Detecting when someone starts to speak, for a self-paced mode
- [x] Self-paced phrase board: no Enter key, reading starts when the person speaks
- [ ] First live test with healthy volunteers ([LIVE_TEST.md](docs/LIVE_TEST.md))
- [ ] Mouthed and silent words, and the best electrode positions for two-electrode setups
- [ ] Testing with people who have lost their voice
- [ ] Imagined speech from EEG that holds up on new recording days

---

## Citation

```
TRIBE BCI: low-cost communication tools for people who cannot speak.
OpenNeuro ds003626, 10 people, recording days held out.
Spoken words from two face electrodes: 95.2% (chance 25%); yes / no: 99.0%.
Imagined speech from 128-channel EEG: 27.3% (chance 25%), not reliably above chance.
https://github.com/KidusB9/tribe-bci
```

---

## License

[Creative Commons Attribution-NonCommercial 4.0 International](LICENSE) (CC BY-NC 4.0). You may use, share and adapt this work for non-commercial purposes with attribution. Commercial use requires permission from the author.

---

<p align="center">
  <strong>TRIBE BCI</strong><br>
  <sub>Measured honestly, built for the people who need it.</sub>
</p>
