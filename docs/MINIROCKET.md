# MiniRocket: a better decoder for the two mouth electrodes

The decoder used until now kept one number per electrode and frequency band:
how much power the signal had over the whole attempt. That throws away *when*
the muscles fire, and the four words (up, down, right, left) are made with
different mouth movements in a different order.

[MiniRocket](https://arxiv.org/abs/2012.08791) (Dempster, Schmidt and Webb,
2021) keeps that timing. It runs the raw signal through about 10,000 small,
fixed convolution kernels and, for each one, keeps the share of time its output
is positive. Only a linear (ridge) classifier on top is trained. We use the
open-source implementation in [aeon](https://github.com/aeon-toolkit/aeon).

The idea follows the one behind TRIBE, the brain-encoding model this
repository grew from: keep a large, fixed feature extractor and train only a
small layer on top, which is what a person's 25 to 30 attempts per word can
support.

## Results

Ten people from OpenNeuro ds003626, the two electrodes beside the mouth (EXG7
and EXG8), words spoken aloud. Each recording day is decoded by a model that
never saw it: the kernels are fitted on the other days' signals, and the
classifier on their labels. Chance is 25%.

| Decoder | Accuracy on a new day | Lowest person |
|:--|--:|--:|
| Band power, LDA (before) | 86.0% | 73.0% |
| **MiniRocket, ridge** | **95.2%** | **79.0%** |
| Band power, re-centred on the day | 89.4% | 79.2% |
| **MiniRocket, re-centred on the day** | **96.9%** | **85.0%** |
| MiniRocket with the words shuffled | 23.1% | 18.0% |

MiniRocket was better for 10 of 10 people (Wilcoxon p = 0.002). With the words
shuffled within each day it falls to chance, so the gain is not a leak.
Different random kernels (3 seeds) and sampling rates (64, 128 and 256 Hz) all
gave 94.7% to 95.3%. "Re-centred" means each day's features are standardised
on that day's own attempts, without their labels.

It also needs less calibration. With only a few attempts per word from each of
the two earlier days (one random draw):

| Attempts per word per day | Band power | MiniRocket |
|:--|--:|--:|
| 2 | 79.9% | 86.9% (better for 7 of 10, p = 0.027) |
| 4 | 82.4% | 90.8% (9 of 10, p = 0.006) |
| 8 | 85.5% | 94.6% (10 of 10, p = 0.002) |

What it changes for the person, replayed on the recorded days:

| Mode | Band power | MiniRocket |
|:--|--:|--:|
| Yes / no, answers right | 97.1% (lowest 87.9%) | **99.0%** (lowest 93.6%), 1.02 attempts each |
| Phrase board, right phrases per minute | 2.06 (2.51 with warm-up and learning) | **3.92**, with no warm-up |
| Spelling, correct characters per minute | 5.0 (lowest 0.8) | **7.3** (lowest 1.1) as in the app; **8.3** (lowest 4.7) re-centred on the day |
| Spelling, sentences finished within 10 minutes | 87% | 94%; 100% re-centred |

MiniRocket needs no daily warm-up: adding the warm-up and learning lowered the
phrase board to 2.47 per minute, because 16 attempts are too few to re-centre
10,000 features. The app therefore uses MiniRocket as it comes from the earlier
days.

## What it does not change

- **Imagined speech stays at chance:** 26.3% with MiniRocket against 25.7%
  with band power on the same two electrodes (p = 0.51).
- **All 8 face electrodes do not find it either.** With MiniRocket and
  per-trial scaling, inner speech reads 26.3% (p = .22 against chance) and
  visualized words 27.8% (p = .28), against 22.4% and 23.0% with shuffled
  labels. One person reaches 50% on visualized words, which may be small
  movements and would need its own check; no one else passes 32%. So this
  dataset shows no measurable muscle trace of unspoken words.
- **Starting without calibration** improved from 64.6% to 69.2% on average,
  but only for 6 of 10 people (p = 0.38), so other people's recordings are
  still only a stopgap. See below for what helps a little.
- Everything here is replayed recorded data from people speaking aloud with
  healthy muscles. Mouthed and weak speech still have to be tested live.

## Cheaper hardware

Because MiniRocket reads the timing of a single signal well, the hardware can
be simpler. Spoken words, each day held out:

| Setup | MiniRocket | Band power |
|:--|--:|--:|
| 2 electrodes, 256 Hz | **95.2%** (lowest 79.0%) | 86.0% (lowest 73.0%) |
| Only the electrode under the chin (EXG8) | **92.8%** (lowest 72.0%) | 76.6% |
| Only the electrode beside the lower lip (EXG7) | **90.7%** (lowest 71.3%) | 75.9% |
| 2 electrodes, board sampling at 125 Hz | 95.1% | |
| 2 electrodes, board sampling at 100 Hz | 95.1% | |

**One electrode with MiniRocket beats two with band power.** A board that
samples at 100 Hz loses nothing, which opens up the cheapest single-channel
muscle sensors. None of this has been tested with a real low-cost board yet.

## Starting a new person without calibration

A new person decoded only from the other nine people's recordings scores
69.2% with MiniRocket (lowest 38.3%). Lining up each person's signals first
(Euclidean alignment) did not help: 65.3% with band power, 67.2% with
MiniRocket.

Self-training helps a little: the model guesses the words of the new
person's own attempts, without labels, and learns again from the half it is
surest about, twice over. That raises the average to **76.8%**, better for
8 of 10 people (p = 0.037), but the lowest person falls from 38.3% to 35.8%,
because the model can learn its own mistakes. Two attempts per word of the
person's own data are still worth more (82.8%), so the app keeps asking for
calibration.

## Other open-source tools we tried

| Tool or idea | Spoken words on a new day | Kept? |
|:--|--:|:--|
| Power over time in 6 windows per band, added to band power | 91.2% | No, MiniRocket does more |
| Hudgins time-domain features, as in LibEMG (MAV, WL, ZC, SSC) | 86.6% | No |
| pyRiemann tangent space on time-delay embedded signals | 86.8% | No |
| MiniRocket on log envelopes instead of raw signals | 94.4% | No, raw is as good |
| wordfreq's 10,000-word English list for spelling | about 2% fewer choices on new sentences | No, too small a gain for a new dependency |
| Euclidean alignment across people, without calibration | 65.3% to 67.2% against 64.6% to 69.2% | No |
| MultiRocket (aeon), with per-trial scaling | 94.2% against 95.0%, lowest person 82.4% | No, worse for 5 of 10 people |
| Hydra (aeon), with per-trial scaling | 95.1%, lowest person 86.0% against 80.0% | Not yet, better for 3 people and worse for 3 (p = 1.0) |
| MiniRocket and Hydra averaged | 95.8%, lowest person 85.0% | Not yet, better for 2 people, worse for 1 (p = .5); worth retesting on live data |
| LaBraM, a pretrained EEG model, on imagined speech | 26.5% | No, see [FOUNDATION_MODELS.md](FOUNDATION_MODELS.md) |

The MultiRocket and Hydra rows come from [`reverse_bci/experiments/convolution_models.py`](../reverse_bci/experiments/convolution_models.py) ([results](../results/convolution_models.json)). Hydra helps the two lowest scorers most (80% to 86% and 85% to 87%), which is the direction that matters, but with 10 people the gain is not distinguishable from chance, so MiniRocket stays the default.

## Reproduce

```bash
pip install aeon
python -m reverse_bci.experiments.minirocket --data /path/to/ds003626 --jobs 4 \
    --out results/muscle/minirocket.json
python -m reverse_bci.experiments.minirocket --data /path/to/ds003626 --analysis hardware \
    --jobs 4 --out results/muscle/minirocket_hardware.json
python -m reverse_bci.experiments.minirocket --data /path/to/ds003626 \
    --analysis no-calibration --out results/muscle/minirocket_no_calibration.json
python -m reverse_bci.speller.yesno --data /path/to/ds003626 --decoder minirocket \
    --out results/speller/yes_no_minirocket.json
python -m reverse_bci.speller.replay --data /path/to/ds003626 --sensors mouth \
    --decoder minirocket --jobs 4 --out results/speller/pronounced_mouth_minirocket.json
python -m reverse_bci.speller.spell_replay --data /path/to/ds003626 --decoder minirocket \
    --fixed --jobs 4 --out results/speller/spelling_mouth_minirocket_fixed.json
```

In the live app MiniRocket is the default (`--decoder minirocket`). It reads the
raw attempts that profiles keep from this version on, so a profile made with an
earlier version needs two new calibration days, or `--decoder filterbank`.
