# A pretrained EEG model on imagined speech

Imagined words are the open problem in this project: every model tried so
far, neural networks included, stays near the 25% chance level when the
recording day is held out. One reason could be that 200 or so attempts per
person are too few to learn EEG from scratch. Foundation models answer that
by learning from thousands of hours of other people's EEG first, the way
TRIBE builds on large pretrained encoders.

We tested [LaBraM](https://github.com/935963004/LaBraM) (Jiang, Zhao and Lu,
ICLR 2024), pretrained on about 2,500 hours of EEG. Its base weights are MIT
licensed; they are not stored in this repository. The model code comes from
[braindecode](https://braindecode.org).

## Setup

- The 128 BioSemi electrodes are matched to LaBraM's named positions: 72 sit
  within 8 degrees of one, and only those are used.
- Signals are filtered at 0.1 to 75 Hz with a 50 Hz notch, resampled to
  200 Hz and scaled to units of 100 microvolts, as LaBraM expects. Each
  3-second attempt becomes three one-second patches per electrode.
- **Frozen:** the pretrained model's output, averaged per electrode, read by
  a regularised logistic regression.
- **Fine-tuned:** the last two of its 12 transformer blocks and a new output
  layer trained on the person's other days (25 epochs).
- Each recording day is decoded by a model that never saw it, for each of
  the 10 people. The words are also shuffled within each day as a check.
- The checkpoint is read with PyTorch's `weights_only` loader, so no code
  stored in the file can run.

## Results

Chance is 25%. p is a one-sided Wilcoxon test across the 10 people,
before any correction for the number of tests.

| Words | Decoder | Accuracy on a new day | Lowest person | Above chance | p |
|:--|:--|--:|--:|--:|--:|
| Imagined | LaBraM, frozen | 26.5% | 21.2% | 6 / 10 | 0.25 |
| Imagined | LaBraM, fine-tuned | 23.9% | 18.8% | 4 / 10 | 0.88 |
| Imagined | LaBraM, frozen, words shuffled | 24.1% | 21.2% | 2 / 10 | 0.93 |
| Spoken (EEG) | LaBraM, frozen | 34.8% | 28.3% | 10 / 10 | 0.001 |
| Spoken (EEG) | LaBraM, fine-tuned | 29.4% | 22.5% | 8 / 10 | 0.010 |
| Spoken (EEG) | Band power with LDA, for comparison | 39.2% | 28.0% | 10 / 10 | |

**Imagined speech stays at chance with a pretrained model too.** On spoken
words, where the EEG does carry signal (mostly from the face muscles), the
pretrained features find it but do worse than simple band power, and
fine-tuning on so few attempts makes them worse still.

This adds to the evidence in [INNOVATION.md](INNOVATION.md) that the limit
is the signal in these recordings, not the model. The useful next steps for
people who cannot move their face are recordings of *attempted* speech from
the people who need it, and live tests with feedback.

## Reproduce

```bash
pip install braindecode mne
# download checkpoints/labram-base.pth from https://github.com/935963004/LaBraM
python -m reverse_bci.experiments.labram --data /path/to/ds003626 \
    --weights labram-base.pth --out results/labram.json
```
