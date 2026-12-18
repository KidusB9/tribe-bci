# Second dataset: imagined sentences (Chisco)

Chisco (Zhang et al., 2024; OpenNeuro ds005170) is one of the largest public
imagined-speech EEG datasets: people read Chinese sentences and then imagined
saying them, about 6,000 sentences each over 5 days, on a 125-channel cap.
Each sentence belongs to one of 39 semantic categories (such as food, health
or travel). We used it to ask whether the imagined meaning of a sentence can
be read from EEG, on 3 of its 5 people.

## The trap

Sentences from the same category tend to come in a row within a recording
run, and EEG drifts slowly over a run. If trials are split at random, a test
trial almost always has training trials of the same category recorded seconds
before or after it. A decoder can then score well by recognising *when* a
trial was recorded, not *what* was imagined.

`reverse_bci/experiments/chisco.py` measures this with two controls:

- **Time only:** no EEG at all. Each test trial gets the category of the
  nearest training trial in time from the same run.
- **Shifted labels:** the same EEG decoder, but each run's labels are rolled
  by a random offset, so every label is paired with the wrong trial's EEG
  while neighbouring trials still share categories. Anything above chance can
  only come from time.

## Results

Balanced accuracy over 39 categories, filter-bank log-variance features with
a shrinkage LDA, 3 people (17,770 trials). Chance is 2.6%.

| Split | EEG decoder | Time only (no EEG) | EEG with shifted labels |
|:--|--:|--:|--:|
| Trials at random (5 folds) | 10.0% | **19.2%** | 9.4% |
| Whole runs held out | 3.0% | 2.0% | 3.0% |
| Whole days held out | 2.5% | 1.3% | 2.6% |

What this shows:

- **A random split makes the decoder look nearly 4 times better than chance, and
  none of it is the sentence.** Knowing only when a trial was recorded scores
  almost twice as high as the EEG decoder, and the decoder scores the same
  (9.4% against 10.0%) when every label is moved onto the wrong trial.
- **With whole runs or days held out, the decoder is at chance.** With runs
  held out it is 3.0%, above chance for 2 of 3 people by a 20-permutation
  test (p = 0.048, 0.48 and 0.048), but the shifted-label control scores the
  same 3.0%, so this small excess is not evidence of sentence content either.
- **Any decoding claim on data like this needs runs or days held out** and a
  time-only control. This toolkit now provides both.

## Reproduce

Download the preprocessed imagined-speech files from OpenNeuro
(`ds005170/derivatives/preprocessed_fif/sub-XX`), the sentence-to-category
map `textmaps.json`, and a `session run` list for each person, then:

```bash
python -m reverse_bci.experiments.chisco features --data /path/to/ds005170 \
    --textmaps textmaps.json --sessions runs_to_ses.txt --subject 01 \
    --out feats_sub-01.npz
python -m reverse_bci.experiments.chisco evaluate feats_sub-0*.npz \
    --out results/chisco/sentence_category.json
```

Feature extraction needs `mne` and takes about 10 minutes per person; the
test takes about 3 minutes per person on one CPU core.
