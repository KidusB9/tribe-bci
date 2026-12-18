# What innovation means for tribe-bci

## Who this is for

People who are awake and thinking but cannot speak or type: people living
with ALS/MND, after a brainstem stroke, or with severe cerebral palsy. Some
of them lose almost every muscle, including the ones that move the eyes.
For them, the useful thing a brain-computer interface can do is let them
say what they mean, reliably, without surgery, with equipment that costs
little and takes little setup.

## What counts as progress

A higher accuracy number on its own is not progress. A change counts as
innovation here only if it moves at least one of these, measured honestly:

1. **Correct choices per minute.** We report the Dal Seno et al. (2010)
   *utility*: bits per minute for a selector that has an undo. Each wrong
   choice costs another choice to undo it, so a decoder that is right half
   the time or less makes **zero** progress, however far above chance it is.
2. **Errors a person has to live with.** Accuracy of the choices actually
   made, and how often the system says "not sure, try again" instead of
   guessing. Saying "not sure" is better than saying the wrong word.
3. **Works without movement.** People with the least movement need this the
   most, so a result has to survive removing the frequency bands and
   electrodes where face and jaw muscle activity dominate.
4. **Setup burden.** How many labeled attempts a new user must record before
   the system is useful. Each one is tiring for someone with ALS.
5. **Honest evaluation.** Every number is from a recording session the model
   never saw, for each person separately, compared with a shuffled-label
   chance level. Failures are reported, not hidden.

As our own working bar (a judgement, not a clinical standard): a yes/no aid
should be right at least 80% of the time for most people. Below that, a
person repeats one answer in five or more.

## Where the project stands (December 2026)

Data: Nieto et al. (2022), 10 people, 4 words (up, down, right, left).
All numbers below come from
`python -m reverse_bci.experiments.usefulness`, session held out.

### Inner speech (imagined words): no usable signal yet

- Best single attempt: 27.5% (Riemannian model, chance 25%). The neural
  models score 25.8% (EEGNet) and 26.3% (ShallowConvNet). Nominal
  p = 0.010 across people, but not significant once corrected for the
  number of tests run. The filter-bank LDA scores 24.9%.
- No frequency band or electrode group lifts it above 26.7%.
- The selector never reaches positive utility, for any person or setting.
- The personal yes/no is right 50.9% to 52.6% of the time (chance 50%,
  not significant).
- More of the user's own calibration data does not help either, which
  suggests the limit is the signal, not the amount of training data.

So with this recording setup and these models, imagined words cannot yet
be told apart well enough to help anyone communicate.

### Pronounced speech: real signal, but mostly muscle

| What the model sees | Accuracy, one attempt (chance 25%) |
|:--|--:|
| All bands, all electrodes | 39.2% (filter-bank LDA) |
| 30-100 Hz only | 37.6% to 38.8% |
| 1-30 Hz only | 32.5% to 33.1% |
| 1-30 Hz, central half of the cap | 30.7% to 31.0% |

Most of the information is above 30 Hz, the band where muscle activity
dominates scalp EEG. Muscle activity also spreads to the central
electrodes, so even the 1-30 Hz central result (still above chance,
p ≤ 0.01) cannot be called brain signal with this recording.

### Repeating attempts helps a little; the decoder is the bottleneck

The new confidence-based selector (`reverse_bci/selector.py`) lets a person
repeat an attempt until the decoder is sure, and says "not sure" after 8
tries. On pronounced speech with the filter-bank LDA:

| Setting | Accuracy of choices made | Gives up | Attempts | Utility |
|:--|--:|--:|--:|--:|
| One attempt | 39.0% | 0% | 1.0 | 0.16 bits/min |
| Always 5 attempts, vote | 41.1% | 0% | 5.0 | 0.13 bits/min |
| Stop at 90% confidence | 45.5% | 27% | 5.3 | 0.24 bits/min |
| Stop at 95% confidence | 48.8% | 37% | 5.9 | 0.25 bits/min |

Utility is above zero for only 4 of 10 people with this model, and for at
most 5 of 10 with the Riemannian model. Repetition helps less than it would
if attempts were independent; one likely reason is that errors are tied to
the session rather than random from attempt to attempt.

### A personal yes/no is the closest to useful, and still short

For each person, the two words easiest to tell apart are picked from their
training sessions only. One attempt is right 61% to 63% of the time
(chance 50%, p ≤ 0.004 across people). With confidence stopping, at most 3 of
10 people reach our 80% bar.

### Other people's data does not replace calibration

Training on the other nine people and aligning to the new user's own
unlabeled session gives 27.6%. Training on just **4 labeled attempts per
word from the user** gives 31.7%, and 8 per word gives 34.6%. A few minutes
of the user's own data is worth more than nine other people's.

## What we think would actually help next

- **Test on recordings where the target users' signal exists.** Attempted
  speech or attempted movement from people who cannot move, or at least
  with muscle activity recorded separately so it can be removed. This
  toolkit can score any such dataset the same way.
- **Be explicit about muscle.** Many people with dysarthria or early ALS
  still have some face movement. A decoder that uses that on purpose, and
  says so, could help them sooner than a pure brain decoder.
- **Look beyond the current models.** EEGNet (25.8%) and ShallowConvNet
  (26.3%) do no better than the classical models with sessions held out,
  so a bigger network on the same signal is unlikely to be the answer.
- **Close the loop.** Every number here is offline. People adapt when they
  see feedback, so an online test is the only real proof.

## References

- Nieto et al. (2022). Thinking out loud, an open-access EEG-based BCI
  dataset for inner speech recognition. *Scientific Data*, 9, 52.
- Dal Seno, Matteucci & Mainardi (2010). The utility metric: a novel method
  to assess the overall performance of discrete brain-computer interfaces.
  *IEEE TNSRE*, 18(1), 20-28.
- Wolpaw et al. (2002). Brain-computer interfaces for communication and
  control. *Clinical Neurophysiology*, 113(6), 767-791.
- Goncharova et al. (2003). EMG contamination of EEG: spectral and
  topographical characteristics. *Clinical Neurophysiology*, 114(9), 1580-1593.
- Zanini et al. (2018). Transfer learning: a Riemannian geometry framework
  with applications to brain-computer interfaces. *IEEE TBME*, 65(5), 1107-1116.
