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
- A pretrained EEG foundation model does not help either: LaBraM scores
  26.5% frozen and 23.9% fine-tuned (see [FOUNDATION_MODELS.md](FOUNDATION_MODELS.md)).
- The selector never reaches positive utility, for any person or setting.
- The personal yes/no is right 50.9% to 52.6% of the time (chance 50%,
  not significant).
- More of the user's own calibration data does not help either, which
  suggests the limit is the signal, not the amount of training data.
- A daily warm-up (below) adds only 1 to 2 points, so day-to-day drift is
  not the main problem here.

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

### A test in the same sitting overstates the next day by 20 points

Most demos train and test a decoder in one sitting. With pronounced speech,
5-fold cross-validation inside one session gives **54.2%**. The same model,
trained on that session and tested on the person's other days, gives
**34.0%** (higher in the same sitting for all 10 people, p = 0.001). For
one person it is 88% in the sitting and 52% the next day. A family shown the
first number would expect a tool that does not exist yet. (Inner speech:
24.1% vs 25.9%, both at chance.)

### A one-minute warm-up each day recovers much of the loss (pronounced speech)

`reverse_bci/warmup.py` uses the first 16 trials of a new day, about 72
seconds at 4.5 seconds per attempt, before the person starts using the
system. It re-centres that day's features on the warm-up trials only, then
adds the warm-up trials, with their known words, to the training set. Every
setting below is scored on the same trials: those after the first 16 of
each session.

| Filter-bank LDA, pronounced speech | One attempt (chance 25%) | Better than no warm-up |
|:--|--:|--:|
| No warm-up | 38.6% | |
| Re-centre on 16 trials, no labels | 47.6% | 8/10, p = 0.020 |
| Warm-up of 4 trials | 39.4% | 7/10, p = 0.38 |
| Warm-up of 8 trials | 46.4% | 7/10, p = 0.042 |
| Warm-up of 16 trials | **52.1%** | **9/10, p = 0.003** |

The decoder can also keep learning during the day. In real use, a person
who gets the wrong word undoes it and tries again, so each word they keep
tells the decoder what they meant. `replay_day` in `reverse_bci/warmup.py`
replays a day in recording order: it decodes each trial first, then adds it
to the training set. After the 16-trial warm-up this lifts accuracy on the
same trials from 52.1% to **58.4%** (better for 8 of 10 people, p = 0.005).
It assumes every word is confirmed, which an undo makes possible but which
has not been tested with real users.

With a 16-trial warm-up (and no learning during use), what a person gets:

- **4-word selector, one attempt:** 52.6% correct, utility 2.02 bits per
  minute on average, above zero for 7 of 10 people. The selector check
  above, without a warm-up and scored on all trials, gave 0.16 bits per
  minute, above zero for 1 of 10. The minute spent on the warm-up is not
  counted in the rate.
- **Personal yes/no, one attempt:** right 72.7% of the time, and 4 of 10
  people reach our 80% bar. Without a warm-up it was 61%, and at most 3 of
  10 reached 80% even with repeated attempts.

The Riemannian model gains less (35.2% to 41.3%, p = 0.025), so the
filter-bank LDA is the one to use with the warm-up. For inner speech the
warm-up adds 1 to 2 points (24.4% to 26.3% with the LDA), learning during
use adds nothing (24.6%), and utility stays at zero: they fix day-to-day
drift, not a missing signal.

This is still mostly muscle signal (see above), so it can help people who
can still move their face or mouth a little, such as people with dysarthria
or early ALS. It is not yet a brain-only result.

### A phrase board a person can use, replayed on recorded days

`reverse_bci/speller/` puts the decoder, the confidence rule, the warm-up
and learning during use together into a phrase board with an undo (see
[SPELLER.md](SPELLER.md)). Replayed on every recorded day of all 10 people,
with a simulated user who undoes mistakes, the warm-up lifts single attempts
from 30.4% to 56.1% and choices from 40.5% to 64.1% for pronounced speech,
and cuts wrong phrases spoken aloud from 13 to 2. Right phrases per minute
rise from 0.16 to 0.38 (one per 2 minutes or better for 4 of 10 people,
against 2 of 10), which is not significant (p = 0.16): the recorded days hold
only about 24 attempts after the warm-up. For inner speech the board does not
work.

### Two electrodes by the mouth beat the whole EEG cap for spoken words

The dataset also has 8 electrodes around the eyes and mouth. For words said
aloud, the two by the mouth decode the word at **86.0%** on a new day
(lowest person 73%), against 39.2% for the 128 scalp electrodes, and the
phrase board on them gives **2.06 right phrases per minute** against 0.16,
with 9 of 10 people at one per 2 minutes or better. Removing what the face
electrodes explain leaves the EEG at 37.4%, and at 28.7% for slow rhythms far
from the face, so the scalp's spoken-speech signal is mostly, but perhaps not
only, muscle. For people who have lost their voice but can still move their
mouth, a face sensor is the most promising path this project has found (see
[MUSCLE.md](MUSCLE.md)). It has not been tested on mouthed or silent words.

A two-electrode setup is also practical: 8 calibration attempts per word on
each of two sittings (about 5 minutes) give 85.6%, and sampling at 200 Hz or
128 Hz, as on low-cost boards, loses nothing (86.4% and 85.2%). The phrase
board now runs live from any board that streams over Lab Streaming Layer
([FACE_SENSORS.md](FACE_SENSORS.md)).

### A second dataset: imagined sentences look decodable until time is controlled

On Chisco, 39 sentence categories imagined by 3 people (see
[CHISCO.md](CHISCO.md)), a random trial split gives 10.0% against 2.6%
chance. But a rule that uses no EEG at all, only when each trial was
recorded, gives 19.2%, and the decoder still gives 9.4% when each label is
moved onto the wrong trial. With whole runs or days held out the decoder is
at chance (3.0% and 2.5%). Sentence meaning is not readable from this EEG
with these models, and a random split would have said it was.

### Other people's data does not replace calibration

Training on the other nine people and aligning to the new user's own
unlabeled session gives 27.6%. Training on just **4 labeled attempts per
word from the user** gives 31.7%, and 8 per word gives 34.6%. A few minutes
of the user's own data is worth more than nine other people's.

## What we think would actually help next

- **Test two face electrodes with people who can move their mouth but have
  lost their voice**, with mouthed and silent words, as part of the live
  test.
- **Use the daily warm-up and learning during use by default** wherever the
  decoder runs across days, and test both online, with a real undo, where
  the warm-up happens just before use.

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
