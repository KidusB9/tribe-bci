# Brain or face muscle? Two sensors by the mouth beat 128 on the scalp

Pronounced speech was the one condition where this project found a clear
signal, and earlier checks showed most of it sits above 30 Hz, where face and
jaw muscles dominate scalp recordings. The dataset can now settle this
directly. Nieto et al. (2022) also recorded 8 external electrodes around the
eyes and mouth (EXG1 to EXG8). When people say the word aloud, power above
30 Hz rises most on EXG7 and EXG8 (about 13 and 34 times their inner-speech
level, median over people), so those two sit closest to the muscles used to
speak. EXG1 and EXG2 carry the same signal with opposite sign.

## What each set of sensors decodes

One attempt, 4 words, chance 25%, trained on two recording days and tested
on the third, 10 people (`python -m reverse_bci.experiments.muscle`):

| Sensors | Spoken aloud | Inner speech |
|:--|--:|--:|
| 128 scalp electrodes (EEG) | 39.2% | 24.9% |
| 8 face electrodes | **88.4%** | 28.2% |
| 2 electrodes by the mouth (EXG7, EXG8) | **86.0%** (73% to 98%) | 25.7% |
| EEG and face electrodes together | 74.3% | 27.3% |
| EEG minus what the face electrodes explain | 37.4% | 27.4% |
| The same, 1-30 Hz, half of the cap furthest from the face | 28.7% | 26.3% |

What this shows:

- **For spoken words, two electrodes by the mouth are more than twice as
  accurate as the whole 128-channel cap**, on a day the model never saw,
  for every one of the 10 people (lowest 73%, highest 98%).
- **Adding the EEG makes it worse** (88.4% to 74.3%) with this model: the
  128 scalp channels add mostly noise to the face signal.
- **Removing the face signal from the EEG leaves 37.4%** (above chance for 9
  of 10, p = 0.002). These 8 electrodes cannot see every muscle of the face
  and jaw, so this is not proof of brain signal. Keeping only slow rhythms on
  the half of the cap furthest from the face leaves 28.7% (7 of 10,
  p = 0.042): at most a weak brain signal.
- **Inner speech shows no clear signal from any sensor set.** The 8 face
  electrodes reach 28.2% (p = 0.032, 7 of 10), which does not survive
  correction for the number of tests here.

## The phrase board on two mouth electrodes

The same replay as in [SPELLER.md](SPELLER.md), every recorded day of all 10
people, with `--sensors mouth`:

| Spoken aloud, 10 people | 128 scalp electrodes | 2 mouth electrodes |
|:--|--:|--:|
| Single attempts right | 30.4% | **81.2%** |
| Choices right | 40.5% | **89.0%** |
| Right phrases kept, all people together | 3 | **44** |
| Wrong phrases spoken aloud, all people together | 13 | 6 |
| Right phrases per minute (average) | 0.16 | **2.06** |
| People with at least one right phrase per 2 minutes | 2/10 | **9/10** |

Those numbers use a fixed decoder trained on earlier days. With the 16-attempt
warm-up and learning from kept choices it reaches 2.51 right phrases per
minute (higher than fixed for 7 of 10, p = 0.027), but only if the warm-up
minute is not counted. On these short recorded days, counting that minute
makes the fixed decoder faster, so the warm-up is optional with mouth
electrodes. The one person below one phrase per 2 minutes had 16 attempts
recorded on their test day, too few to finish a phrase.

## What a two-electrode setup needs

`python -m reverse_bci.experiments.muscle --analyses practical`, spoken
words, EXG7 and EXG8, each day held out, 10 people:

| Setup | Accuracy | Lowest person |
|:--|--:|--:|
| All recorded attempts on two training days (about 10 per word per day) | 86.0% | 73.0% |
| 8 attempts per word on each of two training days | 85.6% | 71.6% |
| 4 attempts per word on each of two training days | 83.4% | 68.9% |
| 2 attempts per word on each of two training days | 79.2% | 60.4% |
| One training day only | 79.5% | 54.0% |
| Sampled at 200 Hz, as on low-cost boards | 86.4% | 73.0% |
| Sampled at 128 Hz | 85.2% | 75.0% |
| Best pair of the 7 distinct electrodes for each person, picked on training days | 83.3% | 57.0% |

What this shows:

- **Calibration can be short.** 8 attempts per word on each of two sittings,
  64 attempts or about 5 minutes in all, gives nearly the full accuracy.
- **Two sittings matter more than many attempts.** One training day gives
  79.5%, and its worst person drops to 54%.
- **Low-cost hardware is enough.** Sampling at 200 Hz or even 128 Hz loses
  nothing.
- **Picking electrodes for each person does not help.** Choosing the best
  pair from training days gives 83.3%, below always using EXG7 and EXG8.
  EXG7 and EXG8 were themselves chosen because they respond most when people
  speak aloud, which uses the condition of each trial but never which word
  was said.

## A yes / no answer from two mouth electrodes

Someone who can still move their mouth can answer a yes / no question with
two words instead of four. `python -m reverse_bci.experiments.muscle
--analyses yesno` scores every pair of the 4 words on EXG7 and EXG8, each
day held out, 10 people, chance 50% (full numbers in
`results/muscle/yes_no.json`):

| Spoken words | Right | Lowest person |
|:--|--:|--:|
| Each person's best pair, picked on training days only | 95.4% | 85.0% |
| "down" / "left" | 97.0% | 93.3% |
| "down" / "right" | 94.6% | 84.0% |
| "up" / "down" (the worst pair) | 90.8% | 74.0% |
| Any pair, imagined instead of spoken | 51% to 54% | 40% to 46% |

The board can also stay silent when it is unsure and let the person say the
word again. With "down" / "left" and a 90% confidence bar it answers 98.3%
of attempts and is right 97.7% of the time; with "up" / "down" it answers
89.4% and is right 94.2%. Which pair works best varies between people, so a
live setup should let each person try a few pairs on the first day. The best
single pair in the table was chosen after seeing every day, so the honest
figure is the first row, where each pair was picked on training days only.

## Starting without calibration

`python -m reverse_bci.experiments.transfer` asks how far other people's
recordings can replace a new person's calibration. Two mouth electrodes,
spoken words, a recording day held out, 10 people, chance 25% (full numbers
in `results/muscle/transfer.json`):

| Calibration from the new person | Their attempts only | Plus the other 9 people |
|:--|--:|--:|
| None | | 64.6% (lowest 41.7%) |
| 1 attempt per word on each of 2 days (8 in all) | 59.4% | **78.8%** (lowest 60.1%) |
| 2 per word per day | 83.3% | 82.9% |
| 4 per word per day | 86.7% | 85.0% |
| 8 per word per day (about 5 minutes) | **88.8%** (lowest 75.6%) | 86.7% |

- **A new person can start straight away.** With no calibration at all, the
  other people's recordings decode 64.6% of words, far above chance.
- **Eight attempts are enough to begin.** With one attempt per word on each
  of two days, adding the other people lifts accuracy from 59.4% to 78.8%,
  better for all 10 people (p = 0.001).
- **After that, a person's own attempts win.** From two attempts per word on,
  the other people's data no longer helps, so the live app should hand over
  to the person's own model as soon as it has them.
- **Re-centring each day helps.** Here every recording day is standardised
  on its own attempts, without labels. That raises accuracy with 8 attempts
  per word from 85.6% (see above) to 88.8%.
- Imagined speech stays at chance with or without other people's data.

## Who this could help, and what is not shown yet

Many people lose their voice but can still move their mouth and face: after
a laryngectomy or a tracheostomy, with dysarthria after a stroke, or early
in ALS. Two stick-on electrodes take minutes to place, cost a fraction of an
EEG cap, and here decode a word at 86% on a new day. That makes a face
sensor, not a brain sensor, the fastest route this project has found to
something that helps people.

What these recordings cannot show:

- **Everyone here spoke aloud with healthy muscles.** Mouthing words with no
  sound, or with weak or uncoordinated muscles, gives a smaller and different
  signal. It has to be tested with the people it is for.
- **Electrode positions were set by the original study**, so the best spots
  for a two-electrode setup are not known yet.
- **It does not help people who cannot move their face**, such as people in
  a locked-in state. For them a brain signal is still needed, and this
  project has not found one in inner speech.

The live-test plan ([LIVE_TEST.md](LIVE_TEST.md)) now records face
electrodes as a decoder of their own, not only as a muscle check.
