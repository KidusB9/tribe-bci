# Phrase board: a speller a person can use

`reverse_bci/speller/` turns the 4-word decoder into a way to say things.
It is built for someone who can no longer speak but can still attempt or
imagine the words *up*, *down*, *right* and *left*.

## How it works

- **A small board of phrases.** Each screen offers up to three choices on
  *up*, *down* and *right*. *Left* always means back, or undo on the first
  screen. The default board has 11 phrases, such as "Yes", "No", "I am in
  pain", "Water" and "Please call my family", at most two choices deep. You
  can give your own board as a JSON file with `--board`.
- **It only acts when it is sure.** Attempts are added up until one
  direction reaches 90% confidence. After 6 attempts with no clear winner it
  says "not sure" and asks again, instead of guessing.
- **Undo is part of the design.** A wrong phrase can be taken back with
  *left*. A choice counts as kept only when the person moves on without
  undoing it.
- **A one-minute warm-up each day.** The person attempts 16 known words
  (4 of each) before use. The decoder re-centres on them and adds them to
  its training data, which recovers most of the accuracy lost between days
  (see [INNOVATION.md](INNOVATION.md)).
- **It keeps learning.** Every kept choice is added to that day's training
  data, and every day's warm-up and kept choices are saved to the person's
  profile for the next day.
- **It speaks.** The chosen phrase is spoken aloud if `pyttsx3` is installed,
  and printed either way.

## Try it on recorded EEG

No headset needed. This replays a real recorded day from the Nieto et al.
(2022) dataset, decoded by a model trained on that person's other days,
while a simulated user aims at a phrase:

```bash
python -m reverse_bci.speller.app replay --data /path/to/ds003626 \
    --subject 7 --day 2 --say "I am in pain"
```

## Use it with a headset

```bash
# Day 1 and 2: record labeled attempts (20 per word by default)
python -m reverse_bci.speller.app headset calibrate --headset muse --profile me.npz
# Every later day: warm-up of 16 attempts, then the phrase board
python -m reverse_bci.speller.app headset use --headset muse --profile me.npz --log today.csv
```

`--headset` accepts `muse`, `emotiv`, `simulated`, or `lsl` for any device
that streams over Lab Streaming Layer, such as a two-electrode EMG board
([FACE_SENSORS.md](FACE_SENSORS.md)). `headset ... check` tests the electrode
contact. `--log` writes every
attempt with its probabilities, so a session can be scored afterwards.
`--no-adapt` turns the warm-up and learning off, which is the comparison
condition of the [live test](LIVE_TEST.md).

Consumer headsets have far fewer channels than the 128-channel research
system that every number in this project comes from. Expect lower accuracy
until that is measured.

## How well it works on recorded data

`python -m reverse_bci.speller.replay --data /path/to/ds003626 --condition pronounced --jobs 4`
replays every recorded day of all 10 people (each day held out from training)
with a simulated user who aims at phrases and undoes mistakes. Attempts are
counted at 4.5 seconds each. Results are in `results/speller/`.

| Pronounced speech, 10 people | Fixed decoder | With daily warm-up |
|:--|--:|--:|
| Single attempts right (chance 25%) | 30.4% | **56.1%** |
| Choices right (after repeats until sure) | 40.5% | **64.1%** |
| Right phrases kept, all people together | 3 | 7 |
| Wrong phrases spoken aloud, all people together | 13 | **2** |
| Right phrases per minute (average) | 0.16 | 0.38 |
| People with at least one right phrase per 2 minutes | 2/10 | 4/10 (p = 0.16) |

What this shows:

- The warm-up makes the board far more trustworthy: wrong phrases spoken
  aloud fall from 13 to 2.
- The gain in phrases per minute is not significant. Each recorded day has
  only about 24 attempts left after the warm-up, so most simulated sessions
  end before a phrase is finished. Counting the warm-up's own minute, the
  rate is 0.13 phrases per minute. Learning from kept choices changed
  nothing here for the same reason: it had enough kept choices to learn from
  for only 4 people.
- Pronounced speech is mostly muscle signal (see INNOVATION.md), so this
  can help people who still have some face or mouth movement. For inner
  speech the board does not work: 0 of 10 people reach one right phrase per
  2 minutes.

Only a live test, with real days that are longer than the recorded ones, can
show whether it helps someone communicate.

## Two mouth electrodes instead of an EEG cap

`--sensors mouth` decodes from the two external electrodes nearest the mouth
instead of the 128 scalp electrodes. On the same replay, right phrases per
minute rise from 0.16 to 2.06, 9 of 10 people reach one right phrase per 2
minutes, and choices are right 89.0% of the time. See [MUSCLE.md](MUSCLE.md)
for who this could help and what is not yet shown. To run it live on two face
electrodes with any device that streams over Lab Streaming Layer, see
[FACE_SENSORS.md](FACE_SENSORS.md).
