# Live test plan

Every number in this project is offline: recorded EEG replayed through the
decoder. People change how they attempt words when they see feedback, so the
only real proof is a live test. This plan says what to run, what to measure
and when to stop.

This is a research prototype, not a medical device. A test with patients
needs ethics approval (an IRB or equivalent), informed consent, and the
person's own clinical team. Start with healthy volunteers.

## Question

Does the phrase board, with the daily warm-up and learning during use, let a
person say more of what they mean per minute than the same board with a fixed
decoder, without saying more wrong things?

## Who

- **Stage 1:** 6 to 10 healthy adults, attempting the words aloud (pronounced)
  and then silently (inner speech).
- **Stage 2, only if stage 1 meets its bar:** people who have lost their voice
  but can still move their mouth (after a laryngectomy or a tracheostomy, with
  dysarthria, or early in ALS), with their clinicians. Test the face
  electrodes here first: on recorded data they are the most accurate decoder.

## Equipment

- A headset `reverse_bci.headsets` supports (Muse, Emotiv, or any device
  streaming over Lab Streaming Layer), or a research EEG system. Record the
  model and channel count, since every offline number comes from 128
  channels.
- A quiet room, a screen at eye level, and speakers for the spoken phrase.
- Two face electrodes by the mouth, recorded alongside the EEG. On recorded
  data they decode spoken words at 86% against 39% for 128 scalp electrodes
  (see [MUSCLE.md](MUSCLE.md)), so they are both a muscle check and a
  decoder of their own.

## Schedule for each person

| Day | What happens | Time |
|:--|:--|--:|
| 1 | Consent, fitting, `headset calibrate`: 20 cued attempts per word | 30 min |
| 2 | `headset calibrate` again, on a different day | 20 min |
| 3 to 6 | Two blocks of phrase tasks each day, one with the warm-up and learning, one with `--no-adapt`; the order alternates by day | 40 min |
| 7 | One block with the board driven by the 2 face electrodes alone, with spoken, then mouthed, then silent attempts | 30 min |

Each day's adaptive block starts with the 16-attempt warm-up (about a
minute), which is counted in the time.

## Tasks in each block

1. **Copy:** 8 phrases read out by the tester, in random order from the
   default board. Measures speed and errors when the target is known.
2. **Yes/no:** 10 questions with known answers ("Is it daytime?"). Measures
   the most basic channel.
3. **Free use:** 5 minutes in which the person says whatever they want. They
   tell the tester afterwards, by pointing to a printed board, what they
   meant each time. Measures real use.

Blocks last at most 15 minutes, with a break between blocks. The person can
stop at any time.

## What to measure

Run every block with `--log`, which writes each attempt and its
probabilities to a CSV file. From it and the tester's notes:

- **Right phrases per minute**, counting the warm-up's time. The main outcome.
- **Wrong phrases spoken aloud per block.** The safety outcome.
- **Single-attempt accuracy and choice accuracy**, to compare with the
  offline numbers in [SPELLER.md](SPELLER.md).
- **How often it says "not sure"**, and how many attempts a choice takes.
- **Setup time**, from putting on the headset to the first phrase.
- **The person's own rating** after each block, from 1 to 5: "How well could
  you say what you meant?"
- **EMG power during attempts**, and accuracy from the face electrodes alone.

## Analysis, decided before the test

- Compare the adaptive and fixed blocks within each person with a Wilcoxon
  signed-rank test across people, one-sided, on right phrases per minute.
- Report every person, including those who stop early.
- Report pronounced and inner speech separately; never pool them.
- Report the EMG link: does a person's accuracy rise with their EMG power?

## Bar for stage 2

Go to stage 2 only if, for pronounced or silent attempts:

- at least half the people reach one right phrase per 2 minutes with the
  adaptive board, and
- the adaptive board speaks no more wrong phrases than the fixed one.

If inner speech does not meet the bar, say so plainly and test stage 2 with
attempted speech only.

## Stop the test for a person if

- they ask to stop, show distress or fatigue, or the headset causes
  discomfort;
- two blocks in a row produce no right phrase.
