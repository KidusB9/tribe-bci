# Using the phrase board with two face electrodes

On recorded data, two electrodes by the mouth decode which of 4 spoken words
a person says at 86% on a new day, against 39% for a 128-channel EEG cap
(see [MUSCLE.md](MUSCLE.md)). This page explains how to run the phrase board
from two face electrodes on a live device.

This is a research prototype, not a medical device. It has been tested only
on recordings of healthy people speaking aloud, never live, and never with
mouthed or silent words.

## What you need

- **An amplifier with at least 2 channels, sampling at 200 Hz or more, that
  streams over Lab Streaming Layer (LSL).** Most low-cost biosignal boards
  can, through their own software: the OpenBCI GUI (Ganglion, Cyton),
  BITalino's OpenSignals, or BrainFlow. Use a battery-powered board, and do
  not connect it to a mains-powered computer charger while the electrodes
  are on the skin.
- **Skin electrodes:** two recording electrodes plus the reference and
  ground electrodes that your board's instructions describe.
- `pip install pylsl` on the computer that runs the board.

## Where to put the electrodes

The study behind these numbers did not publish the exact positions of its
two mouth electrodes, so the best spots are not known yet. A reasonable
start is one beside the lower lip and one under the chin, with the reference
and ground where your board's instructions say. Clean the skin first.

## Steps

1. **Start the stream.** Open your board's software and turn on its LSL
   output. Note which channel numbers carry the two face electrodes
   (counting from 0).
2. **Check the contact** (about 10 seconds):

   ```bash
   python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 check
   ```

   Use `--mains 50` where mains power is 50 Hz, such as in Europe, and the
   same value every day. A well-placed electrode shows at least 3 times more
   power when the mouth moves. The check says which channel to press on or
   move.
3. **Calibrate twice.** Each run records 8 cued attempts of each word (up,
   down, right, left), about 2.5 minutes:

   ```bash
   python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
       --profile me.npz calibrate --per-word 8
   ```

   The decoder needs two calibration runs. They can be on the same day if
   you take the electrodes off and put them back on in between, so the
   decoder learns how much a new placement changes the signal. On recorded
   data, 8 attempts per word on each of two sittings gave 85.6%, nearly the
   same as using every attempt, while a single sitting gave 79.5%.
4. **Use the phrase board:**

   ```bash
   python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
       --profile me.npz use --log today.csv
   ```

   Up, down and right choose, left goes back or undoes the last phrase. Each
   use starts with 16 cued attempts, which re-centre the decoder on today's
   electrode placement. On recorded data the face electrodes did well
   without them, so `--no-adapt` skips them; the [live test](LIVE_TEST.md)
   compares both.

Every attempt you keep is added to your profile, so the decoder improves with
use. To try the board without a device, replay a recorded day:

```bash
python -m reverse_bci.speller.app replay --data /path/to/ds003626 \
    --subject 4 --day 3 --sensors mouth --say "Please call my family"
```

## Stop if

the skin under an electrode gets red, itchy or sore, or the person asks to
stop.
