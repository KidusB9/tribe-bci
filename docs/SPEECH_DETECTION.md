# Knowing when someone is trying to speak

Every other result in this repository waits for a cue: the screen says "now", and the decoder reads the next three seconds. A person using the system at home will not have a cue. The software has to notice by itself that they have started to mouth a word, and it has to stay quiet the rest of the time, or it will type words out of idle moments.

This page tests whether the two mouth electrodes can do that.

## What was tested

ds003626 has no long stretches of free rest, but it has about 20 minutes per person of the next best thing: inner-speech and visualized trials, in which the person looks at the same screen, thinks of one of the four words and keeps the mouth still. That is a hard kind of "not speaking" for a detector, because the person is attending and preparing a word, only not moving. Spoken trials are the other class.

For each person, each recording day is held out in turn:

1. Both kinds of trial are cut into 1-second windows every 0.25 s over the action interval (9 windows per trial).
2. A detector is trained on the windows from the other two days. MiniRocket with ridge is compared with a plain baseline: log power from 30 to 100 Hz on each electrode, with LDA.
3. On the held-out day, the detector fires when two windows in a row reach a probability of 0.8. We count how many spoken attempts it catches, how soon, and how often it fires during the silent trials.
4. A gated decoder then answers one of five things, one of the four words or "no speech", by asking the word decoder only when the detector fires.
5. Control: the same pipeline, with the speaking and silent labels shuffled within each training day.

Script: [`reverse_bci/experiments/speech_detect.py`](../reverse_bci/experiments/speech_detect.py). Results: [`results/speech_detect.json`](../results/speech_detect.json).

## Results

| Detector | Spoken attempts caught | Lowest person | False triggers per minute of silence | Worst person |
|:--|:--|:--|:--|:--|
| MiniRocket | **99.8%** | 99.0% | **0.21**, about one every 5 minutes | 0.60 |
| Muscle band power | 86.3% | 0.0% | 0.31 | 0.79 |
| MiniRocket, labels shuffled | 27.6% | 18.3% | 4.67 | 5.50 |

- **Fast:** MiniRocket fires 1.25 s after the person starts to speak for every person, which is the earliest the two-window rule allows.
- **Gated five-way decoding** (four words or "no speech") is right on **98.1%** of all held-out trials, lowest person 94.6%, against 80.0% for always answering "no speech" (Wilcoxon p = .001, 10 of 10 people above it).
- **Band power is not enough.** It works for most people but misses every spoken attempt for one person (sub-05) on the held-out days, because that person's overall muscle level shifts between days. MiniRocket reads the shape of the signal over time and does not depend on its level.
- **The control behaves as it should.** With shuffled labels the detector catches about as many spoken attempts as it fires on silent ones, so the result does not come from a leak in the pipeline.

## What this means

A self-paced mode looks feasible: the person mouths a word whenever they want, the detector notices within about a second and a quarter, and the decoder then reads the word. At one false trigger every five minutes, a confirmation step (the phrase board already asks for confirmation before it speaks) would catch the rare false start.

## Limits

- Spoken and silent trials come from different runs of the same day in this dataset. Holding out whole days rules out memorising a session, and the shuffled control rules out leakage in the pipeline, but the detector could still pick up something about the run. Only a live test with free rest can confirm the false-trigger rate.
- "Not speaking" here means sitting still and thinking of a word. Swallowing, chewing, coughing, smiling and talking to someone else were not in the data, and will cause more false triggers in daily life. The live test should record each of them.
- The test used healthy speakers saying words aloud. Mouthed words without voice are weaker at the skin and may be harder to detect.

## Next data to test on

The most relevant open dataset found for the silent-speech gap is the EMG recordings from Gaddy and Klein (2020), [Zenodo record 4064409](https://zenodo.org/records/4064409), licensed CC BY 4.0: 8 facial electrodes during both silent (mouthed) and voiced sentences from one speaker, about 3.9 GB. It has sentences rather than four words, so it needs its own test design. A 2025 study of a larger silent-articulation set (arXiv 2502.05762) also releases data from one healthy speaker, but the paper does not state its licence, so it is not used here.

## How much sitting still does it need?

The results above train on about 160 silent trials per training day. A person calibrating at home records far fewer still periods, so [`speech_detect.py --analysis calibration`](../reverse_bci/experiments/speech_detect.py) keeps every spoken attempt but only a few silent trials per training day, and [`speech_detect_fixes.py`](../reverse_bci/experiments/speech_detect_fixes.py) tests two fixes. Results: [calibration](../results/speech_detect_calibration.json), [fixes](../results/speech_detect_fixes.json).

| Still periods per calibration day (3 s each) | Spoken attempts caught | False starts per minute of silence | Worst person |
|:--|--:|--:|--:|
| All silent trials, about 160 | 99.9% | 0.22 | 0.55 |
| 10 | 100% | 1.03 | 2.75 |
| 10, balanced, stricter trigger | 100% | 0.56 | 1.33 |
| 20, balanced | 100% | 0.69 | 1.67 |
| **20, balanced, stricter trigger** | **99.9%** | **0.38** | **0.88** |
| None: a detector trained on the other nine people | 100% | 1.68 | 10.67 |

- **Too little still recording makes the detector jumpy.** With 10 still periods a day, it fires about once a minute while the person sits still, five times as often as with all the silent trials.
- **Two fixes together recover most of it.** "Balanced" repeats the still windows so they weigh as much as the word attempts in training. "Stricter" fires only after three windows in a row at p ≥ 0.95 instead of two at 0.8, which adds a quarter of a second. With 20 still periods a day, one minute of recording, false starts fall to 0.38 a minute, about one every 2.6 minutes, and 99.9% of attempts are still caught, about 1.5 s after the person starts.
- **Other people's recordings are not enough on their own.** A detector trained only on the other nine people catches every attempt, but fires 1.7 times a minute on average and 10.7 times a minute for one person.

The live app uses the best setting: 20 still periods per calibration day (`--still 20`), balanced training and the stricter trigger.

## Using it

Calibration now also records 20 short periods of sitting still, one minute in all (change with `--still`). With at least one such calibration day in the profile, the phrase board can run without pressing Enter:

```bash
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz --self-paced use
```

The board then waits, and starts reading when the person begins to mouth a word. `--self-paced` works the same way in `yesno` and `spell` modes, so no mode needs a key press. The attempt is cut to start at the estimated onset (1.5 s before the detector fires) and last 3 seconds, like a cued attempt. The phrase board's usual confirmation before speaking still applies. How well the onset estimate lines up with a cued attempt is one of the things the live test should check.
