# When the setup is not perfect

At home, electrodes are put on by a carer, not a technician. On some days they sit a little further from the muscle, one of them comes loose, the room has mains hum, or the cable picks up noise. None of that is in the lab recordings. This page adds each problem to the held-out day only, with the training days left clean, and asks how much accuracy the two-electrode decoder loses and what wins it back.

Script: [`reverse_bci/experiments/robustness.py`](../reverse_bci/experiments/robustness.py). Results: [`results/robustness.json`](../results/robustness.json). Spoken words, 2 mouth electrodes, MiniRocket, 10 people, each recording day held out in turn. Chance is 25%.

## Results

Mean accuracy, with the lowest person in brackets.

| Problem on the test day | Plain | Per-trial scaling | Augmented training | Augmented, no noise |
|:--|:--|:--|:--|:--|
| None | 94.9% (75.0) | **94.9%** (79.0) | 89.2% (72.2) | 93.0% (78.0) |
| One electrode at half strength | 81.7% (50.0) | **94.9%** (79.0) | 89.2% (72.2) | 93.0% (78.0) |
| Both electrodes at twice the gain | 76.0% (46.0) | **94.9%** (79.0) | 89.2% (72.2) | 93.0% (78.0) |
| Mains hum as strong as the signal | 94.8% (75.0) | **94.5%** (79.0) | 89.3% (71.3) | 92.8% (77.8) |
| Broadband noise as strong as the signal | 41.6% (27.0) | 43.3% (25.0) | **82.4%** (53.7) | 45.5% (25.0) |
| One electrode reads nothing | 45.0% (25.0) | 39.2% (31.7) | 80.0% (57.5) | 83.6% (60.2) |

Switching to a decoder trained on the remaining electrode, once the contact check finds the dead one, gives **91.5%** (lowest 75.0%) in the last row.

## What this means

- **A weaker or stronger electrode no longer matters.** Dividing each electrode of each attempt by its own standard deviation keeps accuracy at 94.9% when one electrode is at half strength (81.7% without, p = .002) or the board has twice the gain (76.0% without, p = .004), and costs nothing on clean data. The live app now does this for the MiniRocket decoder.
- **Mains hum is handled** by the notch filter the live app already applies (`--mains 50` or `--mains 60`).
- **A dead electrode is handled by switching to the other one.** With the MiniRocket decoder, the app now listens for 2 seconds before each session. If an electrode reads less than 2% of its usual level, it says which one to check and decodes from the remaining electrode, which is still 91.5% accurate. `check` mode remains the way to find a weak electrode before starting.
- **Strong broadband noise needs training for it,** and that has a price. Training with added noise lifts a noisy day from 41.6% to 82.4% (p = .002), but costs 5.7 points on a clean day (p = .008), so it is not the default. Noise this strong usually means a loose cable or a poor ground, which the contact check should catch first.

## Limits

The damage is simulated. Real electrode shifts also change which muscle fibres an electrode picks up, not only how strongly, and real noise is rarely white. The live test should record a session with an electrode deliberately moved by a centimetre.
