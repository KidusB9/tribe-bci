# Spell anything with four words

The phrase board says 11 fixed phrases. Spelling mode lets a person write any
message with the same four spoken words:

- **Up, down and right** each pick one group of letters. Common letters sit in
  short paths, so most letters take one or two choices (a three-way Huffman
  code).
- **Left** goes back one step, or deletes the last letter.
- **Prediction:** the letters that fit the common words still possible are
  given shorter paths, and once a word is started the most likely word is
  offered as one choice, so "ple" becomes "please" in one step.
- **Speech:** each finished word is spoken aloud.

The code is in `reverse_bci/speller/spelling.py`.

## How fast it is on recorded data

The MiniRocket rows use the decoder described in [MINIROCKET.md](MINIROCKET.md)
(`--decoder minirocket`); the others use band power with LDA.

`python -m reverse_bci.speller.spell_replay --data /path/to/ds003626` replays
spelling for each of the 10 people. The decoder is trained on two recording
days and used on the third. A simulated person spells 10 everyday sentences,
such as "please call my daughter" and "can you open the window". Each attempt
is a real recorded attempt of the word they would say next, drawn at random
from the held-out day. Attempts are combined until the decoder is 90% sure,
and every mistake is undone with left. Each attempt takes 4.5 seconds.

| Setup | Correct characters per minute | Lowest person | Sentences finished within 10 minutes |
|:--|--:|--:|--:|
| 2 mouth electrodes, MiniRocket, word prediction, re-centred on the day | **8.3** | 4.7 | 100% |
| 2 mouth electrodes, MiniRocket, word prediction, as in the app | **7.3** | 1.1 | 94% |
| 2 mouth electrodes, word prediction, re-centred on the day | 5.0 | 0.8 | 87% |
| 2 mouth electrodes, letters only | 4.1 | 0.7 | 82% |
| 2 mouth electrodes, word prediction, decoder not re-centred | 3.5 | 0.1 | 72% |
| 128-channel EEG cap, word prediction, re-centred | 0.6 | 0.0 | 12% |

Five characters a minute is about one word a minute. That is slow next to
the phrase board, which says a whole phrase in about half a minute, but it
has no fixed vocabulary: a person can say a name, a question or a feeling the
board does not hold. The two modes work best together, the board for the
everyday and spelling for everything else.

"Re-centred on the day" means the decoder adjusts to each day's signal level
using that day's attempts without their labels, as a short unlabelled warm-up
does live. Without it, spelling is about a third slower.

Two of the ten people (lowest 0.8 and 1.8 characters per minute) finished
fewer than 70% of sentences: at their accuracy, mistakes and their
corrections take up most of the time. Their yes / no answers were still
right 94.6% and 100% of the time, so yes / no questions suit them better.

## Use it live

```bash
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz spell
```

Calibrate first, as in [FACE_SENSORS.md](FACE_SENSORS.md). The screen shows
the letters in each direction, and each finished word is spoken aloud.

## Remembering what the person has written

People who use spelling boards say many of the same things every day. With a history file, the board keeps each finished message and counts which word the person wrote after which. Before the first letter it offers the person's most frequent earlier message as one choice, and after each space it offers the word they most often write next.

[`reverse_bci/experiments/spelling_memory.py`](../reverse_bci/experiments/spelling_memory.py) simulates 20 days of 40 messages each, drawn from the 10 everyday sentences above, the first sentence most often (weights 1/rank). The board learns only from messages already finished that day. Results: [`results/spelling_memory.json`](../results/spelling_memory.json).

| Decoder accuracy per choice | Without memory | With memory | A message written for the first time that day |
|:--|--:|--:|--:|
| 100% | 9.5 characters per minute | **18.2** | 9.4 to 9.3 |
| 95%, about MiniRocket's | 8.4 | **15.9** | 8.4 to 8.1 |
| 85% | 6.0 | **11.5** | 5.8 to 5.9 |

Memory roughly doubles speed on a day like this and costs about 3% on messages the person has not written yet that day, because the extra choices take a little room from single letters.

How often real users repeat themselves is the assumption here; the live test should log it. In the app, the text written in one spell-mode session is saved as one message when the session ends:

```bash
python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 --mains 60 \
    --profile me.npz --history me-messages.json spell
```

## Limits

- Replayed attempts are drawn with replacement, because a recording day holds
  only about 12 attempts of each word.
- The word list is a short list of common English and care words, so names
  and rare words are spelled letter by letter.
- Spoken words only. Imagined words stay at chance, as everywhere else.
