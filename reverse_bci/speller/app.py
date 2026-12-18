"""Run the phrase speller in a terminal.

Two sources of EEG:

``replay``
    Plays back a recorded day from Nieto et al. (2022). A simulated person
    tries to say the phrase given with ``--say``; each attempt is a real
    recorded trial of the word they would choose. This shows exactly what a
    person would see, with the real decoder::

        python -m reverse_bci.speller.app replay --data /path/to/ds003626 \
            --subject 7 --day 3 --say "I am in pain"

``headset``
    Records from a headset supported by :mod:`reverse_bci.headsets`. A new
    user first records cued calibration days, which are saved to a profile
    file; each later day starts with a short warm-up::

        python -m reverse_bci.speller.app headset --headset muse \
            --profile me.npz calibrate --per-word 20
        python -m reverse_bci.speller.app headset --headset muse \
            --profile me.npz use

On every screen, attempt the word for the direction of your choice: up, down
or right picks an option, left goes back (or undoes the last phrase on the
first screen). The speller waits until it is confident, and says
"not sure, please try again" instead of guessing.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from reverse_bci.selector import EvidenceAccumulator
from reverse_bci.speller.board import BACK, DIRECTIONS, Board, default_board
from reverse_bci.speller.decoder import AdaptiveDecoder
from reverse_bci.speller.session import SpellerSession

WORDS = ("UP", "DOWN", "RIGHT", "LEFT")


# ---------------------------------------------------------------- screen

def render(session: SpellerSession, note: str = "") -> str:
    o = session.options()
    said = " / ".join(session.spoken[-3:]) or "-"
    lines = [
        "",
        f"   Said so far: {said}",
        "",
        f"{'':18}UP: {o.get('up', '')}",
        f"   LEFT: {o['left']:<24}RIGHT: {o.get('right', '')}",
        f"{'':18}DOWN: {o.get('down', '')}",
        "",
    ]
    if note:
        lines.append(f"   {note}")
    return "\n".join(lines)


def speak(text: str) -> None:
    """Say a phrase out loud when a text-to-speech engine is installed."""
    try:
        import pyttsx3  # optional
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass


# ---------------------------------------------------------------- core loop

def run_speller(next_features: Callable[[SpellerSession], Optional[np.ndarray]],
                decoder: AdaptiveDecoder, board: Board, *, threshold=0.9, max_attempts=6,
                learn=True, show=print, on_phrase=speak, stop: Callable[[SpellerSession], bool] = None,
                on_confirmed: Callable[[np.ndarray, int], None] = None,
                log: Callable[[dict], None] = None) -> SpellerSession:
    """The speller loop shared by every source.

    ``next_features(session)`` records one attempt and returns its feature
    vector, or ``None`` to stop.
    """
    session = SpellerSession(board)
    acc = EvidenceAccumulator(4, threshold, max_attempts, "abstain")
    feats: dict[int, np.ndarray] = {}
    pending: list[int] = []
    show(render(session, "Attempt the word for your choice."))
    while not (stop and stop(session)):
        f = next_features(session)
        if f is None:
            break
        k = len(feats)
        feats[k] = f
        p = decoder.predict_proba(f)
        if getattr(decoder, "adapt", True):
            decoder.observe(f)
        pending.append(k)
        choice = acc.update(p)
        if log:
            log({"time": time.time(), "screen": session.node.label, "attempt": k,
                 "proba": " ".join(f"{x:.3f}" for x in p),
                 "choice": "" if choice is None else DIRECTIONS[choice],
                 "said": " / ".join(session.spoken)})
        if choice is None:
            if acc.attempts >= max_attempts:
                acc.reset()
                pending = []
                show(render(session, "Not sure. Please try again."))
            else:
                lead = int(np.argmax(acc.posterior))
                show(render(session, f"Leaning {DIRECTIONS[lead]} ({acc.posterior[lead]:.0%}). "
                                     "Please try again."))
            continue
        acc.reset()
        ev = session.select(choice, pending)
        pending = []
        for trials, label in ev.confirmed:
            for t in trials:
                if learn:
                    decoder.learn(feats[t], label)
                if on_confirmed:
                    on_confirmed(feats[t], label)
        note = {"moved": f"Opened {session.node.label}.", "back": "Went back.",
                "nothing": "Nothing to undo.",
                "spoke": f'Said: "{ev.phrase}"', "undid": f'Took back: "{ev.phrase}"'}[ev.kind]
        show(render(session, note))
        if ev.kind == "spoke" and on_phrase:
            on_phrase(ev.phrase)
    return session


# ---------------------------------------------------------------- replay source

def run_replay(a) -> SpellerSession:
    from reverse_bci.experiments.usefulness import _load, filterbank_logvar
    X, y, ses, sfreq, _ = _load(a.data, a.subject, a.condition)
    F = filterbank_logvar(X, sfreq)
    days = np.unique(ses)
    today = days[a.day - 1]
    board = Board.from_json(a.board) if a.board else default_board()
    target = board.find(a.say)
    dec = AdaptiveDecoder().fit(F[ses != today], y[ses != today], ses[ses != today])
    dec.start_day()
    day = np.flatnonzero(ses == today)
    for i in day[:a.warm_up]:
        dec.learn(F[i], y[i], seen=False)
    print(f"Warm-up: {a.warm_up} cued attempts recorded at the start of the day.")
    queues = {c: deque(i for i in day[a.warm_up:] if y[i] == c) for c in range(4)}
    state = {"wrong": False}

    def next_features(session):
        d = session.next_direction_toward(target, state["wrong"])
        if not queues[d]:
            print("No more recorded attempts for this day.")
            return None
        print(f"   (the person attempts {WORDS[d]})")
        if a.delay:
            time.sleep(a.delay)
        return F[queues[d].popleft()]

    def on_phrase(phrase):
        state["wrong"] = phrase != target.label

    def stop(session):
        return target.label in session.spoken and not state["wrong"]

    return run_speller(next_features, dec, board, on_phrase=on_phrase, stop=stop,
                       threshold=a.threshold, max_attempts=a.max_attempts)


# ---------------------------------------------------------------- headset source

class Recorder:
    """Collect a headset's stream and cut epochs after a cue."""

    def __init__(self, headset, seconds=30.0):
        self.headset = headset
        info = headset.get_info()
        self.sfreq = info.sfreq
        self.buf = deque(maxlen=int(seconds * self.sfreq))
        headset.on_data(self._on_data)

    def _on_data(self, chunk):
        for col in np.asarray(chunk).T:
            self.buf.append(col)

    def epoch(self, start=0.5, stop=3.5) -> np.ndarray:
        self.buf.clear()
        time.sleep(stop + 0.1)
        data = np.array(self.buf).T
        a, b = int(start * self.sfreq), int(stop * self.sfreq)
        return data[:, a:b]


def _features(rec: Recorder, epoch: np.ndarray) -> np.ndarray:
    from reverse_bci.experiments.usefulness import filterbank_logvar
    bands = [b for b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60), (60, 100)] if b[0] < rec.sfreq / 2 - 1]
    return filterbank_logvar(epoch[None], rec.sfreq, bands)[0]


def _cued(rec, word_index, prompt=print):
    prompt(f"\n   Get ready... then attempt: {WORDS[word_index]}")
    time.sleep(1.5)
    prompt("   Now")
    return _features(rec, rec.epoch())


def _load_profile(path):
    if not Path(path).exists():
        return np.zeros((0, 0)), np.zeros(0, int), np.zeros(0, int)
    d = np.load(path)
    return d["F"], d["y"], d["day"]


def _save_profile(path, F, y, day):
    np.savez(path, F=np.asarray(F), y=np.asarray(y), day=np.asarray(day))


def _csv_logger(path):
    import csv
    new = not Path(path).exists()
    fh = open(path, "a", newline="")
    fields = ["time", "screen", "attempt", "proba", "choice", "said"]
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()

    def log(row):
        w.writerow(row)
        fh.flush()
    return log


def run_headset(a):
    from reverse_bci.headsets import EmotivHeadset, MuseHeadset, SimulatedHeadset
    kinds = {"muse": MuseHeadset, "emotiv": EmotivHeadset, "simulated": SimulatedHeadset}
    if a.headset not in kinds:
        raise SystemExit(f"Unknown headset '{a.headset}'. Choose from: {', '.join(kinds)}.")
    headset = kinds[a.headset]()
    if not headset.connect():
        raise SystemExit(f"Could not connect to the {a.headset} headset.")
    rec = Recorder(headset)
    headset.start_streaming()
    F, y, day = _load_profile(a.profile)
    today = int(day.max()) + 1 if len(day) else 1
    new_F, new_y = [], []
    try:
        if a.mode == "calibrate":
            order = np.random.default_rng().permutation(np.repeat(np.arange(4), a.per_word))
            for k in order:
                new_F.append(_cued(rec, int(k)))
                new_y.append(int(k))
            print(f"Recorded {len(order)} attempts for day {today}.")
            return
        if len(np.unique(day)) < 2:
            raise SystemExit("Record at least two calibration days first (calibrate, on different days).")
        dec = AdaptiveDecoder().fit(F, y, day)
        dec.start_day(adapt=not a.no_adapt)
        if a.no_adapt:
            print("Fixed decoder: no warm-up and no learning today.")
        else:
            print(f"Warm-up: {a.warm_up} cued attempts.")
        for k in ([] if a.no_adapt else np.random.default_rng().permutation(np.arange(a.warm_up) % 4)):
            f = _cued(rec, int(k))
            dec.learn(f, int(k), seen=False)
            new_F.append(f)
            new_y.append(int(k))

        def next_features(session):
            input("\n   Press Enter, then attempt your word (Ctrl+C to stop). ")
            return _features(rec, rec.epoch())

        def keep(f, label):
            new_F.append(f)
            new_y.append(int(label))

        logger = _csv_logger(a.log) if a.log else None
        run_speller(next_features, dec, Board.from_json(a.board) if a.board else default_board(),
                    threshold=a.threshold, max_attempts=a.max_attempts, on_confirmed=keep,
                    learn=not a.no_adapt, log=logger)
    except KeyboardInterrupt:
        pass
    finally:
        headset.stop_streaming()
        headset.disconnect()
        if new_F:
            F2 = np.concatenate([F, np.array(new_F)]) if len(F) else np.array(new_F)
            _save_profile(a.profile, F2, np.concatenate([y, new_y]).astype(int),
                          np.concatenate([day, [today] * len(new_y)]).astype(int))
            print(f"Saved {len(new_y)} labeled attempts to {a.profile}.")


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    p = argparse.ArgumentParser(description="Four-direction phrase speller")
    p.add_argument("--board", default=None, help="JSON phrase board")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--max-attempts", type=int, default=6)
    p.add_argument("--warm-up", type=int, default=16)
    sub = p.add_subparsers(dest="source", required=True)
    r = sub.add_parser("replay", help="replay a recorded day with a simulated person")
    r.add_argument("--data", required=True)
    r.add_argument("--subject", type=int, default=1)
    r.add_argument("--day", type=int, default=3, help="which recorded day (1-3) to replay")
    r.add_argument("--condition", default="pronounced", choices=["pronounced", "inner_speech"])
    r.add_argument("--say", default="Yes", help="the phrase the simulated person wants to say")
    r.add_argument("--delay", type=float, default=0.0, help="seconds to pause per attempt")
    h = sub.add_parser("headset", help="use a real headset")
    h.add_argument("--headset", default="simulated", choices=["muse", "emotiv", "simulated"])
    h.add_argument("--profile", required=True, help="file that keeps this person's labeled days")
    h.add_argument("mode", choices=["calibrate", "use"])
    h.add_argument("--per-word", type=int, default=20)
    h.add_argument("--no-adapt", action="store_true",
                   help="use the decoder from earlier days only (the comparison condition of a test)")
    h.add_argument("--log", default=None, help="CSV file to append every attempt to")
    a = p.parse_args()
    if a.source == "replay":
        s = run_replay(a)
        print("\nResult:", " / ".join(s.spoken) or "nothing said")
    else:
        run_headset(a)


if __name__ == "__main__":
    main()
