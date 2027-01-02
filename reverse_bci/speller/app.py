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

    With two face electrodes on any board that streams over Lab Streaming
    Layer (see docs/FACE_SENSORS.md), check the contact first::

        python -m reverse_bci.speller.app headset --headset lsl --channels 0 1 \
            --mains 60 check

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
from collections.abc import Callable
from pathlib import Path

import numpy as np

from reverse_bci.selector import EvidenceAccumulator
from reverse_bci.speller.board import DIRECTIONS, Board, default_board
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

def run_speller(next_features: Callable[[SpellerSession], np.ndarray | None],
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
    from reverse_bci.experiments.muscle import load_sensors
    from reverse_bci.experiments.usefulness import filterbank_logvar
    X, y, ses, sfreq, _ = load_sensors(a.data, a.subject, a.condition, a.sensors)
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

    def recent(self, seconds: float) -> np.ndarray:
        """The last `seconds` of the stream, without waiting or clearing."""
        n = int(seconds * self.sfreq)
        data = np.array(self.buf).T
        return data[:, -n:] if data.size else data


def wait_for_speech(rec, detector, *, sleep=time.sleep, timeout_s=None, epoch_s=3.0) -> np.ndarray | None:
    """Watch the stream until the person starts to speak, then return that attempt.

    The detector fires about 1.5 s after speech starts, so the epoch is cut
    to start at the estimated onset and last `epoch_s` seconds, like a cued
    attempt. Returns None after `timeout_s` seconds with no speech.
    """
    from .detector import STEP_S
    tracker, waited = detector.tracker(), 0.0
    while timeout_s is None or waited < timeout_s:
        sleep(STEP_S)
        waited += STEP_S
        w = rec.recent(1.0)
        if w.size == 0 or w.shape[-1] < int(0.5 * rec.sfreq):
            continue
        if tracker.step(detector.proba(remove_mains(w, rec.sfreq, getattr(rec, "mains", None)))):
            sleep(max(0.0, epoch_s - detector.delay_s))
            return rec.recent(epoch_s)
    return None


def flat_channels(live: np.ndarray, calibration: np.ndarray, ratio: float = 0.02) -> list[int]:
    """Electrodes whose live signal is far flatter than in calibration.

    A loose or unplugged electrode reads almost nothing. On held-out days of
    ds003626, a decoder trained on the one electrode left still reads 91.5%
    of spoken words, against 45% when the flat electrode is kept
    (docs/ROBUSTNESS.md). live: (channels, samples); calibration: (trials,
    channels, samples).
    """
    live = np.asarray(live, dtype=np.float64)
    cal = np.asarray(calibration, dtype=np.float64)
    if live.size == 0 or cal.size == 0:
        return []
    now = (live - live.mean(-1, keepdims=True)).std(-1)
    usual = np.median((cal - cal.mean(-1, keepdims=True)).std(-1), axis=0)
    return [int(c) for c in np.flatnonzero(now < ratio * usual)]


def remove_mains(x: np.ndarray, sfreq: float, mains: float | None) -> np.ndarray:
    """Notch out mains hum and its harmonics below the Nyquist frequency."""
    if not mains:
        return x
    from scipy.signal import filtfilt, iirnotch
    f = mains
    while f < sfreq / 2 - 1:
        b, a = iirnotch(f, 30.0, fs=sfreq)
        x = filtfilt(b, a, x, axis=-1)
        f += mains
    return x


def features(epoch: np.ndarray, sfreq: float, mains: float | None = None) -> np.ndarray:
    """Filter-bank log power of one epoch (channels, samples), as used in training."""
    from reverse_bci.experiments.usefulness import filterbank_logvar
    bands = [b for b in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 60), (60, 100)] if b[0] < sfreq / 2 - 1]
    return filterbank_logvar(remove_mains(epoch, sfreq, mains)[None], sfreq, bands)[0]


def fixed_length(epoch: np.ndarray, n: int) -> np.ndarray:
    """Crop or edge-pad an epoch (channels, samples) to ``n`` samples."""
    epoch = np.asarray(epoch, float)
    if epoch.shape[-1] >= n:
        return epoch[..., :n]
    return np.pad(epoch, [(0, 0)] * (epoch.ndim - 1) + [(0, n - epoch.shape[-1])], mode="edge")


class Featurizer:
    """Turns raw attempts into the features a decoder reads.

    ``filterbank`` is band power per electrode, read with shrinkage LDA.
    ``minirocket`` is MiniRocket kernels fitted on the person's own recorded
    attempts (signals only), read with a ridge classifier; it needs the raw
    attempts that profiles keep from this version on. Each attempt is scaled
    per electrode first, so a weaker or stronger electrode does not matter.
    """

    def __init__(self, kind: str, sfreq: float, mains: float | None = None):
        if kind not in ("filterbank", "minirocket"):
            raise ValueError(f"unknown decoder {kind!r}")
        self.kind, self.sfreq, self.mains = kind, float(sfreq), mains
        self.n = int(3.5 * sfreq) - int(0.5 * sfreq)
        self.rocket = None
        #: electrodes to read, or None for all; set when one has gone flat
        self.channels = None

    @property
    def factory(self):
        from .decoder import _lda
        from .rocket import ridge_proba
        return ridge_proba if self.kind == "minirocket" else _lda

    def _clean(self, X):
        X = [np.asarray(x) if self.channels is None else np.asarray(x)[self.channels] for x in X]
        return np.stack([remove_mains(fixed_length(x, self.n), self.sfreq, self.mains) for x in X])

    def _scaled(self, X):
        from .rocket import per_trial_scale
        return per_trial_scale(self._clean(X))

    def fit(self, X) -> "Featurizer":
        if self.kind == "minirocket":
            from .rocket import RocketFeatures
            if len(X) == 0:
                raise SystemExit("This profile keeps no raw attempts, which MiniRocket needs. "
                                 "Record calibration days again, or use --decoder filterbank.")
            self.rocket = RocketFeatures(self.sfreq).fit(self._scaled(X))
        return self

    def many(self, X) -> np.ndarray:
        if self.kind == "minirocket":
            return self.rocket.transform(self._scaled(X))
        return np.array([features(fixed_length(x, self.n), self.sfreq, self.mains) for x in X])

    def __call__(self, epoch) -> np.ndarray:
        return self.many(np.asarray(epoch)[None])[0]


def _features(rec: Recorder, epoch: np.ndarray) -> np.ndarray:
    return features(epoch, rec.sfreq, getattr(rec, "mains", None))


def _cued_epoch(rec, word_index, prompt=print):
    prompt(f"\n   Get ready... then attempt: {WORDS[word_index]}")
    time.sleep(1.5)
    prompt("   Now")
    return rec.epoch()


def _cued(rec, word_index, prompt=print):
    return _features(rec, _cued_epoch(rec, word_index, prompt))


def _load_still(path) -> np.ndarray:
    """Recordings of sitting still, used by the self-paced speech detector."""
    if path is None or not Path(path).exists():
        return np.zeros((0, 0, 0))
    d = np.load(path)
    return d["S"] if "S" in d.files else np.zeros((0, 0, 0))


def _load_profile(path):
    """Features, labels, days and raw attempts (empty for profiles made before raw attempts were kept)."""
    if not Path(path).exists():
        return np.zeros((0, 0)), np.zeros(0, int), np.zeros(0, int), np.zeros((0, 0, 0))
    d = np.load(path)
    X = d["X"] if "X" in d.files else np.zeros((0, 0, 0))
    return d["F"], d["y"], d["day"], X


def _save_profile(path, F, y, day, X=None, S=None):
    extra = {} if X is None or len(X) == 0 else {"X": np.asarray(X, np.float32)}
    if S is not None and len(S):
        extra["S"] = np.asarray(S, np.float32)
    np.savez(path, F=np.asarray(F), y=np.asarray(y), day=np.asarray(day), **extra)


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


def contact_check(rest: np.ndarray, active: np.ndarray, sfreq: float,
                  mains: float | None = None) -> list[str]:
    """Compare 20-100 Hz power at rest and while moving the mouth, per channel.

    Returns one line per channel. Face electrodes that sit well show at least
    3 times more power while the mouth moves; a flat or unchanged channel
    usually has a loose electrode or sits too far from the muscle.
    """
    from reverse_bci.experiments.usefulness import bandpass
    hi = min(100, sfreq / 2 - 1)
    r = bandpass(remove_mains(rest, sfreq, mains), 20, hi, sfreq).std(-1)
    m = bandpass(remove_mains(active, sfreq, mains), 20, hi, sfreq).std(-1)
    lines = []
    for i, (a, b) in enumerate(zip(r, m)):
        if a <= 0 or not np.isfinite(a):
            verdict = "no signal: check the cable and the electrode"
        else:
            ratio = (b / a) ** 2
            verdict = (f"good, {ratio:.0f} times more power when moving" if ratio >= 3 else
                       f"weak, only {ratio:.1f} times more power when moving: "
                       "press the electrode on or move it closer to the mouth")
        lines.append(f"   channel {i + 1}: {verdict}")
    return lines


def _open_headset(a):
    from reverse_bci.headsets import EmotivHeadset, MuseHeadset, SimulatedHeadset
    from reverse_bci.headsets.lsl import LSLHeadset
    if a.headset == "lsl":
        return LSLHeadset(stream_type=a.lsl_type, name=a.lsl_name, channels=a.channels)
    kinds = {"muse": MuseHeadset, "emotiv": EmotivHeadset, "simulated": SimulatedHeadset}
    if a.headset not in kinds:
        raise SystemExit(f"Unknown headset '{a.headset}'. Choose from: lsl, {', '.join(kinds)}.")
    return kinds[a.headset]()


def run_headset(a):
    headset = _open_headset(a)
    if not headset.connect():
        raise SystemExit(f"Could not connect to the {a.headset} device.")
    rec = Recorder(headset)
    rec.mains = a.mains
    headset.start_streaming()
    if a.mode == "check":
        try:
            input("\n   Relax your face and stay still, then press Enter.")
            rest = rec.epoch(0.5, 4.5)
            input("   Now say 'ah-ee-oo' over and over, then press Enter and keep going.")
            active = rec.epoch(0.5, 4.5)
            print("\n".join(contact_check(rest, active, rec.sfreq, a.mains)))
        finally:
            headset.stop_streaming()
            headset.disconnect()
        return
    F, y, day, X = _load_profile(a.profile)
    today = int(day.max()) + 1 if len(day) else 1
    new_F, new_y, new_X, new_S = [], [], [], []
    S = _load_still(a.profile)
    feat = None
    n_epoch = int(3.5 * rec.sfreq) - int(0.5 * rec.sfreq)

    def record(epoch, label):
        new_X.append(fixed_length(epoch, int(3.5 * rec.sfreq) - int(0.5 * rec.sfreq)))
        new_F.append(_features(rec, new_X[-1]))
        new_y.append(int(label))
    try:
        if a.mode == "calibrate":
            order = np.random.default_rng().permutation(
                np.r_[np.repeat(np.arange(4), a.per_word), -np.ones(a.still, int)])
            for k in order:
                if k < 0:
                    print("\n   Keep your face relaxed and still, breathe normally.")
                    time.sleep(1.5)
                    new_S.append(fixed_length(rec.epoch(), n_epoch))
                else:
                    record(_cued_epoch(rec, int(k)), k)
            print(f"Recorded {len(order) - a.still} attempts and {a.still} still periods for day {today}.")
            return
        if len(np.unique(day)) < 2:
            raise SystemExit("Record at least two calibration days first (calibrate, on different days).")
        feat = Featurizer(a.decoder, rec.sfreq, a.mains)
        if a.decoder == "minirocket":
            if len(X) != len(y):
                raise SystemExit("Some calibration in this profile was saved without raw attempts, "
                                 "which MiniRocket needs. Record two calibration days again, "
                                 "or use --decoder filterbank.")
            flat = flat_channels(rec.epoch(0.0, 2.0), X)
            if flat and len(flat) < X.shape[1]:
                feat.channels = [c for c in range(X.shape[1]) if c not in flat]
                print(f"Channel {', '.join(str(c + 1) for c in flat)} reads almost nothing: "
                      f"check that electrode. Using channel {', '.join(str(c + 1) for c in feat.channels)} "
                      "alone for now.")
            elif flat:
                raise SystemExit("No electrode is reading a signal. Run check mode and look at the cables.")
            feat.fit(X)
            F = feat.many(X)
        detector = None
        if a.self_paced:
            if len(S) == 0 or len(X) != len(y):
                raise SystemExit("Self-paced use needs still periods and raw attempts in the profile. "
                                 "Record a calibration day with this version first.")
            from .detector import SpeechDetector
            detector = SpeechDetector(rec.sfreq).fit(feat._clean(X), feat._clean(S))
            detector.channels = feat.channels
            print("Self-paced: attempt a word whenever you are ready.")

        def attempt(prompt):
            """One attempt: after Enter, or when the person starts to speak."""
            if detector is None:
                input(prompt)
                return rec.epoch()
            rec.buf.clear()
            return fixed_length(wait_for_speech(rec, detector), n_epoch)

        if a.mode == "yesno":
            run_yes_no_mode(a, rec, F, y, day, feat, attempt)
            return
        if a.mode == "spell":
            run_spell_mode(a, rec, F, y, day, feat, attempt)
            return
        dec = AdaptiveDecoder(factory=feat.factory).fit(F, y, day)
        dec.start_day(adapt=not a.no_adapt)
        warm = 0 if a.no_adapt or a.decoder == "minirocket" else a.warm_up
        if a.no_adapt:
            print("Fixed decoder: no warm-up and no learning today.")
        elif warm:
            print(f"Warm-up: {warm} cued attempts.")
        for k in np.random.default_rng().permutation(np.arange(warm) % 4):
            e = _cued_epoch(rec, int(k))
            record(e, k)
            dec.learn(feat(e), int(k), seen=False)
        last = {}

        def next_features(session):
            last["epoch"] = attempt("\n   Press Enter, then attempt your word (Ctrl+C to stop). ")
            return feat(last["epoch"])

        def keep(f, label):
            record(last["epoch"], label)

        logger = _csv_logger(a.log) if a.log else None
        run_speller(next_features, dec, Board.from_json(a.board) if a.board else default_board(),
                    threshold=a.threshold, max_attempts=a.max_attempts, on_confirmed=keep,
                    learn=not a.no_adapt and a.decoder != "minirocket", log=logger)
    except KeyboardInterrupt:
        pass
    finally:
        headset.stop_streaming()
        headset.disconnect()
        if new_S and not new_y:
            d = np.load(a.profile) if a.profile and Path(a.profile).exists() else None
            if d is not None:
                _save_profile(a.profile, d["F"], d["y"], d["day"], d["X"] if "X" in d.files else None,
                              np.concatenate([S, new_S]) if len(S) else np.array(new_S))
        if new_y:
            nF = np.array(new_F)
            if len(F) and F.shape[1] != nF.shape[1]:
                F = np.array([_features(rec, x) for x in X]) if len(X) == len(y) else F
            F2 = np.concatenate([F, nF]) if len(F) else nF
            X2 = (np.concatenate([X, np.array(new_X)]) if len(X) == len(y) and len(X)
                  else np.array(new_X) if not len(y) else None)
            S2 = (np.concatenate([S, np.array(new_S)]) if len(S) and new_S
                  else np.array(new_S) if new_S else S)
            _save_profile(a.profile, F2, np.concatenate([y, new_y]).astype(int),
                          np.concatenate([day, [today] * len(new_y)]).astype(int), X2, S2)
            print(f"Saved {len(new_y)} labeled attempts to {a.profile}.")


def choose_yes_no(F, y, day, yes_word=None, no_word=None, factory=None):
    """The two words to use, picked from calibration unless given."""
    from .yesno import pick_pair
    from .board import DIRECTIONS
    if (yes_word is None) != (no_word is None):
        raise SystemExit("Give both --yes-word and --no-word, or neither.")
    if yes_word is not None:
        if yes_word == no_word:
            raise SystemExit("--yes-word and --no-word must differ.")
        return DIRECTIONS.index(yes_word), DIRECTIONS.index(no_word), None
    (w1, w2), score = pick_pair(F, y, day, factory)
    return w1, w2, score


def run_yes_no_mode(a, rec, F, y, day, feat=None, attempt=None):
    from .yesno import YesNoDecoder, ask
    factory = feat.factory if feat else None
    yes, no, score = choose_yes_no(F, y, day, a.yes_word, a.no_word, factory)
    dec = YesNoDecoder(yes, no, factory).fit(F, y)
    if score is not None:
        print(f"Best pair on your calibration days: told apart {score:.0%} of the time.")
    print(dec.instructions())
    read = feat or (lambda e: _features(rec, e))
    if attempt is None:
        while True:
            input("\n   Ask your question, then press Enter (Ctrl+C to stop). ")
            ask(lambda: read(rec.epoch()), dec, threshold=a.threshold,
                max_attempts=a.max_attempts, show=print)
    print("\n   Answer whenever a question is asked (Ctrl+C to stop).")
    while True:
        ask(lambda: read(attempt("")), dec, threshold=a.threshold,
            max_attempts=a.max_attempts, show=print)


def run_spell_mode(a, rec, F, y, day, feat=None, attempt=None):
    """Spell any message: up, down and right pick a group of letters, left goes back."""
    from reverse_bci.selector import EvidenceAccumulator
    from .spelling import History, Spelling
    dec = (AdaptiveDecoder(factory=feat.factory) if feat else AdaptiveDecoder()).fit(F, y, day)
    # MiniRocket is used as it comes from the earlier days: re-centring it on
    # today's first, unbalanced attempts made it worse in replay.
    adapt = not a.no_adapt and not (feat and feat.kind == "minirocket")
    dec.start_day(adapt=adapt)
    history = History.load(a.history) if a.history else None
    board = Spelling(history=history)
    acc = EvidenceAccumulator(4, a.threshold, a.max_attempts, "abstain")
    names = {0: "UP", 1: "DOWN", 2: "RIGHT", 3: "LEFT"}
    try:
        _spell_loop(a, rec, feat, dec, adapt, board, acc, names, attempt)
    finally:
        if history is not None and board.text.strip():
            history.add(board.text)  # the session's text, offered whole next time
            history.save(a.history)


def _spell_loop(a, rec, feat, dec, adapt, board, acc, names, attempt=None):
    while True:
        print(f"\n   Text: {board.text}_")
        for d, lab in board.options().items():
            print(f"   {names[d]:>5}: {lab}")
        if attempt is None:
            input("   Press Enter, then attempt your word (Ctrl+C to stop). ")
            e = rec.epoch()
        else:
            e = attempt("")
        f = feat(e) if feat else _features(rec, e)
        if adapt:
            dec.observe(f)
        choice = acc.update(dec.predict_proba(f))
        if choice is None:
            if acc.attempts >= a.max_attempts:
                acc.reset()
            print("   Not sure. Please say it again.")
            continue
        acc.reset()
        typed = board.select(int(choice))
        if typed == " " or (typed or "").startswith(("=", "#")):
            words = board.text.split()
            if words:
                speak(words[-1])  # say each word as it is finished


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
    r.add_argument("--sensors", default="eeg", choices=["eeg", "face", "mouth"],
                   help="eeg: 128 scalp electrodes; mouth: the 2 face electrodes by the mouth")
    h = sub.add_parser("headset", help="use a real headset or EMG device")
    h.add_argument("--headset", default="simulated", choices=["lsl", "muse", "emotiv", "simulated"],
                   help="lsl: any device streaming over Lab Streaming Layer, such as a 2-electrode EMG board")
    h.add_argument("--lsl-type", default=None, help="LSL stream type to look for, such as EMG or EXG")
    h.add_argument("--lsl-name", default=None, help="part of the LSL stream name to match")
    h.add_argument("--channels", type=int, nargs="+", default=None,
                   help="LSL channel indices to use, such as 0 1 for two face electrodes")
    h.add_argument("--mains", type=float, default=None, choices=[50.0, 60.0],
                   help="notch out mains hum at 50 or 60 Hz (use the same value every day)")
    h.add_argument("--profile", default=None, help="file that keeps this person's labeled days")
    h.add_argument("--decoder", default="minirocket", choices=["filterbank", "minirocket"],
                   help="minirocket (default): MiniRocket kernels, 96.9%% on new days in replay, "
                        "needs raw calibration attempts; filterbank: band power with LDA")
    h.add_argument("mode", choices=["check", "calibrate", "use", "yesno", "spell"])
    h.add_argument("--yes-word", default=None, choices=["up", "down", "right", "left"],
                   help="word for Yes in yesno mode (default: the best pair from calibration)")
    h.add_argument("--no-word", default=None, choices=["up", "down", "right", "left"], help="word for No in yesno mode")
    h.add_argument("--per-word", type=int, default=20)
    h.add_argument("--history", default=None,
                   help="in spell mode, a file of earlier messages to offer again and learn words from")
    h.add_argument("--still", type=int, default=20,
                   help="still periods to record during calibration, for --self-paced")
    h.add_argument("--self-paced", action="store_true",
                   help="start reading when you begin to speak instead of on Enter (use, yesno, spell)")
    h.add_argument("--no-adapt", action="store_true",
                   help="use the decoder from earlier days only (the comparison condition of a test)")
    h.add_argument("--log", default=None, help="CSV file to append every attempt to")
    a = p.parse_args()
    if a.source == "headset" and a.mode != "check" and not a.profile:
        p.error("--profile is required for calibrate, use, yesno and spell")
    if a.source == "replay":
        s = run_replay(a)
        print("\nResult:", " / ".join(s.spoken) or "nothing said")
    else:
        run_headset(a)


if __name__ == "__main__":
    main()
