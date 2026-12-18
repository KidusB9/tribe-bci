"""A four-direction phrase speller for people who cannot speak.

The person attempts one of four words (up, down, right, left). Each screen
shows up to three choices on up, down and right; left always means "back",
or "undo the last phrase" on the first screen. The decoder learns from a
one-minute warm-up and from every choice the person keeps.

- :mod:`.board`: the phrase board, editable as JSON by a caregiver.
- :mod:`.decoder`: the adaptive decoder (warm-up, re-centring, learning).
- :mod:`.session`: the speller's state machine, independent of any UI.
- :mod:`.replay`: measures the whole speller on recorded EEG.
- :mod:`.app`: a terminal app that runs it from a recording or a headset.
"""
from .board import BACK, DIRECTIONS, Board, default_board
from .decoder import AdaptiveDecoder
from .session import SpellerSession

__all__ = ["BACK", "DIRECTIONS", "Board", "default_board", "AdaptiveDecoder", "SpellerSession"]
