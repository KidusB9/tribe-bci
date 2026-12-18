"""Any device that streams over Lab Streaming Layer (LSL).

Most low-cost biosignal amplifiers can send their data over LSL: the
OpenBCI GUI (Ganglion, Cyton), BITalino's OpenSignals, BrainFlow, and many
EMG and EEG boards. This is the simplest way to drive the phrase board from
two face electrodes (see docs/MUSCLE.md).

Needs ``pip install pylsl``. Start the device's own software, turn on its LSL
output, then::

    python -m reverse_bci.speller.app headset check --headset lsl --channels 0 1
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from reverse_bci.headsets.base import BaseHeadset, HeadsetInfo

logger = logging.getLogger(__name__)


class LSLHeadset(BaseHeadset):
    """Read one LSL stream, optionally keeping only some of its channels.

    Args:
        stream_type: LSL type to look for, such as "EMG", "EXG" or "EEG".
            ``None`` accepts any type.
        name: part of the stream name to match (case-insensitive), or ``None``.
        channels: indices of the channels to keep, or ``None`` for all.
    """

    def __init__(self, stream_type: str | None = None, name: str | None = None,
                 channels: Sequence[int] | None = None):
        super().__init__()
        self.stream_type = stream_type
        self.name = name
        self.channels = list(channels) if channels is not None else None
        self._inlet = None
        self._info: HeadsetInfo | None = None

    def connect(self, timeout: float = 10.0) -> bool:
        try:
            import pylsl
        except ImportError:
            logger.error("pylsl is not installed: pip install pylsl")
            return False
        streams = (pylsl.resolve_byprop("type", self.stream_type, timeout=timeout)
                   if self.stream_type else pylsl.resolve_streams(wait_time=timeout))
        stream = choose_stream(streams, self.name)
        if stream is None:
            logger.error("No LSL stream found (type=%s, name=%s)", self.stream_type, self.name)
            return False
        self._inlet = pylsl.StreamInlet(stream, max_buflen=60)
        names = _channel_names(self._inlet.info()) or [f"ch{i}" for i in range(stream.channel_count())]
        keep = self.channels if self.channels is not None else list(range(len(names)))
        if max(keep) >= len(names):
            logger.error("Stream %s has %d channels; asked for %s", stream.name(), len(names), keep)
            return False
        self.channels = keep
        sfreq = int(round(stream.nominal_srate()))
        if sfreq <= 0:
            logger.error("Stream %s has no fixed sampling rate", stream.name())
            return False
        self._info = HeadsetInfo(name=f"LSL {stream.name()}", channels=[names[i] for i in keep],
                                 sfreq=sfreq, n_channels=len(keep))
        self._is_connected = True
        logger.info("Connected to LSL stream %s (%d Hz, channels %s)", stream.name(), sfreq, keep)
        return True

    def disconnect(self):
        self.stop_streaming()
        if self._inlet is not None:
            self._inlet.close_stream()
        self._inlet = None
        self._is_connected = False

    def get_info(self) -> HeadsetInfo:
        if self._info is None:
            raise RuntimeError("Connect first")
        return self._info

    def _read_chunk(self) -> np.ndarray | None:
        if self._inlet is None:
            return None
        samples, _ = self._inlet.pull_chunk(timeout=0.1)
        if not samples:
            return None
        return np.asarray(samples, dtype=float)[:, self.channels].T


def choose_stream(streams, name: str | None = None):
    """The first stream whose name contains ``name`` (any stream if ``name`` is None)."""
    for s in streams:
        if name is None or name.lower() in s.name().lower():
            return s
    return None


def _channel_names(info) -> list[str]:
    try:
        ch = info.desc().child("channels").child("channel")
        names = []
        for _ in range(info.channel_count()):
            label = ch.child_value("label")
            if not label:
                return []
            names.append(label)
            ch = ch.next_sibling()
        return names
    except Exception:
        return []
