import sys
import types

import numpy as np

from reverse_bci.headsets.lsl import LSLHeadset
from reverse_bci.speller.app import contact_check, features, remove_mains


class _Desc:
    def __init__(self, labels, i=0):
        self.labels, self.i = labels, i

    def child(self, _):
        return self

    def child_value(self, _):
        return self.labels[self.i] if self.i < len(self.labels) else ""

    def next_sibling(self):
        return _Desc(self.labels, self.i + 1)


class _Info:
    def __init__(self, name, labels, rate):
        self._name, self._labels, self._rate = name, labels, rate

    def name(self):
        return self._name

    def channel_count(self):
        return len(self._labels)

    def nominal_srate(self):
        return self._rate

    def desc(self):
        return _Desc(self._labels)


class _Inlet:
    def __init__(self, info, max_buflen=60):
        self._info = info

    def info(self):
        return self._info

    def pull_chunk(self, timeout=0.0):
        return [[1.0, 2.0, 3.0, 4.0]] * 5, [0.0] * 5

    def close_stream(self):
        pass


def _fake_pylsl(monkeypatch, streams):
    mod = types.SimpleNamespace(resolve_byprop=lambda *a, **k: streams,
                                resolve_streams=lambda **k: streams, StreamInlet=_Inlet)
    monkeypatch.setitem(sys.modules, "pylsl", mod)


def test_lsl_device_keeps_the_chosen_channels(monkeypatch):
    _fake_pylsl(monkeypatch, [_Info("Muse", ["a"], 256),
                              _Info("OpenBCI EMG", ["c1", "c2", "c3", "c4"], 200)])
    dev = LSLHeadset(stream_type="EMG", name="openbci", channels=[1, 3])
    assert dev.connect(timeout=0)
    info = dev.get_info()
    assert info.sfreq == 200 and info.channels == ["c2", "c4"]
    chunk = dev._read_chunk()
    assert chunk.shape == (2, 5) and np.all(chunk[0] == 2.0) and np.all(chunk[1] == 4.0)


def test_lsl_device_refuses_missing_channels(monkeypatch):
    _fake_pylsl(monkeypatch, [_Info("EMG", ["c1", "c2"], 250)])
    assert not LSLHeadset(channels=[0, 5]).connect(timeout=0)


def test_features_work_at_low_sampling_rates_and_remove_hum():
    rng = np.random.default_rng(0)
    t = np.arange(600) / 200
    x = rng.normal(size=(2, 600)) + 20 * np.sin(2 * np.pi * 50 * t)
    f = features(x, 200, mains=50)
    assert f.shape == (2 * 6,) and np.all(np.isfinite(f))
    assert remove_mains(x, 200, 50).std() < 0.3 * x.std()


def test_contact_check_flags_a_weak_electrode():
    rng = np.random.default_rng(1)
    rest = rng.normal(size=(2, 1000))
    active = np.vstack([5 * rng.normal(size=1000), 1.1 * rng.normal(size=1000)])
    lines = contact_check(rest, active, 250)
    assert "good" in lines[0] and "weak" in lines[1]
