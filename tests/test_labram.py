import argparse

import numpy as np
import pytest

pytest.importorskip("braindecode")
pytest.importorskip("mne")
torch = pytest.importorskip("torch")

from reverse_bci.experiments.labram import load_weights, match_electrodes, prepare


def test_electrodes_matched_once_each():
    import mne
    names = mne.channels.make_standard_montage("biosemi128").ch_names
    pairs = match_electrodes(names)
    assert 60 <= len(pairs) <= 128
    assert len({b for _, b in pairs}) == len(pairs)
    assert len({n for n, _ in pairs}) == len(pairs)


def test_weights_renamed_and_loaded_safely(tmp_path):
    path = tmp_path / "ck.pth"
    torch.save({"model": {"student.pos_embed": torch.zeros(1, 3, 2),
                          "student.blocks.0.mlp.fc1.weight": torch.ones(2, 2),
                          "teacher.x": torch.ones(1)},
                "args": argparse.Namespace(lr=1.0), "epoch": np.float64(3.0)}, path)
    w = load_weights(path)
    assert set(w) == {"position_embedding", "blocks.0.mlp.0.weight"}


def test_prepare_shape_and_scale():
    X = np.random.default_rng(0).normal(scale=1e-5, size=(2, 3, 768))
    Z = prepare(X)
    assert Z.shape == (2, 3, 600) and Z.dtype == np.float32
    assert 0.01 < Z.std() < 1
