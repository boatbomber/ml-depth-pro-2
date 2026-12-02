"""Causal training (masked cross-frame attention) must match live keying (KV cache)."""

import pytest
import torch

from depth_pro_2.keying.model import create_keyer
from depth_pro_2.network.encoder import KVCache


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = create_keyer("depthpro2-s", "random").eval()
    # Random DINOv3 blocks start with layer scale 1e-5, i.e. almost switched off; turn them on
    # so the cross-frame attention actually changes the output.
    for block in m.encoder.blocks:
        block.gamma_1.data.fill_(1.0)
        block.gamma_2.data.fill_(1.0)
    # The RGBA head's last layer starts near zero (alpha 0.5 everywhere); make it sensitive.
    torch.nn.init.normal_(m.head.out.weight, std=0.1)
    return m


@pytest.mark.parametrize("window", [1, 2, 3, 6])
def test_causal_forward_matches_stream(model, window):
    torch.manual_seed(1)
    frames = torch.rand(5, 3, 64, 96)
    model.causal_window = window
    with torch.no_grad():
        alpha, fg = model(frames)
    model.causal_window = None
    cache = KVCache(window)
    for t in range(frames.shape[0]):
        a, f = model.step(frames[t : t + 1], cache)
        torch.testing.assert_close(a, alpha[t : t + 1], atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(f, fg[t : t + 1], atol=2e-5, rtol=1e-4)


def test_causal_differs_from_joint(model):
    """Sanity check that the mask does something: the first frame no longer sees the others."""
    frames = torch.rand(4, 3, 64, 64)
    x = (frames - model.mean) / model.std
    with torch.no_grad():
        joint, _ = model._encode(x)
        model.causal_window = 4
        causal, _ = model._encode(x)
        model.causal_window = None
    # Features after the first cross-frame block differ for frame 0.
    assert (causal[-1][0] - joint[-1][0]).abs().max() > 1e-2


def test_checkpointed_training_matches(model):
    frames = torch.rand(3, 3, 64, 64)
    model.causal_window = 2
    model.train()
    out_plain = model(frames)[0]
    model.grad_checkpointing = True
    out_ckpt = model(frames)[0]
    out_ckpt.mean().backward()
    model.grad_checkpointing = False
    model.causal_window = None
    model.eval()
    torch.testing.assert_close(out_plain, out_ckpt)


@pytest.mark.parametrize("window", [2, 3])
def test_causal_encoder_features_match_stream(model, window):
    """Stronger than the RGBA check: the encoder's tapped features themselves match."""
    torch.manual_seed(2)
    frames = torch.rand(5, 3, 64, 64)
    x = (frames - model.mean) / model.std
    model.causal_window = window
    with torch.no_grad():
        batch, _ = model._encode(x)
    model.causal_window = None
    cache = KVCache(window)
    for t in range(frames.shape[0]):
        with torch.no_grad():
            streamed, _ = model.encoder.encode(x[t : t + 1], cache)
        for level, (s, b) in enumerate(zip(streamed, batch)):
            torch.testing.assert_close(s[0], b[t], atol=1e-4, rtol=1e-4, msg=f"t={t} L{level}")
