"""Cached one-byte-at-a-time inference must agree with the plain full forward pass."""

import pytest
import torch

from nc.model import ByteTransformer, ModelConfig
from nc.stepper import Stepper, window_starts


def make_model(context: int, seed: int = 0) -> ByteTransformer:
    torch.manual_seed(seed)
    return ByteTransformer(ModelConfig(n_layers=3, d_model=48, n_heads=4, context=context)).eval()


def step_all(model: ByteTransformer, seqs: torch.Tensor) -> torch.Tensor:
    """Feed (B, T) bytes one at a time; returns logits (B, T, 256)."""
    stepper = Stepper(model, seqs.shape[0])
    with torch.inference_mode():
        return torch.stack([stepper.feed(seqs[:, j]) for j in range(seqs.shape[1])], dim=1)


def test_window_starts_before_and_after_the_window_fills() -> None:
    assert window_starts(5, context=8) == [0, 0, 0, 0, 0]
    # context 4, keep 2: positions 0-3 fill the window; feeding 4 drops down to [2, 3].
    assert window_starts(9, context=4) == [0, 0, 0, 0, 2, 2, 4, 4, 6]
    # Odd context 5, keep 2: after a rebuild there is room for 3 more.
    assert window_starts(9, context=5) == [0, 0, 0, 0, 0, 3, 3, 3, 6]
    assert window_starts(0, context=4) == []


def test_stepping_matches_full_forward_within_the_context() -> None:
    model = make_model(context=32)
    torch.manual_seed(1)
    seqs = torch.randint(0, 256, (3, 32))
    with torch.inference_mode():
        full = model(seqs)
    assert torch.allclose(step_all(model, seqs), full, atol=1e-5)


@pytest.mark.parametrize("context", [16, 17])
def test_stepping_matches_full_forward_across_window_rebuilds(context: int) -> None:
    model = make_model(context=context)
    torch.manual_seed(2)
    length = context * 4 + 3  # several rebuilds
    seqs = torch.randint(0, 256, (2, length))
    stepped = step_all(model, seqs)
    starts = window_starts(length, context)
    assert max(starts) > 0  # the test really crosses a rebuild
    with torch.inference_mode():
        for j in range(length):
            expected = model(seqs[:, starts[j] : j + 1])[:, -1]
            assert torch.allclose(stepped[:, j], expected, atol=1e-5), j


def test_rows_of_a_batch_do_not_influence_each_other() -> None:
    model = make_model(context=16)
    torch.manual_seed(3)
    seqs = torch.randint(0, 256, (4, 40))
    together = step_all(model, seqs)
    alone = step_all(model, seqs[2:3])
    assert torch.allclose(together[2:3], alone, atol=1e-5)


def test_stepping_is_bit_identical_when_repeated() -> None:
    # Closeness to the full forward is not enough for the codec: encoder and
    # decoder must get the very same bits from the same sequence of feeds.
    model = make_model(context=16)
    torch.manual_seed(4)
    seqs = torch.randint(0, 256, (3, 50))
    first = step_all(model, seqs)
    assert torch.equal(step_all(model, seqs), first)
