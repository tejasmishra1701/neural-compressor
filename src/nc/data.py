"""Byte datasets: load a file as bytes, split it, and draw random training crops."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


def load_bytes(path: str | Path) -> Tensor:
    """Read a file as a 1-D uint8 tensor, one element per byte."""
    raw = Path(path).read_bytes()
    # bytearray gives torch a writable buffer to wrap; the tensor owns no copy beyond it.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


@dataclass
class Splits:
    train: Tensor
    val: Tensor
    test: Tensor


def split_bytes(data: Tensor, val_fraction: float, test_fraction: float) -> Splits:
    """Contiguous split: train first, then validation, then test.

    Contiguous (not shuffled) matters: shuffled crops of one document would put
    near-identical text on both sides of the line and make validation look
    better than it is. For enwik8, 0.05 and 0.05 give the standard 90/5/5 MB.
    """
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")
    n = data.numel()
    n_val = int(n * val_fraction)
    n_test = int(n * test_fraction)
    n_train = n - n_val - n_test
    return Splits(
        train=data[:n_train],
        val=data[n_train : n_train + n_val],
        test=data[n_train + n_val :],
    )


def get_batch(
    data: Tensor,
    batch_size: int,
    context: int,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Draw `batch_size` random crops of context + 1 bytes.

    Returns (x, y), each (batch_size, context). y is x shifted left by one byte,
    so y[:, t] is the byte that follows x[:, : t + 1]: every position in the
    crop is a training example for "predict the next byte".
    """
    if data.numel() < context + 1:
        raise ValueError(f"need at least {context + 1} bytes, got {data.numel()}")
    starts = torch.randint(0, data.numel() - context, (batch_size,), generator=generator)
    offsets = torch.arange(context + 1)
    crops = data[starts[:, None] + offsets[None, :]].long()
    return crops[:, :-1].to(device), crops[:, 1:].to(device)
