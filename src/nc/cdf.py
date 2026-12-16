"""Turn model logits into the integer frequency table the arithmetic coder needs.

This is the single place where floating point becomes integers. The encoder
and the decoder both call logits_to_cum(); as long as they feed it identical
logits they get identical tables, and from there on everything is integer
arithmetic that cannot drift.
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from nc.coder import MAX_TOTAL

NUM_SYMBOLS = 256
TOTAL = MAX_TOTAL  # every table sums to exactly 2^16


def logits_to_cum(logits: Tensor) -> list[int]:
    """Map 256 logits to a cumulative table: 257 integers from 0 up to TOTAL.

    Every byte gets a frequency of at least 1. A byte with frequency 0 could
    never be encoded, and the model being confidently wrong must cost bits, not
    break the file. The price is a floor on probability of 1/65536, i.e. no byte
    can ever cost more than 16 bits.
    """
    if logits.shape != (NUM_SYMBOLS,):
        raise ValueError(f"expected {NUM_SYMBOLS} logits, got shape {tuple(logits.shape)}")
    # float64 on CPU, always: the same precision and the same code path on both sides.
    x = logits.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("logits contain NaN or infinity")
    p = torch.softmax(x, dim=0)

    # Hand every byte 1 up front, then share out the remaining TOTAL - 256 in
    # proportion to p, rounding down. Rounding down means the sum can fall short
    # of TOTAL by up to 256.
    freqs = torch.floor(p * (TOTAL - NUM_SYMBOLS)).to(torch.int64) + 1
    # Give the shortfall to the most likely byte (argmax returns the first index
    # on ties, so this is deterministic). It is the byte most likely to occur, so
    # that is where the extra probability saves the most bits.
    freqs[int(torch.argmax(p))] += TOTAL - int(freqs.sum())

    return [0, *torch.cumsum(freqs, dim=0).tolist()]


def symbol_bits(cum: Sequence[int], symbol: int) -> float:
    """Bits an ideal coder spends on `symbol` under this table: -log2(freq / total)."""
    return -math.log2((cum[symbol + 1] - cum[symbol]) / cum[-1])
