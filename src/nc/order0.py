"""Adaptive order-0 byte compressor: the coder driven by running byte counts.

"Order 0" means the prediction for the next byte ignores context entirely: it
is just how often each byte value has appeared so far. It is the simplest
possible model, and it exists here to prove the coder works on real data
before the transformer is connected. The structure is the same one the neural
codec will use: both sides start from the same model state, predict, code one
byte, then update the model with that byte. The decoder can make the same
update because it has just decoded the byte.
"""

import math
import struct
from collections import Counter
from itertools import accumulate

from nc.coder import MAX_TOTAL, Decoder, Encoder, cumulative

MAGIC = b"NCO0"
_HEADER = struct.Struct("<4sQ")  # magic, original length

# How much one occurrence adds to a byte's count. Larger adapts faster.
_INCREMENT = 32


class Order0Model:
    """Byte counts that start uniform and adapt as bytes are seen."""

    def __init__(self) -> None:
        # Every byte starts at 1 so nothing ever has zero probability.
        self._freqs = [1] * 256
        self._total = 256
        self.cum = cumulative(self._freqs)

    def update(self, byte: int) -> None:
        self._freqs[byte] += _INCREMENT
        self._total += _INCREMENT
        if self._total > MAX_TOTAL:
            # The coder needs total <= 2^16. Halving every count keeps the
            # proportions and also lets old statistics fade, so the model tracks
            # the recent part of the file. Counts are floored at 1, never 0.
            self._freqs = [max(1, f >> 1) for f in self._freqs]
            self._total = sum(self._freqs)
        # Same table cumulative() would build, minus its validation: the counts
        # are positive and the total is within the limit by construction.
        self.cum = [0, *accumulate(self._freqs)]


def compress(data: bytes) -> bytes:
    model = Order0Model()
    enc = Encoder()
    for byte in data:
        enc.encode(model.cum, byte)
        model.update(byte)
    return _HEADER.pack(MAGIC, len(data)) + enc.finish()


def decompress(blob: bytes) -> bytes:
    if len(blob) < _HEADER.size:
        raise ValueError("not an order-0 archive: too short")
    magic, length = _HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError("not an order-0 archive: bad magic")
    model = Order0Model()
    dec = Decoder(blob[_HEADER.size :])
    out = bytearray()
    for _ in range(length):
        byte = dec.decode(model.cum)
        out.append(byte)
        model.update(byte)
    return bytes(out)


def byte_entropy_bits(data: bytes) -> float:
    """Total bits an ideal static order-0 coder would need: sum of -log2(count/n)."""
    n = len(data)
    return sum(-c * math.log2(c / n) for c in Counter(data).values())
