"""Integer arithmetic coder with 32-bit state.

The idea
--------
Picture the whole number line from 0 to 2^32 - 1 as the "current interval"
[low, high]. To encode a symbol, split the interval into slices, one per
symbol, each as wide as that symbol's probability, and keep only the slice of
the symbol that occurred. A likely symbol keeps most of the interval; an
unlikely one keeps a sliver. After the whole message the interval is tiny, and
any one number inside it identifies the message. Writing down a number inside
an interval of width w takes about -log2(w / 2^32) bits, and w is the product
of the symbol probabilities, so the output length is the sum of -log2(p): the
information-theoretic ideal.

Doing that literally needs unlimited precision. The trick is renormalisation:
whenever low and high agree on their top bit, that bit can never change again,
so it is written to the output and both are shifted left. The state therefore
always fits in 32 bits no matter how long the message is.

Probabilities are given as an integer cumulative table: for frequencies
[3, 1, 4] the table is [0, 3, 4, 8]; symbol s owns [cum[s], cum[s+1]) out of
total cum[-1]. Integers only, so encoder and decoder agree exactly.
"""

from bisect import bisect_right
from collections.abc import Sequence
from itertools import accumulate

STATE_BITS = 32
FULL = 1 << STATE_BITS  # one past the largest state value
HALF = FULL >> 1
QUARTER = FULL >> 2
MASK = FULL - 1

# After renormalisation the interval is always wider than QUARTER (2^30). With a
# frequency total of at most 2^16, a symbol of frequency 1 still gets a slice
# at least 2^14 wide, so no symbol with non-zero frequency can vanish.
MAX_TOTAL = 1 << 16


def cumulative(freqs: Sequence[int]) -> list[int]:
    """Turn frequencies into a cumulative table of length len(freqs) + 1."""
    if any(f < 0 for f in freqs):
        raise ValueError("frequencies must not be negative")
    cum = [0, *accumulate(freqs)]
    if cum[-1] == 0:
        raise ValueError("at least one frequency must be non-zero")
    if cum[-1] > MAX_TOTAL:
        raise ValueError(f"frequency total {cum[-1]} exceeds the limit {MAX_TOTAL}")
    return cum


class Encoder:
    """Encodes symbols one at a time; call finish() to get the bytes."""

    def __init__(self) -> None:
        self._low = 0
        self._high = MASK
        # Underflow counter: bits we owe the output but cannot decide yet (see encode).
        self._pending = 0
        self._out = bytearray()
        self._acc = 0  # bits collected towards the next output byte
        self._nacc = 0

    def _emit(self, bit: int) -> None:
        """Write one decided bit, followed by any pending bits, which are its opposite."""
        acc, nacc, out = self._acc, self._nacc, self._out
        acc = (acc << 1) | bit
        nacc += 1
        if nacc == 8:
            out.append(acc)
            acc = nacc = 0
        opposite = bit ^ 1
        for _ in range(self._pending):
            acc = (acc << 1) | opposite
            nacc += 1
            if nacc == 8:
                out.append(acc)
                acc = nacc = 0
        self._pending = 0
        self._acc, self._nacc = acc, nacc

    def encode(self, cum: Sequence[int], symbol: int) -> None:
        """Encode `symbol` under the cumulative table `cum`."""
        lo_count, hi_count, total = cum[symbol], cum[symbol + 1], cum[-1]
        if lo_count == hi_count:
            raise ValueError(f"symbol {symbol} has zero frequency and cannot be encoded")

        # Narrow [low, high] to the symbol's slice. `high` is inclusive, hence the -1.
        low, high = self._low, self._high
        width = high - low + 1
        high = low + width * hi_count // total - 1
        low = low + width * lo_count // total

        while True:
            if high < HALF:
                # Both in the lower half: top bit is 0 for good.
                self._emit(0)
            elif low >= HALF:
                # Both in the upper half: top bit is 1 for good.
                self._emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < 3 * QUARTER:
                # Underflow: low = 01..., high = 10..., straddling the midpoint, so
                # the top bit is undecided but the interval is getting too narrow.
                # Whichever way it resolves, the bit after it will be the opposite
                # (0 then 1, or 1 then 0). So remember "one more opposite bit owed"
                # and remove the second-highest bit from both to widen the interval.
                self._pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            # Shift left: low gains a 0, high gains a 1 (it stands for ...1111).
            low <<= 1
            high = (high << 1) | 1

        self._low, self._high = low, high

    def finish(self) -> bytes:
        """Flush enough bits to pin a number inside the final interval."""
        # Here low < HALF <= high, and the interval is not inside the middle half.
        # Two more bits pick a quarter that lies wholly inside [low, high]:
        # "01" if low is in the first quarter, otherwise "10". Any bits that follow
        # (the decoder reads zeros past the end) stay inside that quarter.
        self._pending += 1
        self._emit(0 if self._low < QUARTER else 1)
        if self._nacc:
            self._out.append(self._acc << (8 - self._nacc))
            self._acc = self._nacc = 0
        return bytes(self._out)


class Decoder:
    """Mirrors the Encoder: same interval arithmetic, driven by the encoded bits."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._nbits = len(data) * 8
        self._pos = 0
        self._low = 0
        self._high = MASK
        # `code` is a 32-bit window onto the encoded number, kept aligned with low/high.
        self._code = 0
        for _ in range(STATE_BITS):
            self._code = (self._code << 1) | self._read_bit()

    def _read_bit(self) -> int:
        pos = self._pos
        self._pos = pos + 1
        if pos >= self._nbits:
            return 0  # past the end reads as zeros, matching Encoder.finish()
        return (self._data[pos >> 3] >> (7 - (pos & 7))) & 1

    def decode(self, cum: Sequence[int]) -> int:
        """Decode one symbol under the cumulative table `cum` (the same one the encoder used)."""
        total = cum[-1]
        low, high, code = self._low, self._high, self._code
        width = high - low + 1

        # Where does `code` sit inside the interval, on the 0..total scale? This is
        # the exact inverse of the encoder's `width * count // total` rounding.
        value = ((code - low + 1) * total - 1) // width
        # The symbol whose slice [cum[s], cum[s+1]) contains value (binary search).
        symbol = bisect_right(cum, value) - 1

        # From here on: identical to the encoder, with `code` shifted alongside.
        high = low + width * cum[symbol + 1] // total - 1
        low = low + width * cum[symbol] // total

        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                code -= HALF
            elif low >= QUARTER and high < 3 * QUARTER:
                low -= QUARTER
                high -= QUARTER
                code -= QUARTER
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            code = (code << 1) | self._read_bit()

        self._low, self._high, self._code = low, high, code
        return symbol
