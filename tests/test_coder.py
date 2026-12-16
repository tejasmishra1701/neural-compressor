"""Tests for the arithmetic coder with fixed, made-up frequency tables (no model)."""

import math
import random

import constriction
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nc.coder import MAX_TOTAL, Decoder, Encoder, cumulative


def encode_all(symbols: list[int], cum: list[int]) -> bytes:
    enc = Encoder()
    for s in symbols:
        enc.encode(cum, s)
    return enc.finish()


def decode_all(data: bytes, cum: list[int], count: int) -> list[int]:
    dec = Decoder(data)
    return [dec.decode(cum) for _ in range(count)]


def ideal_bits(symbols: list[int], freqs: list[int]) -> float:
    total = sum(freqs)
    return sum(-math.log2(freqs[s] / total) for s in symbols)


def test_cumulative_builds_running_totals() -> None:
    assert cumulative([3, 1, 4]) == [0, 3, 4, 8]


def test_cumulative_rejects_total_above_limit() -> None:
    with pytest.raises(ValueError):
        cumulative([MAX_TOTAL, 1])


def test_cumulative_rejects_negative_and_all_zero() -> None:
    with pytest.raises(ValueError):
        cumulative([1, -1, 5])
    with pytest.raises(ValueError):
        cumulative([0, 0])


def test_no_symbols_round_trips() -> None:
    cum = cumulative([1, 1])
    assert decode_all(encode_all([], cum), cum, 0) == []


def test_single_symbol_round_trips() -> None:
    cum = cumulative([1, 2, 3])
    for s in range(3):
        assert decode_all(encode_all([s], cum), cum, 1) == [s]


def test_skewed_table_round_trips() -> None:
    freqs = [60000, 5000, 500, 30, 5, 1]
    cum = cumulative(freqs)
    rng = random.Random(0)
    symbols = rng.choices(range(len(freqs)), weights=freqs, k=20_000)
    # Make sure the rarest symbol is present, including at both ends.
    symbols = [5, *symbols, 5]
    assert decode_all(encode_all(symbols, cum), cum, len(symbols)) == symbols


def test_long_run_of_rarest_symbol_round_trips() -> None:
    # Worst case for range narrowing: probability 1/65536 every step.
    freqs = [MAX_TOTAL - 1, 1]
    cum = cumulative(freqs)
    symbols = [1] * 2000
    assert decode_all(encode_all(symbols, cum), cum, len(symbols)) == symbols


def test_underflow_pattern_round_trips() -> None:
    # A symmetric table with the middle symbol repeated keeps the interval
    # straddling the midpoint, which is exactly the pending-bits (underflow) case.
    cum = cumulative([1, 2, 1])
    symbols = [1] * 5000 + [0, 2, 1, 1, 0]
    assert decode_all(encode_all(symbols, cum), cum, len(symbols)) == symbols


def test_zero_frequency_symbol_is_skipped_by_decoder_and_rejected_by_encoder() -> None:
    cum = cumulative([5, 0, 3])
    symbols = [0, 2, 2, 0, 2]
    assert decode_all(encode_all(symbols, cum), cum, len(symbols)) == symbols
    with pytest.raises(ValueError):
        Encoder().encode(cum, 1)


def test_table_can_change_every_symbol() -> None:
    # The coder must not care that the table differs per step; the neural model
    # will give a new table for every byte.
    rng = random.Random(1)
    tables = [cumulative([rng.randint(1, 200) for _ in range(16)]) for _ in range(3000)]
    symbols = [rng.randrange(16) for _ in tables]
    enc = Encoder()
    for cum, s in zip(tables, symbols, strict=True):
        enc.encode(cum, s)
    dec = Decoder(enc.finish())
    assert [dec.decode(cum) for cum in tables] == symbols


def test_size_is_within_two_bytes_of_ideal() -> None:
    freqs = [40000, 15000, 6000, 3000, 1000, 500, 30, 6]
    cum = cumulative(freqs)
    rng = random.Random(2)
    symbols = rng.choices(range(len(freqs)), weights=freqs, k=50_000)
    size = len(encode_all(symbols, cum))
    ideal = ideal_bits(symbols, freqs) / 8
    assert ideal <= size <= ideal + 2


def test_size_matches_constriction() -> None:
    freqs = [40000, 15000, 6000, 3000, 1000, 500, 30, 6]
    cum = cumulative(freqs)
    rng = random.Random(3)
    symbols = rng.choices(range(len(freqs)), weights=freqs, k=50_000)
    ours = len(encode_all(symbols, cum))

    probs = np.array(freqs, dtype=np.float64) / sum(freqs)
    # constriction is a compiled module without type stubs, so pyright cannot see `stream`.
    stream = constriction.stream  # pyright: ignore[reportAttributeAccessIssue]
    model = stream.model.Categorical(probs, perfect=False)
    ref = stream.queue.RangeEncoder()
    ref.encode(np.array(symbols, dtype=np.int32), model)
    theirs = len(ref.get_compressed()) * 4  # 32-bit words

    assert abs(ours - theirs) <= 8


@st.composite
def table_and_symbols(draw: st.DrawFn) -> tuple[list[int], list[int]]:
    n = draw(st.integers(min_value=1, max_value=40))
    freqs = draw(st.lists(st.integers(min_value=1, max_value=1500), min_size=n, max_size=n))
    symbols = draw(st.lists(st.integers(min_value=0, max_value=n - 1), max_size=300))
    return freqs, symbols


@given(table_and_symbols())
@settings(max_examples=300, deadline=None)
def test_any_table_and_symbols_round_trip(case: tuple[list[int], list[int]]) -> None:
    freqs, symbols = case
    cum = cumulative(freqs)
    assert decode_all(encode_all(symbols, cum), cum, len(symbols)) == symbols
