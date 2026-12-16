"""Tests for the adaptive order-0 byte compressor built on the coder."""

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import synthetic_text
from nc.order0 import byte_entropy_bits, compress, decompress


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"a",
        b"\x00",
        b"\xff",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        bytes(range(256)),
        "नमस्ते duniya, hello दुनिया! 🙂".encode(),
    ],
    ids=["empty", "one-byte", "nul", "ff", "run", "all-bytes", "mixed-scripts"],
)
def test_edge_inputs_round_trip(data: bytes) -> None:
    assert decompress(compress(data)) == data


@given(st.binary(max_size=2000))
@settings(max_examples=300, deadline=None)
def test_any_bytes_round_trip(data: bytes) -> None:
    assert decompress(compress(data)) == data


@pytest.mark.slow
def test_one_megabyte_of_random_bytes_round_trips() -> None:
    data = random.Random(0).randbytes(1 << 20)
    packed = compress(data)
    assert decompress(packed) == data
    # Random bytes cannot be compressed; the cost of trying should stay under 1%.
    assert len(packed) < len(data) * 1.01


@pytest.mark.slow
def test_one_megabyte_of_text_round_trips_near_entropy() -> None:
    data = synthetic_text(1 << 20)
    packed = compress(data)
    assert decompress(packed) == data
    entropy_bytes = byte_entropy_bits(data) / 8
    # An adaptive model has to learn the counts as it goes, so allow 3% over.
    assert len(packed) < entropy_bytes * 1.03


def test_truncated_or_malformed_header_is_rejected() -> None:
    with pytest.raises(ValueError):
        decompress(b"")
    with pytest.raises(ValueError):
        decompress(b"XXXX" + bytes(8))


def test_byte_entropy_of_known_inputs() -> None:
    assert byte_entropy_bits(b"") == 0
    assert byte_entropy_bits(b"aaaa") == 0
    assert byte_entropy_bits(b"abab") == pytest.approx(4.0)  # 1 bit per byte
    assert byte_entropy_bits(bytes(range(256))) == pytest.approx(256 * 8)
