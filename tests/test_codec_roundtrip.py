"""The neural codec must give back exactly what went in, and spend the bits the model says."""

import random
import struct

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import synthetic_text
from nc.codec import HEADER_SIZE, Codec, CodecError, model_hash, read_header
from nc.model import ByteTransformer, ModelConfig

# The `codec` fixture uses chunks of 100 bytes in batches of 4 with a 32-byte
# context, so even short inputs span several chunks, several batches and
# several window rebuilds.


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"a",
        b"\x00",
        b"\xff",
        bytes(range(256)),
        random.Random(0).randbytes(200),
        "नमस्ते duniya, hello दुनिया! 🙂 kya haal hai?".encode(),
        synthetic_text(100, seed=1),  # exactly one chunk
        synthetic_text(101, seed=1),  # one chunk and one byte
        synthetic_text(400, seed=1),  # exactly one full batch of chunks
        synthetic_text(930, seed=1),  # three batches, the last chunk short
    ],
    ids=[
        "empty",
        "one-byte",
        "nul",
        "ff",
        "all-bytes",
        "random",
        "mixed-scripts",
        "one-chunk",
        "chunk-plus-one",
        "one-batch",
        "three-batches",
    ],
)
def test_round_trip(codec: Codec, data: bytes) -> None:
    assert codec.decompress(codec.compress(data)) == data


@given(st.binary(max_size=250))
@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_any_bytes_round_trip(codec: Codec, data: bytes) -> None:
    assert codec.decompress(codec.compress(data, verify=False)) == data


@pytest.mark.parametrize("chunk_size", [1, 7, 33, 64, 1000])
@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_round_trip_for_any_chunk_and_batch_size(
    codec: Codec, chunk_size: int, batch_size: int
) -> None:
    data = synthetic_text(150, seed=20)
    variant = Codec(codec.model, chunk_size=chunk_size, batch_size=batch_size)
    blob = variant.compress(data, verify=False)
    info = read_header(blob)
    assert (info.chunk_size, info.batch_size) == (chunk_size, batch_size)
    assert variant.decompress(blob) == data


def test_decoder_follows_the_archives_settings_not_its_own(codec: Codec) -> None:
    data = synthetic_text(500, seed=21)
    blob = Codec(codec.model, chunk_size=64, batch_size=3).compress(data, verify=False)
    # `codec` is configured with chunks of 100 in batches of 4; it must still decode this.
    assert codec.decompress(blob) == data


def test_payload_size_matches_the_integer_tables(codec: Codec) -> None:
    data = synthetic_text(930, seed=2)
    info = read_header(codec.compress(data))
    chunks = len(info.chunk_payload_sizes)
    assert chunks == 10
    ideal_bytes = sum(codec.cost_bits(data)) / 8
    # Each chunk is its own coded stream and may lose up to about 2 bytes at its end.
    assert ideal_bytes <= info.payload_size <= ideal_bytes + 2 * chunks


def test_fast_path_matches_the_slow_reference(codec: Codec) -> None:
    # The proof that batching, the cache and the sliding window compute what
    # they claim: a per-byte full forward pass over the same windows gives the
    # same costs, up to floating-point noise.
    data = synthetic_text(930, seed=3)
    fast = codec.cost_bits(data)
    slow = codec.reference_cost_bits(data)
    assert len(fast) == len(slow) == len(data)
    assert max(abs(a - b) for a, b in zip(fast, slow, strict=True)) < 0.02
    assert sum(fast) == pytest.approx(sum(slow), rel=1e-4)
    # And the model is doing real work on text it has not seen.
    assert sum(fast) / len(data) < 4.5


def test_text_compresses_and_random_bytes_do_not(codec: Codec) -> None:
    text = synthetic_text(400, seed=4)
    noise = random.Random(5).randbytes(400)
    assert len(codec.compress(text)) < len(text)
    assert len(codec.compress(noise)) > len(noise)


def test_progress_reports_every_byte_once_per_pass(codec: Codec) -> None:
    data = synthetic_text(350, seed=22)
    seen: list[int] = []
    blob = codec.compress(data, verify=True, progress=seen.append)
    assert sum(seen) == 2 * len(data)  # encode, then the verification decode
    seen.clear()
    codec.decompress(blob, progress=seen.append)
    assert sum(seen) == len(data)


def flip_bit(blob: bytes, index: int) -> bytes:
    out = bytearray(blob)
    out[index] ^= 0x01
    return bytes(out)


def patch(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    out = bytearray(blob)
    struct.pack_into(fmt, out, offset, value)
    return bytes(out)


# Offsets of header fields: magic 0, version 4, device 5, threads 6, hash 8,
# original length 24, chunk size 32, batch size 36.


def test_corrupted_archives_fail_with_a_clear_error(codec: Codec) -> None:
    data = synthetic_text(350, seed=6)
    blob = codec.compress(data)
    payload = read_header(blob).payload_offset

    with pytest.raises(CodecError, match="too short"):
        codec.decompress(blob[:10])
    with pytest.raises(CodecError, match="bad magic"):
        codec.decompress(b"ZIP!" + blob[4:])
    with pytest.raises(CodecError, match="version"):
        codec.decompress(flip_bit(blob, 4))
    with pytest.raises(CodecError, match="device"):
        codec.decompress(flip_bit(blob, 5))
    with pytest.raises(CodecError, match="impossible settings"):
        codec.decompress(patch(blob, 32, "<I", 0))  # chunk size 0
    with pytest.raises(CodecError, match="impossible settings"):
        codec.decompress(patch(blob, 6, "<H", 0))  # zero threads
    with pytest.raises(CodecError, match="length field"):
        codec.decompress(patch(blob, 24, "<Q", 2**62))
    with pytest.raises(CodecError, match="do not add up"):
        codec.decompress(flip_bit(blob, HEADER_SIZE))  # first entry of the chunk table
    with pytest.raises(CodecError, match="do not add up"):
        codec.decompress(blob[:-20])  # truncated
    with pytest.raises(CodecError, match="checksum"):
        codec.decompress(flip_bit(blob, payload + 3))  # coded data
    with pytest.raises(CodecError, match="checksum"):
        codec.decompress(flip_bit(blob, len(blob) - 1))  # stored crc


def test_a_changed_batch_size_in_the_header_is_caught_or_harmless(codec: Codec) -> None:
    # Batch size changes the floating-point work, so a wrong value may decode
    # differently. Whatever happens, the result is the right data or a clear error.
    data = synthetic_text(350, seed=7)
    tampered = patch(codec.compress(data), 36, "<H", 3)
    try:
        assert codec.decompress(tampered) == data
    except CodecError as err:
        assert "checksum" in str(err)


def test_archive_from_a_different_model_is_refused(codec: Codec) -> None:
    torch.manual_seed(123)
    other = Codec(ByteTransformer(ModelConfig(n_layers=2, d_model=32, n_heads=2, context=32)))
    blob = codec.compress(b"hello")
    with pytest.raises(CodecError, match="different model"):
        other.decompress(blob)


def test_model_hash_changes_when_one_weight_changes(codec: Codec) -> None:
    before = model_hash(codec.model)
    weight = codec.model.get_parameter("blocks.0.mlp.fc.weight")
    original = weight[0, 0].item()
    with torch.no_grad():
        weight[0, 0] = original + 1e-3
    try:
        assert model_hash(codec.model) != before
    finally:
        with torch.no_grad():
            weight[0, 0] = original
    assert model_hash(codec.model) == before


def test_bad_settings_are_rejected(codec: Codec) -> None:
    for kwargs in ({"chunk_size": 0}, {"batch_size": 0}, {"threads": 0}, {"batch_size": 70000}):
        with pytest.raises(ValueError):
            Codec(codec.model, **kwargs)


@pytest.mark.slow
def test_ten_kilobytes_round_trip_and_size_match(codec: Codec) -> None:
    data = synthetic_text(10_000, seed=7)
    big = Codec(codec.model, chunk_size=2048, batch_size=64)
    blob = big.compress(data)
    assert big.decompress(blob) == data
    info = read_header(blob)
    reference_bytes = sum(big.reference_cost_bits(data)) / 8
    assert abs(info.payload_size - reference_bytes) <= 2 * len(info.chunk_payload_sizes) + 2
