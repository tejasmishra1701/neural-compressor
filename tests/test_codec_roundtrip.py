"""The neural codec must give back exactly what went in, and spend the bits the model says."""

import math
import random

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from helpers import synthetic_text
from nc.codec import HEADER_SIZE, PRIME, TRAILER_SIZE, Codec, CodecError, model_hash
from nc.model import ByteTransformer, ModelConfig

OVERHEAD = HEADER_SIZE + TRAILER_SIZE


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
        synthetic_text(300, seed=1),  # ~10x the model's 32-byte context: the window slides
    ],
    ids=["empty", "one-byte", "nul", "ff", "all-bytes", "random", "mixed-scripts", "long"],
)
def test_round_trip(codec: Codec, data: bytes) -> None:
    assert codec.decompress(codec.compress(data)) == data


@given(st.binary(max_size=60))
@settings(
    max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_any_bytes_round_trip(codec: Codec, data: bytes) -> None:
    assert codec.decompress(codec.compress(data, verify=False)) == data


def test_payload_size_matches_the_integer_tables(codec: Codec) -> None:
    data = synthetic_text(600, seed=2)
    payload_bytes = len(codec.compress(data)) - OVERHEAD
    ideal_bytes = sum(codec.cost_bits(data)) / 8
    # The arithmetic coder may lose at most about 2 bytes over the whole message.
    assert ideal_bytes <= payload_bytes <= ideal_bytes + 2


def model_bits_batched(model: ByteTransformer, data: bytes) -> float:
    """Summed -log2 p straight from the model, computed in batches, in float.

    Deliberately a different code path from the codec: no stepping, no integer
    tables, many windows per forward pass.
    """
    ctx = model.cfg.context
    tokens = torch.tensor([PRIME, *data], dtype=torch.long)
    total = 0.0
    with torch.no_grad():
        # Targets 1..ctx: one pass over the first window gives all of them (causality).
        head = tokens[: ctx + 1]
        logp = torch.log_softmax(model(head[None, :-1])[0].double(), dim=-1)
        total += float(-logp[torch.arange(len(head) - 1), head[1:]].sum())
        # Later targets: each is predicted from the full window of ctx bytes before it.
        targets = list(range(ctx + 1, len(tokens)))
        for i in range(0, len(targets), 64):
            batch = targets[i : i + 64]
            windows = torch.stack([tokens[t - ctx : t] for t in batch])
            logp = torch.log_softmax(model(windows)[:, -1].double(), dim=-1)
            total += float(-logp[torch.arange(len(batch)), tokens[batch]].sum())
    return total / math.log(2)


def test_payload_size_matches_the_models_own_log_probabilities(codec: Codec) -> None:
    # This is the proof that the two halves agree: the bytes on disk are the
    # model's cross-entropy, apart from integer rounding and the coder's flush.
    data = synthetic_text(1000, seed=3)
    payload_bytes = len(codec.compress(data)) - OVERHEAD
    model_bytes = model_bits_batched(codec.model, data) / 8
    assert abs(payload_bytes - model_bytes) <= 4
    # And the model is doing real work on text it has not seen: well under 8 bits per byte.
    assert payload_bytes * 8 / len(data) < 4.0


def test_text_compresses_and_random_bytes_do_not(codec: Codec) -> None:
    text = synthetic_text(400, seed=4)
    noise = random.Random(5).randbytes(400)
    assert len(codec.compress(text)) < len(text)
    assert len(codec.compress(noise)) > len(noise)


def flip_bit(blob: bytes, index: int) -> bytes:
    out = bytearray(blob)
    out[index] ^= 0x01
    return bytes(out)


def test_corrupted_archives_fail_with_a_clear_error(codec: Codec) -> None:
    data = synthetic_text(200, seed=6)
    blob = codec.compress(data)

    with pytest.raises(CodecError, match="too short"):
        codec.decompress(blob[:10])
    with pytest.raises(CodecError, match="bad magic"):
        codec.decompress(b"ZIP!" + blob[4:])
    with pytest.raises(CodecError, match="version"):
        codec.decompress(flip_bit(blob, 4))
    with pytest.raises(CodecError, match="checksum"):
        codec.decompress(flip_bit(blob, HEADER_SIZE + 3))  # payload
    with pytest.raises(CodecError, match="checksum"):
        codec.decompress(flip_bit(blob, len(blob) - 1))  # stored crc
    with pytest.raises(CodecError):
        codec.decompress(blob[:-20])  # truncated

    huge_length = bytearray(blob)
    huge_length[HEADER_SIZE - 1] = 0x7F  # top byte of the 64-bit length
    with pytest.raises(CodecError, match="length"):
        codec.decompress(bytes(huge_length))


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


@pytest.mark.slow
def test_ten_kilobytes_round_trip_and_size_match(codec: Codec) -> None:
    data = synthetic_text(10_000, seed=7)
    blob = codec.compress(data)
    assert codec.decompress(blob) == data
    payload_bytes = len(blob) - OVERHEAD
    assert abs(payload_bytes - model_bits_batched(codec.model, data) / 8) <= 16
