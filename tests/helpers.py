"""Shared test data."""

import random


def synthetic_text(size: int, seed: int = 0) -> bytes:
    """Deterministic word soup in English and Hindi with a skewed word distribution."""
    words = (
        "the of and to in is that it was for on are as with his they at be this from "
        "model byte compress probability language transformer "
        "और का है में की को से यह पर नहीं भारत भाषा "
        "kya hai nahi yaar bahut accha theek"
    ).split()
    weights = [1 / (i + 1) for i in range(len(words))]
    rng = random.Random(seed)
    out = bytearray()
    while len(out) < size:
        out += " ".join(rng.choices(words, weights=weights, k=200)).encode("utf-8") + b".\n"
    return bytes(out[:size])
