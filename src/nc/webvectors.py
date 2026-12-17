"""Test vectors for the TypeScript arithmetic coder in web/.

    uv run nc web-vectors web/tests/fixtures/coder.json

The browser's coder is a port of coder.py. To prove the port right, this file
writes down what coder.py produces for fixed inputs, and the TypeScript tests
must reproduce it byte for byte. `tests/test_webvectors.py` fails if the
committed file no longer matches coder.py, so the two cannot drift apart.

Pure Python integers, like coder.py: no torch.
"""

import json
import random
from pathlib import Path

from nc.coder import MAX_TOTAL, Decoder, Encoder, cumulative


def _table(rng: random.Random, symbols: int, total: int, skew: float) -> list[int]:
    """A cumulative table over `symbols` symbols summing to `total`, every
    frequency at least 1, with a few symbols taking most of the mass."""
    weights = [rng.random() ** skew for _ in range(symbols)]
    spare = total - symbols
    scale = spare / sum(weights)
    freqs = [1 + int(w * scale) for w in weights]
    freqs[weights.index(max(weights))] += total - sum(freqs)
    return cumulative(freqs)


def _case(name: str, tables: list[list[int]], steps: list[list[int]]) -> dict:
    enc = Encoder()
    for t, s in steps:
        enc.encode(tables[t], s)
    data = enc.finish()
    dec = Decoder(data)
    assert [dec.decode(tables[t]) for t, _ in steps] == [s for _, s in steps]
    return {"name": name, "tables": tables, "steps": steps, "encoded": data.hex()}


def coder_vectors(seed: int = 0) -> dict:
    """Each case: some tables, a list of [table index, symbol] steps, and the
    bytes coder.py's Encoder produces for them (hex)."""
    rng = random.Random(seed)
    cases = []

    # Byte-sized tables at the full 2^16 total, as the neural codec uses them:
    # very peaked, so most symbols are cheap and a few have frequency 1.
    tables = [_table(rng, 256, MAX_TOTAL, skew=40.0) for _ in range(6)]
    steps = []
    for _ in range(1500):
        t = rng.randrange(len(tables))
        cum = tables[t]
        # Mostly draw symbols as the table predicts, sometimes a rare one.
        if rng.random() < 0.9:
            v = rng.randrange(MAX_TOTAL)
            s = max(i for i in range(256) if cum[i] <= v)
        else:
            s = rng.randrange(256)
        steps.append([t, s])
    cases.append(_case("peaked byte tables, total 65536", tables, steps))

    # Small alphabets and odd totals: the divisions round differently.
    tables = [
        _table(rng, n, total, skew=3.0)
        for n, total in [(2, 3), (3, 8), (5, 1000), (17, 65535), (256, 4096)]
    ]
    steps = []
    for _ in range(800):
        t = rng.randrange(len(tables))
        steps.append([t, rng.randrange(len(tables[t]) - 1)])
    cases.append(_case("small alphabets, uneven totals", tables, steps))

    # The underflow case: a symbol whose slice straddles the midpoint, over and
    # over, so many bits are owed before one is decided.
    middle = cumulative([1, MAX_TOTAL - 2, 1])
    halves = cumulative([MAX_TOTAL // 2 - 1, 2, MAX_TOTAL // 2 - 1])
    steps = [[1, 1]] * 60 + [[0, 1]] * 200 + [[1, 1]] * 40 + [[0, 0], [1, 2], [0, 2], [1, 0]]
    cases.append(_case("straddling the midpoint", [middle, halves], [list(s) for s in steps]))

    cases.append(_case("empty message", [cumulative([1, 1])], []))
    cases.append(_case("one symbol", [cumulative([1, 1])], [[0, 1]]))
    return {"seed": seed, "cases": cases}


def write_vectors(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coder_vectors(seed), separators=(",", ":")) + "\n", encoding="utf-8")
    return path
