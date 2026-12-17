"""The committed vectors for the TypeScript coder must be what coder.py produces."""

import json
from pathlib import Path

from typer.testing import CliRunner

from nc.cli import app
from nc.coder import Decoder
from nc.webvectors import coder_vectors

FIXTURE = Path(__file__).parent.parent / "web" / "tests" / "fixtures" / "coder.json"


def test_committed_vectors_match_the_python_coder() -> None:
    # If this fails, coder.py changed: run `uv run nc web-vectors` on the path
    # above and make the TypeScript coder pass against the new file.
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == coder_vectors()


def test_vectors_decode_and_cover_the_hard_cases() -> None:
    cases = coder_vectors()["cases"]
    names = {c["name"] for c in cases}
    assert {"straddling the midpoint", "empty message", "one symbol"} <= names
    for case in cases:
        dec = Decoder(bytes.fromhex(case["encoded"]))
        assert [dec.decode(case["tables"][t]) for t, _ in case["steps"]] == [
            s for _, s in case["steps"]
        ]
    # A table at the full total with a frequency-1 symbol actually encoded.
    first = cases[0]
    assert any(first["tables"][t][s + 1] - first["tables"][t][s] == 1 for t, s in first["steps"])


def test_cli_writes_the_same_vectors(tmp_path: Path) -> None:
    out = tmp_path / "coder.json"
    result = CliRunner().invoke(app, ["web-vectors", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text(encoding="utf-8")) == coder_vectors()
