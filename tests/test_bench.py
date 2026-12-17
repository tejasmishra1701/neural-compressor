"""The benchmark must be fair (same bytes, verified round trips) and reproducible from a spec."""

import csv
import json
import random
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from helpers import synthetic_text
from nc.bench import (
    NEURAL,
    BenchSpec,
    DataSet,
    Result,
    baselines,
    break_even_bytes,
    load_spec,
    run_baselines,
    run_bench,
    to_markdown,
    write_outputs,
)
from nc.cli import app


def test_every_baseline_round_trips_and_is_at_its_strongest_setting() -> None:
    assert list(baselines()) == ["gzip -9", "bzip2 -9", "zstd -19", "zstd --ultra -22", "xz -9e"]
    data = synthetic_text(20_000, seed=30)
    results = run_baselines("text", data, repeats=1)
    assert [r.compressor for r in results] == list(baselines())
    for r in results:
        assert r.original_bytes == len(data)
        assert 0 < r.compressed_bytes < len(data)
        assert r.bits_per_byte == pytest.approx(r.compressed_bytes * 8 / len(data))
        assert r.compress_mb_s > 0 and r.decompress_mb_s > 0
        assert r.with_model_bytes is None


def test_test_set_can_be_a_slice_of_a_file(tmp_path: Path) -> None:
    (tmp_path / "f.bin").write_bytes(bytes(range(100)))
    assert DataSet("all", "f.bin").load(tmp_path) == bytes(range(100))
    assert DataSet("tail", "f.bin", start=95).load(tmp_path) == bytes(range(95, 100))
    assert DataSet("mid", "f.bin", start=10, length=5).load(tmp_path) == bytes(range(10, 15))


def test_break_even_point() -> None:
    def row(bpb: float) -> Result:
        return Result("s", 1000, "x", int(1000 * bpb / 8), bpb, 1.0, 1.0)

    # Saving 1 bit per byte = 1/8 byte per byte, so an 8 MB model needs 64 MB of input.
    assert break_even_bytes(row(1.0), row(2.0), 8_000_000) == pytest.approx(64_000_000)
    assert break_even_bytes(row(2.0), row(2.0), 8_000_000) is None
    assert break_even_bytes(row(3.0), row(2.0), 8_000_000) is None


def write_spec(tmp_path: Path, model: Path | None) -> Path:
    (tmp_path / "text.txt").write_bytes(synthetic_text(3000, seed=31))
    (tmp_path / "noise.bin").write_bytes(random.Random(32).randbytes(600))
    spec = {
        "name": "t",
        "out_dir": "out",
        "chunk_size": 100,
        "batch_size": 8,
        "sets": [
            {"name": "text-tail", "path": "text.txt", "start": 2000, "note": "Last 1000 bytes."},
            {"name": "noise", "path": "noise.bin"},
        ],
    }
    if model is not None:
        spec["model"] = str(model)
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


def test_full_run_with_a_model_writes_csv_and_markdown(
    tmp_path: Path, trained_model_path: Path
) -> None:
    spec = load_spec(write_spec(tmp_path, trained_model_path))
    run = run_bench(spec, root=tmp_path, say=lambda _msg: None)
    assert not run.skipped
    assert len(run.results) == 2 * 6  # five baselines and the neural codec, per set

    by = {(r.test_set, r.compressor): r for r in run.results}
    neural_text = by[("text-tail", NEURAL)]
    assert neural_text.original_bytes == 1000
    assert run.model_bytes is not None
    assert neural_text.with_model_bytes == neural_text.compressed_bytes + run.model_bytes
    # Same bytes for every compressor.
    assert {r.original_bytes for r in run.results if r.test_set == "noise"} == {600}
    # Random bytes do not compress for anyone.
    assert all(r.compressed_bytes >= 600 for r in run.results if r.test_set == "noise")

    csv_path, md_path = write_outputs(run, "nc bench bench.yaml", root=tmp_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert {r["compressor"] for r in rows} == {*baselines(), NEURAL}
    assert all(int(r["compressed_bytes"]) > 0 for r in rows)

    md = md_path.read_text(encoding="utf-8")
    assert "## text-tail" in md and "## noise" in md
    assert "from byte 2,000" in md and "Last 1000 bytes." in md
    assert "Counting the model file" in md
    assert "Incomplete" not in md
    # Rows are sorted smallest first within a set.
    section = md.split("## noise")[0]
    sizes = [
        int(line.split("|")[2].replace(",", ""))
        for line in section.splitlines()
        if line.startswith("| ") and "Compressor" not in line
    ]
    assert sizes == sorted(sizes) and len(sizes) == 6


def test_run_without_a_model_measures_baselines_and_says_so(tmp_path: Path) -> None:
    spec = load_spec(write_spec(tmp_path, tmp_path / "missing.pt"))
    run = run_bench(spec, root=tmp_path, say=lambda _msg: None)
    assert len(run.results) == 2 * 5
    assert all(r.compressor != NEURAL for r in run.results)
    md = to_markdown(run, "cmd")
    assert "**Incomplete:**" in md and "not found" in md


def test_spec_errors(tmp_path: Path) -> None:
    empty = tmp_path / "e.yaml"
    empty.write_text("name: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no test sets"):
        load_spec(empty)
    (tmp_path / "zero.bin").write_bytes(b"")
    spec = BenchSpec(sets=[DataSet("zero", "zero.bin")])
    with pytest.raises(ValueError, match="empty"):
        run_bench(spec, root=tmp_path, say=lambda _msg: None)


def test_cli_regenerates_the_table_from_one_command(tmp_path: Path, monkeypatch) -> None:
    spec_path = write_spec(tmp_path, None)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["bench", str(spec_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "t.csv").exists()
    md = (tmp_path / "out" / "t.md").read_text(encoding="utf-8")
    assert "nc bench" in md and "| xz -9e |" in md


def test_shipped_spec_loads_and_uses_the_standard_test_split() -> None:
    spec = load_spec(Path(__file__).parent.parent / "configs" / "bench.yaml")
    enwik8 = next(s for s in spec.sets if s.name == "enwik8-test")
    # The last 5 MB of enwik8: bytes the model never trained or validated on.
    assert (enwik8.path, enwik8.start, enwik8.length) == ("data/enwik8", 95_000_000, None)


def test_two_models_share_a_table_and_measurements_are_reused(
    tmp_path: Path, trained_model_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load(write_spec(tmp_path, None).read_text(encoding="utf-8"))
    raw["models"] = {"nc first": str(trained_model_path), "nc absent": "missing.pt"}
    spec_path = tmp_path / "two.yaml"
    spec_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cache = tmp_path / "out" / "t.neural.json"

    run = run_bench(load_spec(spec_path), root=tmp_path, say=lambda _m: None, cache_path=cache)
    assert [m.label for m in run.models] == ["nc first"]
    assert any("nc absent rows not measured" in note for note in run.skipped)
    first = {r.test_set: r for r in run.results if r.compressor == "nc first"}
    assert set(first) == {"text-tail", "noise"}
    assert len(json.loads(cache.read_text(encoding="utf-8"))) == 2

    # A second run must not compress anything again: the codec is disabled.
    from nc.codec import Codec

    def refuse(*_args, **_kwargs):
        raise AssertionError("measured again instead of using the kept result")

    monkeypatch.setattr(Codec, "compress", refuse)
    again = run_bench(load_spec(spec_path), root=tmp_path, say=lambda _m: None, cache_path=cache)
    for r in (r for r in again.results if r.compressor == "nc first"):
        assert r.compressed_bytes == first[r.test_set].compressed_bytes
        assert r.with_model_bytes == first[r.test_set].with_model_bytes
    md = to_markdown(again, "cmd")
    assert "Neural model nc first" in md and "Counting the model file, nc first is" in md


def test_a_spec_cannot_give_both_model_and_models(tmp_path: Path) -> None:
    raw = yaml.safe_load(write_spec(tmp_path, tmp_path / "m.pt").read_text(encoding="utf-8"))
    raw["models"] = {"x": "y.pt"}
    path = tmp_path / "both.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="not both"):
        load_spec(path)


def test_a_long_neural_pass_reports_progress(codec) -> None:
    from nc.bench import run_neural

    data = synthetic_text(1500, seed=12)
    messages: list[str] = []
    result = run_neural("t", data, codec, 10, say=messages.append)
    assert result.original_bytes == 1500
    compress = [m for m in messages if "compress " in m and "decompress" not in m]
    decompress = [m for m in messages if "decompress" in m]
    assert compress[-1].strip().startswith("compress 100%")
    assert decompress[-1].strip().startswith("decompress 100%")
    assert 1 <= len(compress) <= 10 and "left" in compress[0]
