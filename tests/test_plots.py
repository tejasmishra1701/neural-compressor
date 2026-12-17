"""Plots are drawn from CSVs alone and written as PNG files."""

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from helpers import synthetic_text
from nc.bench import SWEEP_COLUMNS, run_chunk_sweep, write_sweep_csv
from nc.cli import app
from nc.codec import Codec
from nc.plots import make_all, plot_bench, plot_chunk_sweep, plot_loss_curve

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == PNG_MAGIC and path.stat().st_size > 2000


def write_log(path: Path, rows: int = 5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "elapsed_s", "lr", "train_bpb", "val_bpb", "val_bpb_ema"])
        for i in range(1, rows + 1):
            w.writerow([i * 100, i * 10.0, 1e-3, 4 / i, 4.2 / i, 4.0 / i])
    return path


def write_bench(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "test_set,original_bytes,compressor,compressed_bytes,bits_per_byte,"
        "compress_mb_s,decompress_mb_s,with_model_bytes\n"
    )
    body = (
        "wiki,1000,gzip -9,350,2.8000,16.0,200.0,\n"
        "wiki,1000,xz -9e,270,2.1600,2.5,70.0,\n"
        "wiki,1000,nc (this project),180,1.4400,0.003,0.003,20000180\n"
        "code,500,gzip -9,170,2.7200,20.0,180.0,\n"
        "code,500,xz -9e,165,2.6400,1.0,40.0,\n"
    )
    path.write_text(header + body, encoding="utf-8")
    return path


def test_loss_curve_is_drawn_with_reference_lines(tmp_path: Path) -> None:
    out = plot_loss_curve(
        write_log(tmp_path / "log.csv"), tmp_path / "loss.png", "run", {"xz -9e": 2.24}
    )
    assert is_png(out)


def test_loss_curve_needs_at_least_one_row(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no evaluation rows"):
        plot_loss_curve(write_log(tmp_path / "log.csv", rows=0), tmp_path / "x.png", "run")


def test_bench_plot_handles_sets_with_different_compressors(tmp_path: Path) -> None:
    assert is_png(plot_bench(write_bench(tmp_path / "bench.csv"), tmp_path / "bench.png"))


def test_chunk_sweep_measures_the_trade_off_and_plots_it(codec: Codec, tmp_path: Path) -> None:
    data = synthetic_text(1200, seed=40)
    rows = run_chunk_sweep(codec.model, "synthetic", data, [16, 64, 400], 8, say=lambda _m: None)
    assert [r["chunk_size"] for r in rows] == [16, 64, 400]
    assert all(set(r) == set(SWEEP_COLUMNS) and r["original_bytes"] == 1200 for r in rows)
    # More context per chunk and fewer chunk-table entries: larger chunks are smaller.
    sizes = [r["compressed_bytes"] for r in rows]
    assert sizes[0] > sizes[1] > sizes[2]

    csv_path = tmp_path / "results" / "chunk_size.csv"
    write_sweep_csv(rows, csv_path)
    assert is_png(plot_chunk_sweep(csv_path, tmp_path / "results" / "chunk_size.png"))


def test_make_all_draws_what_has_data_and_keeps_a_copy_of_the_log(tmp_path: Path) -> None:
    results = tmp_path / "results"
    assert make_all(results) == []
    write_bench(results / "bench.csv")
    log = write_log(tmp_path / "runs" / "my-run" / "log.csv")
    made = make_all(results, log)
    assert {p.name for p in made} == {"bench.png", "loss_my-run.png"}
    assert all(is_png(p) for p in made)
    assert (results / "loss_my-run.csv").read_text() == log.read_text()


def test_loss_curve_reference_lines_can_be_left_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reference lines come from the main benchmark's first test set (English).
    # A run validated on other text must be able to leave them off.
    import nc.plots

    seen: list[dict[str, float] | None] = []

    def fake(log_csv: Path, out: Path, title: str, references=None) -> Path:
        seen.append(references)
        return out

    monkeypatch.setattr(nc.plots, "plot_loss_curve", fake)
    results = tmp_path / "results"
    write_bench(results / "bench.csv")
    log = write_log(tmp_path / "runs" / "my-run" / "log.csv")
    make_all(results, log)
    make_all(results, log, references=False)
    assert seen[0] and seen[1] == {}
    result = CliRunner().invoke(
        app, ["plots", "--results", str(results), "--log", str(log), "--no-references"]
    )
    assert result.exit_code == 0, result.output
    assert seen[2] == {}


def test_cli_plots_command(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_bench(results / "bench.csv")
    result = CliRunner().invoke(app, ["plots", "--results", str(results)])
    assert result.exit_code == 0, result.output
    assert is_png(results / "bench.png")
    empty = CliRunner().invoke(app, ["plots", "--results", str(tmp_path / "none")])
    assert empty.exit_code == 0 and "nothing to draw" in empty.output


def test_bench_plot_colours_two_models_and_refuses_three(tmp_path: Path) -> None:
    path = write_bench(tmp_path / "bench-two.csv")
    with path.open("a", encoding="utf-8") as f:
        f.write("wiki,1000,nc other model,200,1.6000,0.003,0.003,30000200\n")
        f.write("code,500,nc other model,150,2.4000,0.003,0.003,30000150\n")
    assert is_png(plot_bench(path, tmp_path / "two.png"))
    with path.open("a", encoding="utf-8") as f:
        f.write("code,500,nc third,140,2.2400,0.003,0.003,30000140\n")
    with pytest.raises(ValueError, match="at most two"):
        plot_bench(path, tmp_path / "three.png")


def test_make_all_draws_every_benchmark_table(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_bench(results / "bench.csv")
    write_bench(results / "bench-multi.csv")
    made = make_all(results)
    assert {p.name for p in made} == {"bench.png", "bench-multi.png"}
