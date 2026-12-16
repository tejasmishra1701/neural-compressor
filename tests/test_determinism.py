"""Same input, same model, same machine: the same archive, every time, in every process."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from helpers import synthetic_text
from nc.cli import app
from nc.codec import Codec, load_model, read_header


def test_ten_compressions_give_identical_archives(codec: Codec) -> None:
    data = synthetic_text(300, seed=10)
    first = codec.compress(data, verify=False)
    for _ in range(9):
        assert codec.compress(data, verify=False) == first
    for _ in range(10):
        assert codec.decompress(first) == data


def test_result_does_not_depend_on_the_callers_thread_setting(codec: Codec) -> None:
    data = synthetic_text(200, seed=11)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = codec.compress(data, verify=False)
        torch.set_num_threads(4)
        four = codec.compress(data, verify=False)
        assert torch.get_num_threads() == 4  # coding restores the caller's setting
    finally:
        torch.set_num_threads(before)
    assert one == four
    assert codec.decompress(four) == data


def test_a_multi_threaded_archive_records_its_thread_count_and_round_trips(codec: Codec) -> None:
    data = synthetic_text(400, seed=15)
    threaded = Codec(codec.model, chunk_size=100, batch_size=4, threads=2)
    blob = threaded.compress(data)  # verify-on-write is the real guard for threads > 1
    assert read_header(blob).threads == 2
    assert threaded.compress(data, verify=False) == blob
    # Decoded by a codec configured for one thread: it must switch to the archive's two.
    assert codec.decompress(blob) == data


def test_a_freshly_loaded_model_decodes_an_older_instances_archive(
    codec: Codec, trained_model_path: Path
) -> None:
    data = synthetic_text(200, seed=12)
    blob = codec.compress(data, verify=False)
    fresh = Codec(load_model(trained_model_path), chunk_size=100, batch_size=4)
    assert fresh.hash == codec.hash
    assert fresh.decompress(blob) == data
    assert fresh.compress(data, verify=False) == blob


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "nc.cli", *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )


@pytest.mark.slow
def test_archives_are_identical_and_decodable_across_process_restarts(
    trained_model_path: Path, tmp_path: Path
) -> None:
    source = tmp_path / "in.txt"
    source.write_bytes(synthetic_text(400, seed=13))

    # Two compressions and one decompression, each in its own fresh Python process.
    for name in ("a.ncz", "b.ncz"):
        done = run_cli("compress", source, tmp_path / name, "--model", trained_model_path)
        assert done.returncode == 0, done.stderr
    assert (tmp_path / "a.ncz").read_bytes() == (tmp_path / "b.ncz").read_bytes()

    done = run_cli("decompress", tmp_path / "a.ncz", tmp_path / "out.txt", "-m", trained_model_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out.txt").read_bytes() == source.read_bytes()


def test_cli_reports_a_damaged_archive_without_writing_output(
    trained_model_path: Path, tmp_path: Path
) -> None:
    runner = CliRunner()
    model = str(trained_model_path)
    source = tmp_path / "in.txt"
    source.write_bytes(synthetic_text(100, seed=14))
    archive = tmp_path / "a.ncz"
    assert runner.invoke(app, ["compress", str(source), str(archive), "-m", model]).exit_code == 0

    damaged = bytearray(archive.read_bytes())
    damaged[-10] ^= 0xFF  # inside the coded data of the last chunk
    archive.write_bytes(bytes(damaged))
    out = tmp_path / "out.txt"
    result = runner.invoke(app, ["decompress", str(archive), str(out), "-m", model])
    assert result.exit_code == 1
    assert "checksum" in result.output
    assert not out.exists()
