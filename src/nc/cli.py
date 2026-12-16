"""Command-line entry point. Commands are added as each phase lands."""

import time
from pathlib import Path

import typer

from nc import __version__, order0

app = typer.Typer(
    name="nc",
    help="Compress text with a small transformer language model and an arithmetic coder.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"nc {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Compress text with a small transformer language model and an arithmetic coder."""


@app.command("order0")
def order0_stats(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="File to measure."),
) -> None:
    """Compress a file with the adaptive order-0 byte model and report sizes (no neural model)."""
    data = path.read_bytes()
    start = time.perf_counter()
    packed = order0.compress(data)
    mid = time.perf_counter()
    ok = order0.decompress(packed) == data
    end = time.perf_counter()

    entropy_bytes = order0.byte_entropy_bits(data) / 8
    n = max(len(data), 1)
    typer.echo(f"file            {path}")
    typer.echo(f"original        {len(data)} bytes")
    typer.echo(
        f"byte entropy    {entropy_bytes:.0f} bytes  ({entropy_bytes * 8 / n:.4f} bits/byte)"
    )
    typer.echo(f"order-0 coded   {len(packed)} bytes  ({len(packed) * 8 / n:.4f} bits/byte)")
    typer.echo(f"compress        {mid - start:.2f} s")
    typer.echo(f"decompress      {end - mid:.2f} s")
    typer.echo(f"round trip      {'ok' if ok else 'FAILED'}")
    if not ok:
        raise typer.Exit(code=1)


@app.command("train")
def train_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML config file."),
    resume: bool = typer.Option(True, help="Continue from the run's latest checkpoint if any."),
    max_minutes: float | None = typer.Option(
        None, help="Stop with a checkpoint after this many minutes (for session limits)."
    ),
) -> None:
    """Train a model from a config file, checkpointing so the run can be resumed."""
    # Imported here so commands that need no model do not pay for loading PyTorch.
    from nc.train import load_config, train

    result = train(load_config(config), resume=resume, max_minutes=max_minutes)
    if result.val_bpb is not None and result.val_bpb_ema is not None:
        typer.echo(
            f"step {result.step}: val {result.val_bpb:.4f} bpb, "
            f"val(ema) {result.val_bpb_ema:.4f} bpb"
        )
