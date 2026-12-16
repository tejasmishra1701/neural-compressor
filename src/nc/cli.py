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
    out_dir: Path | None = typer.Option(
        None, help="Override the config's out_dir (where checkpoints and logs go)."
    ),
) -> None:
    """Train a model from a config file, checkpointing so the run can be resumed."""
    # Imported here so commands that need no model do not pay for loading PyTorch.
    from nc.train import load_config, train

    cfg = load_config(config)
    if out_dir is not None:
        cfg.out_dir = str(out_dir)
    result = train(cfg, resume=resume, max_minutes=max_minutes)
    if result.val_bpb is not None and result.val_bpb_ema is not None:
        typer.echo(
            f"step {result.step}: val {result.val_bpb:.4f} bpb, "
            f"val(ema) {result.val_bpb_ema:.4f} bpb"
        )


_MODEL_OPTION = typer.Option(
    ..., "--model", "-m", exists=True, dir_okay=False, help="Model weights (final.pt)."
)


@app.command("compress")
def compress_command(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="File to compress."),
    dest: Path = typer.Argument(..., help="Archive to write."),
    model: Path = _MODEL_OPTION,
    verify: bool = typer.Option(True, help="Decode and compare before writing the archive."),
) -> None:
    """Compress a file with the neural model. Slow: one model pass per byte."""
    from nc.codec import Codec, load_model

    data = source.read_bytes()
    codec = Codec(load_model(model))
    start = time.perf_counter()
    blob = codec.compress(data, verify=verify)
    seconds = time.perf_counter() - start
    dest.write_bytes(blob)
    n = max(len(data), 1)
    typer.echo(f"original     {len(data)} bytes")
    typer.echo(f"compressed   {len(blob)} bytes  ({len(blob) * 8 / n:.4f} bits/byte)")
    typer.echo(f"time         {seconds:.2f} s" + ("  (includes verification)" if verify else ""))
    typer.echo(f"model        {codec.hash.hex()[:12]}")


@app.command("decompress")
def decompress_command(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="Archive to read."),
    dest: Path = typer.Argument(..., help="File to write."),
    model: Path = _MODEL_OPTION,
) -> None:
    """Decompress an archive. Needs the same model file that compressed it."""
    from nc.codec import Codec, CodecError, load_model

    codec = Codec(load_model(model))
    start = time.perf_counter()
    try:
        data = codec.decompress(source.read_bytes())
    except CodecError as err:
        typer.echo(f"error: {err}", err=True)
        raise typer.Exit(code=1) from err
    dest.write_bytes(data)
    typer.echo(f"wrote {len(data)} bytes in {time.perf_counter() - start:.2f} s")


@app.command("time-steps")
def time_steps_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, help="YAML config file."),
    steps: int = typer.Option(200, help="Training steps to time."),
    session_hours: float = typer.Option(9.0, help="Length of the session the run must fit in."),
) -> None:
    """Time real training steps and suggest how many fit in a session with 15% spare."""
    from nc.train import load_config, time_steps

    cfg = load_config(config)
    rate = time_steps(cfg, steps)
    per_hour = rate * 3600
    fits = int(per_hour * session_hours * 0.85)
    typer.echo(f"{rate:.2f} steps/s = {per_hour:,.0f} steps/hour (timed over {steps} steps)")
    typer.echo(f"a {session_hours:g} h session with 15% spare fits about {fits:,} steps")
    typer.echo(f"config asks for max_steps = {cfg.max_steps:,}")
    typer.echo("note: evaluation and checkpoint time are not included")


data_app = typer.Typer(help="Fetch training corpora.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("enwik8")
def data_enwik8(
    dest: Path = typer.Option(Path("data"), help="Directory to put enwik8 in."),
) -> None:
    """Download enwik8 (100 MB of English Wikipedia; a 36 MB zip) and check it."""
    from nc.data import download_enwik8

    path = download_enwik8(dest)
    typer.echo(f"{path}: {path.stat().st_size:,} bytes, checksum ok")


if __name__ == "__main__":
    app()
