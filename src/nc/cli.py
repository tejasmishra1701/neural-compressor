"""Command-line entry point. Commands are added as each phase lands."""

import time
from collections.abc import Callable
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


def _progress_printer(total: int, passes: int) -> Callable[[int], None]:
    """Print a progress line to stderr at most every two seconds."""
    done = 0
    start = last = time.perf_counter()
    goal = max(total * passes, 1)

    def report(count: int) -> None:
        nonlocal done, last
        done += count
        now = time.perf_counter()
        if now - last >= 2.0:
            last = now
            rate = done / (now - start)
            left = (goal - done) / rate if rate > 0 else 0.0
            typer.echo(
                f"  {100 * done / goal:5.1f}%  {rate:,.0f} bytes/s  about {left:,.0f} s left",
                err=True,
            )

    return report


@app.command("compress")
def compress_command(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="File to compress."),
    dest: Path = typer.Argument(..., help="Archive to write."),
    model: Path = _MODEL_OPTION,
    verify: bool = typer.Option(True, help="Decode and compare before writing the archive."),
    chunk_size: int = typer.Option(
        4096, help="Bytes per chunk. Larger compresses better; smaller parallelises better."
    ),
    batch_size: int = typer.Option(64, help="Chunks advanced together per model call."),
    threads: int = typer.Option(
        1, help="CPU threads. More is faster; decoding reuses this count from the archive."
    ),
) -> None:
    """Compress a file with the neural model."""
    from nc.codec import Codec, load_model, read_header

    data = source.read_bytes()
    codec = Codec(load_model(model), chunk_size=chunk_size, batch_size=batch_size, threads=threads)
    start = time.perf_counter()
    blob = codec.compress(
        data, verify=verify, progress=_progress_printer(len(data), 2 if verify else 1)
    )
    seconds = time.perf_counter() - start
    dest.write_bytes(blob)
    n = max(len(data), 1)
    info = read_header(blob)
    typer.echo(f"original     {len(data)} bytes")
    typer.echo(f"compressed   {len(blob)} bytes  ({len(blob) * 8 / n:.4f} bits/byte)")
    typer.echo(
        f"  of which   {info.payload_size} coded data, "
        f"{len(blob) - info.payload_size} header, chunk table and checksum"
    )
    typer.echo(f"chunks       {len(info.chunk_payload_sizes)} of up to {chunk_size} bytes")
    typer.echo(f"time         {seconds:.2f} s" + ("  (includes verification)" if verify else ""))
    typer.echo(f"model        {codec.hash.hex()[:12]}")


@app.command("decompress")
def decompress_command(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, help="Archive to read."),
    dest: Path = typer.Argument(..., help="File to write."),
    model: Path = _MODEL_OPTION,
) -> None:
    """Decompress an archive. Needs the same model file that compressed it."""
    from nc.codec import Codec, CodecError, load_model, read_header

    codec = Codec(load_model(model))
    blob = source.read_bytes()
    start = time.perf_counter()
    try:
        data = codec.decompress(blob, progress=_progress_printer(read_header(blob).length, 1))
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


@data_app.command("novel")
def data_novel(
    dest: Path = typer.Option(Path("data"), help="Directory to put the novel in."),
) -> None:
    """Download Pride and Prejudice (Project Gutenberg, public domain) as an
    out-of-domain test set; keeps the book's text and checks it."""
    from nc.data import download_novel

    path = download_novel(dest)
    typer.echo(f"{path}: {path.stat().st_size:,} bytes, checksum ok")


@data_app.command("multi")
def data_multi(
    dest: Path = typer.Option(
        Path("data"), help="Directory holding enwik8; output goes in multi/."
    ),
) -> None:
    """Build the English, Hindi and Hinglish train, validation and test files.

    Needs enwik8 already in place. Downloads Hindi Wikipedia text, COMI-LINGUA
    and PHINC (about 310 MB in all) into raw/ the first time.
    """
    from nc.corpora import build_multi

    manifest = build_multi(dest, say=typer.echo)
    for name, entry in manifest.items():
        typer.echo(f"{name:<22} {entry['bytes']:>12,} bytes  {entry['sha256'][:12]}")


@app.command("bench")
def bench_command(
    spec: Path = typer.Argument(..., exists=True, dir_okay=False, help="Benchmark spec (YAML)."),
) -> None:
    """Run every compressor on every test set in the spec; write a CSV and a Markdown table."""
    from nc.bench import load_spec, run_bench, write_outputs

    loaded = load_spec(spec)
    # Neural measurements take up to an hour each; keep them between runs.
    cache = Path(loaded.out_dir) / f"{loaded.name}.neural.json"
    run = run_bench(loaded, say=typer.echo, cache_path=cache)
    csv_path, md_path = write_outputs(run, f"uv run nc bench {spec.as_posix()}")
    for note in run.skipped:
        typer.echo(f"incomplete: {note}")
    typer.echo(f"wrote {csv_path} and {md_path}")


@app.command("chunk-sweep")
def chunk_sweep_command(
    source: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="File to take bytes from."
    ),
    model: Path = _MODEL_OPTION,
    name: str = typer.Option(..., help="Label for these bytes, e.g. enwik8-test."),
    start: int = typer.Option(0, help="Byte offset into the file."),
    length: int = typer.Option(262144, help="Bytes to compress at each chunk size."),
    sizes: str = typer.Option("256,1024,4096,16384", help="Chunk sizes, comma separated."),
    batch_size: int = typer.Option(64),
    threads: int = typer.Option(1),
    out: Path = typer.Option(Path("results/chunk_size.csv"), help="CSV to write."),
) -> None:
    """Measure compression and speed at several chunk sizes on the same bytes."""
    from nc.bench import run_chunk_sweep, write_sweep_csv
    from nc.codec import load_model

    data = source.read_bytes()[start : start + length]
    rows = run_chunk_sweep(
        load_model(model),
        name,
        data,
        [int(s) for s in sizes.split(",")],
        batch_size=batch_size,
        threads=threads,
        say=typer.echo,
    )
    write_sweep_csv(rows, out)
    typer.echo(f"wrote {out}")


@app.command("export")
def export_command(
    model: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="A trained final.pt. Or a config .yaml: exports an UNTRAINED model of "
        "that shape, which is only good for timing.",
    ),
    out_dir: Path = typer.Argument(..., help="Folder for model.onnx and model.json."),
    full: bool = typer.Option(
        False, help="Also write full.onnx, the whole-window graph, to time against."
    ),
    keep: int | None = typer.Option(
        None, help="Bytes kept when the window fills (default: half the context)."
    ),
) -> None:
    """Export a model to ONNX for the browser demo."""
    from nc.codec import load_model
    from nc.export import export_full, write_web_model
    from nc.model import ByteTransformer

    if model.suffix in (".yaml", ".yml"):
        import torch

        from nc.train import load_config

        cfg = load_config(model)
        torch.manual_seed(cfg.seed)
        net = ByteTransformer(cfg.model).eval()
        typer.echo("untrained weights: for timing only")
        trained = False
    else:
        net = load_model(model)
        trained = True
    write_web_model(net, out_dir, trained=trained, keep=keep)
    size = (out_dir / "model.onnx").stat().st_size
    typer.echo(f"wrote {out_dir / 'model.onnx'} ({size:,} bytes, {net.num_parameters():,} params)")
    typer.echo(f"wrote {out_dir / 'model.json'}")
    if full:
        typer.echo(f"wrote {export_full(net, out_dir / 'full.onnx')}")


@app.command("web-vectors")
def web_vectors_command(
    out: Path = typer.Argument(
        Path("web/tests/fixtures/coder.json"), help="Where to write the JSON file."
    ),
) -> None:
    """Write the arithmetic coder's test vectors for the TypeScript port."""
    from nc.webvectors import write_vectors

    typer.echo(f"wrote {write_vectors(out)}")


@app.command("web-cost")
def web_cost_command(
    web_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Exported model."),
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="Text to code."),
    length: int = typer.Option(4096, help="Bytes to code, from --start."),
    start: int = typer.Option(0, help="Offset of the first byte."),
    keep: str = typer.Option("", help="Comma-separated keep values to compare, e.g. 256,128,64."),
) -> None:
    """Code a piece of a file the way the browser demo does, and report the size.

    Compares `keep` settings: fewer bytes kept at a window refill means fewer
    model steps and slightly worse compression.
    """
    from nc.export import web_cost

    with file.open("rb") as f:
        f.seek(start)
        data = f.read(length)
    keeps: list[int | None] = [int(k) for k in keep.split(",") if k] or [None]
    for k in keeps:
        size, _ = web_cost(web_dir, data, k)
        label = "default" if k is None else str(k)
        typer.echo(
            f"keep {label}: {len(data):,} -> {size:,} bytes ({8 * size / len(data):.3f} bits/byte)"
        )


@app.command("plots")
def plots_command(
    results: Path = typer.Option(Path("results"), help="Folder holding the CSVs and the plots."),
    log: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="A training log.csv to draw the loss curve from."
    ),
    references: bool = typer.Option(
        True,
        help="Draw gzip and xz on the main benchmark's English test set on the loss curve. "
        "Leave them off for a run validated on other text.",
    ),
) -> None:
    """Redraw every plot that has a CSV in the results folder."""
    from nc.plots import make_all

    made = make_all(results, log, references)
    for path in made:
        typer.echo(f"wrote {path}")
    if not made:
        typer.echo("nothing to draw: no CSVs found")


if __name__ == "__main__":
    app()
