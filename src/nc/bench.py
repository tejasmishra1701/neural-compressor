"""Benchmark: the neural compressor against standard compressors on the same bytes.

One spec file in, one CSV and one Markdown table out, so every number in the
write-up can be regenerated with a single command:

    uv run nc bench configs/bench.yaml

Rules this file enforces (build guide, section 7):
  * every compressor gets exactly the same bytes, at its strongest setting;
  * every result is round-tripped, and a failed round trip aborts the run;
  * the neural compressor is reported twice: the archive alone, and the
    archive plus the model file it cannot be decoded without.
"""

import bz2
import csv
import gzip
import hashlib
import json
import lzma
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import yaml
import zstandard

NEURAL = "nc (this project)"


@dataclass
class DataSet:
    name: str
    path: str
    start: int = 0  # byte offset into the file
    length: int | None = None  # bytes to take; None = to the end
    note: str = ""

    def load(self, root: Path) -> bytes:
        data = (root / self.path).read_bytes()
        end = None if self.length is None else self.start + self.length
        return data[self.start : end]


@dataclass
class BenchSpec:
    sets: list[DataSet]
    model: str | None = None  # path to final.pt; the neural rows are skipped without it
    # Several models in one table, as label -> path. `model` alone is the same
    # as one entry labelled "nc (this project)".
    models: dict[str, str] = field(default_factory=dict)
    chunk_size: int = 4096
    batch_size: int = 64
    threads: int = 1
    out_dir: str = "results"
    name: str = "bench"  # output file stem


def load_spec(path: str | Path) -> BenchSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    sets = [DataSet(**s) for s in raw.pop("sets", [])]
    if not sets:
        raise ValueError("benchmark spec lists no test sets")
    spec = BenchSpec(sets=sets, **raw)
    if spec.model is not None and spec.models:
        raise ValueError("give either model or models in a benchmark spec, not both")
    return spec


@dataclass
class Result:
    test_set: str
    original_bytes: int
    compressor: str
    compressed_bytes: int
    bits_per_byte: float
    compress_mb_s: float
    decompress_mb_s: float
    # Neural rows only: the archive plus the model file needed to decode it.
    with_model_bytes: int | None = None


Compress = Callable[[bytes], bytes]
Decompress = Callable[[bytes], bytes]


def baselines() -> dict[str, tuple[Compress, Decompress]]:
    """Standard compressors at their strongest settings."""
    zstd_d = zstandard.ZstdDecompressor()
    return {
        "gzip -9": (lambda d: gzip.compress(d, compresslevel=9), gzip.decompress),
        "bzip2 -9": (lambda d: bz2.compress(d, compresslevel=9), bz2.decompress),
        "zstd -19": (zstandard.ZstdCompressor(level=19).compress, zstd_d.decompress),
        "zstd --ultra -22": (zstandard.ZstdCompressor(level=22).compress, zstd_d.decompress),
        "xz -9e": (
            lambda d: lzma.compress(d, preset=9 | lzma.PRESET_EXTREME),
            lzma.decompress,
        ),
    }


def _best_time(fn: Callable[[], bytes], repeats: int) -> tuple[bytes, float]:
    """Run fn `repeats` times; return its result and the fastest wall-clock time."""
    best = float("inf")
    out = b""
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - start)
    return out, best


def _rate(n_bytes: int, seconds: float) -> float:
    return n_bytes / 1e6 / seconds if seconds > 0 else float("inf")


def _result(name: str, comp: str, data: bytes, packed: bytes, t_c: float, t_d: float) -> Result:
    n = len(data)
    return Result(
        test_set=name,
        original_bytes=n,
        compressor=comp,
        compressed_bytes=len(packed),
        bits_per_byte=len(packed) * 8 / n if n else 0.0,
        compress_mb_s=_rate(n, t_c),
        decompress_mb_s=_rate(n, t_d),
    )


def run_baselines(name: str, data: bytes, repeats: int = 3) -> list[Result]:
    results = []
    for comp, (compress, decompress) in baselines().items():
        packed, t_c = _best_time(lambda c=compress: c(data), repeats)
        unpacked, t_d = _best_time(lambda d=decompress, p=packed: d(p), repeats)
        if unpacked != data:
            raise RuntimeError(f"{comp} failed to round-trip {name}")
        results.append(_result(name, comp, data, packed, t_c, t_d))
    return results


def _progress(say: Callable[[str], None], what: str, total: int) -> Callable[[int], None]:
    """A codec progress callback that reports every tenth of the way, with an
    estimate of the time left, so a long pass is not silent for an hour."""
    start = time.perf_counter()
    state = {"done": 0, "next": 1}

    def report(n_bytes: int) -> None:
        state["done"] += n_bytes
        tenths = state["done"] * 10 // total
        if tenths >= state["next"]:
            elapsed = time.perf_counter() - start
            left = elapsed * (total - state["done"]) / state["done"]
            done = f"{tenths * 10}% after {elapsed / 60:.0f} min"
            say(f"    {what} {done}, about {left / 60:.0f} min left")
            state["next"] = tenths + 1

    return report


def run_neural(
    name: str,
    data: bytes,
    codec,
    model_bytes: int,
    label: str = NEURAL,
    cache: dict | None = None,
    say: Callable[[str], None] | None = None,
) -> Result:
    """Time the neural codec once each way (it is far too slow to repeat).

    With a cache, a measurement already made for exactly these bytes, this
    model and these settings is reused instead of spending an hour again.
    """
    key = ":".join(
        [
            codec.hash.hex(),
            hashlib.sha256(data).hexdigest(),
            str(codec.chunk_size),
            str(codec.batch_size),
            str(codec.threads),
        ]
    )
    if cache is not None and key in cache:
        size, t_c, t_d = cache[key]["bytes"], cache[key]["compress_s"], cache[key]["decompress_s"]
    else:
        # verify=False: the decompress below is the round-trip check, timed separately.
        on_c = _progress(say, "compress", len(data)) if say else None
        on_d = _progress(say, "decompress", len(data)) if say else None
        packed, t_c = _best_time(lambda: codec.compress(data, verify=False, progress=on_c), 1)
        unpacked, t_d = _best_time(lambda: codec.decompress(packed, progress=on_d), 1)
        if unpacked != data:
            raise RuntimeError(f"{label} failed to round-trip {name}")
        size = len(packed)
        if cache is not None:
            cache[key] = {
                "test_set": name,
                "model": label,
                "bytes": size,
                "compress_s": t_c,
                "decompress_s": t_d,
                "measured": date.today().isoformat(),
            }
    result = _result(name, label, data, b"\0" * size, t_c, t_d)
    result.with_model_bytes = size + model_bytes
    return result


def break_even_bytes(neural: Result, other: Result, model_bytes: int) -> float | None:
    """Input size at which archive + model file equals the other compressor's output.

    Assumes both keep their measured bits per byte at other sizes, which is a
    rough extrapolation. None if the neural rate is not better at all.
    """
    saved_per_byte = (other.bits_per_byte - neural.bits_per_byte) / 8
    return model_bytes / saved_per_byte if saved_per_byte > 0 else None


@dataclass
class ModelInfo:
    label: str
    path: str
    bytes: int
    hash: str
    parameters: int


@dataclass
class BenchRun:
    spec: BenchSpec
    results: list[Result]
    models: list[ModelInfo] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # human-readable notes

    @property
    def model_bytes(self) -> int | None:
        return self.models[0].bytes if self.models else None

    def is_neural(self, result: Result) -> bool:
        return result.with_model_bytes is not None


def run_bench(
    spec: BenchSpec,
    root: Path = Path("."),
    say: Callable[[str], None] = print,
    cache_path: Path | None = None,
) -> BenchRun:
    """Measure everything in the spec. `cache_path` keeps neural measurements
    between runs (see run_neural); it is rewritten after every new one."""
    run = BenchRun(spec=spec, results=[])
    wanted = dict(spec.models) if spec.models else ({NEURAL: spec.model} if spec.model else {})
    codecs = []
    if not wanted:
        run.skipped.append("no model given in the spec: neural rows not measured")
    for label, path in wanted.items():
        model_path = root / path
        if not model_path.exists():
            run.skipped.append(f"model file {path} not found: {label} rows not measured")
            continue
        # Imported here so a baselines-only benchmark does not load PyTorch.
        from nc.codec import Codec, load_model

        codec = Codec(
            load_model(model_path),
            chunk_size=spec.chunk_size,
            batch_size=spec.batch_size,
            threads=spec.threads,
        )
        info = ModelInfo(
            label=label,
            path=path,
            bytes=model_path.stat().st_size,
            hash=codec.hash.hex()[:12],
            parameters=codec.model.num_parameters(),
        )
        run.models.append(info)
        codecs.append((info, codec))

    cache: dict | None = None
    if cache_path is not None:
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    for test_set in spec.sets:
        data = test_set.load(root)
        if not data:
            raise ValueError(f"test set {test_set.name} is empty")
        say(f"{test_set.name}: {len(data):,} bytes")
        run.results += run_baselines(test_set.name, data)
        for info, codec in codecs:
            say(f"  {info.label} ...")
            before = len(cache) if cache is not None else 0
            run.results.append(
                run_neural(test_set.name, data, codec, info.bytes, info.label, cache, say)
            )
            if cache is not None and cache_path is not None and len(cache) != before:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(cache, indent=2) + "\n", encoding="utf-8", newline="\n"
                )
    return run


def write_csv(run: BenchRun, path: Path) -> None:
    columns = list(asdict(run.results[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in run.results:
            row = asdict(r)
            row["bits_per_byte"] = f"{r.bits_per_byte:.4f}"
            row["compress_mb_s"] = f"{r.compress_mb_s:.6f}"
            row["decompress_mb_s"] = f"{r.decompress_mb_s:.6f}"
            row["with_model_bytes"] = "" if r.with_model_bytes is None else r.with_model_bytes
            writer.writerow(row)


def _speed(mb_s: float) -> str:
    if mb_s >= 10:
        return f"{mb_s:,.0f} MB/s"
    if mb_s >= 0.1:
        return f"{mb_s:.2f} MB/s"
    return f"{mb_s * 1000:.2f} KB/s"


def to_markdown(run: BenchRun, command: str) -> str:
    spec = run.spec
    lines = [
        "# Benchmark",
        "",
        f"Generated on {date.today().isoformat()} by `{command}`. Do not edit by hand.",
        "",
        f"- Machine: {platform.processor() or platform.machine()}, {platform.system()}",
        "- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.",
    ]
    for m in run.models:
        lines.append(
            f"- Neural model {m.label}: `{m.path}`, {m.parameters:,} parameters, "
            f"{m.bytes:,} bytes on disk, hash `{m.hash}`."
        )
    if run.models:
        lines += [
            f"- Neural settings: chunk {spec.chunk_size}, batch {spec.batch_size}, "
            f"{spec.threads} thread(s), CPU, timed once. A measurement is kept and reused "
            "while the bytes, the model and these settings stay the same.",
            "- Neural archives decode only with their model file, on the machine that made them.",
        ]
    for note in run.skipped:
        lines.append(f"- **Incomplete:** {note}.")

    for test_set in spec.sets:
        rows = sorted(
            (r for r in run.results if r.test_set == test_set.name),
            key=lambda r: r.compressed_bytes,
        )
        lines += ["", f"## {test_set.name}", ""]
        source = f"`{test_set.path}`"
        if test_set.start or test_set.length is not None:
            source += f" from byte {test_set.start:,}"
        lines.append(f"{rows[0].original_bytes:,} bytes from {source}. {test_set.note}".rstrip())
        lines += [
            "",
            "| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r.compressor} | {r.compressed_bytes:,} | {r.bits_per_byte:.3f} | "
                f"{_speed(r.compress_mb_s)} | {_speed(r.decompress_mb_s)} |"
            )
        others = [r for r in rows if not run.is_neural(r)]
        best_other = min(others, key=lambda r: r.compressed_bytes)
        sizes = {m.label: m.bytes for m in run.models}
        for neural in (r for r in rows if run.is_neural(r)):
            who = neural.compressor if spec.models else "the neural result"
            lines += ["", f"Counting the model file, {who} is {neural.with_model_bytes:,} bytes."]
            point = break_even_bytes(neural, best_other, sizes[neural.compressor])
            if point is None:
                lines.append(
                    f"The best baseline ({best_other.compressor}) is smaller even without it."
                )
            else:
                lines.append(
                    f"At these rates the model file pays for itself against "
                    f"{best_other.compressor} at about {point / 1e6:,.0f} MB of input "
                    "(an extrapolation, not a measurement)."
                )
    return "\n".join(lines) + "\n"


def write_outputs(run: BenchRun, command: str, root: Path = Path(".")) -> tuple[Path, Path]:
    out_dir = root / run.spec.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{run.spec.name}.csv"
    md_path = out_dir / f"{run.spec.name}.md"
    write_csv(run, csv_path)
    md_path.write_text(to_markdown(run, command), encoding="utf-8", newline="\n")
    return csv_path, md_path


SWEEP_COLUMNS = [
    "test_set",
    "original_bytes",
    "chunk_size",
    "batch_size",
    "threads",
    "compressed_bytes",
    "bits_per_byte",
    "compress_kb_s",
    "decompress_kb_s",
]


def run_chunk_sweep(
    model,
    name: str,
    data: bytes,
    chunk_sizes: list[int],
    batch_size: int = 64,
    threads: int = 1,
    say: Callable[[str], None] = print,
) -> list[dict]:
    """Compress the same bytes at several chunk sizes; one row per size.

    Small chunks mean more chunks side by side (faster) and more bytes coded
    with little context (worse ratio). This measures that trade-off.
    """
    from nc.codec import Codec

    # One throwaway pass first, so the first size measured does not pay for start-up.
    Codec(model, chunk_size=64, batch_size=batch_size, threads=threads).compress(
        data[:256], verify=False
    )
    rows = []
    for chunk_size in chunk_sizes:
        codec = Codec(model, chunk_size=chunk_size, batch_size=batch_size, threads=threads)
        packed, t_c = _best_time(lambda c=codec: c.compress(data, verify=False), 1)
        unpacked, t_d = _best_time(lambda c=codec, p=packed: c.decompress(p), 1)
        if unpacked != data:
            raise RuntimeError(f"round trip failed at chunk size {chunk_size}")
        row = {
            "test_set": name,
            "original_bytes": len(data),
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "threads": threads,
            "compressed_bytes": len(packed),
            "bits_per_byte": f"{len(packed) * 8 / len(data):.4f}",
            "compress_kb_s": f"{len(data) / 1e3 / t_c:.3f}",
            "decompress_kb_s": f"{len(data) / 1e3 / t_d:.3f}",
        }
        say(f"chunk {chunk_size:>6}: {row['bits_per_byte']} bits/byte, {row['compress_kb_s']} KB/s")
        rows.append(row)
    return rows


def write_sweep_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SWEEP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
