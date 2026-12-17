"""Plots for the write-up, each drawn from a CSV that a command produced.

    uv run nc plots                      # everything that has data in results/
    uv run nc plots --log runs/small-en/log.csv

Nothing here measures anything: a plot can always be redrawn from its CSV.
"""

import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#b8b8b8"  # the comparison compressors: context, not the subject
SERIES_1 = "#257de0"  # blue: this project / the raw weights
SERIES_2 = "#f47230"  # orange: the EMA weights


def _style(ax: Axes) -> None:
    """Quiet frame: no box, light grid behind the data, secondary-colour ticks."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.set_axisbelow(True)


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_loss_curve(
    log_csv: Path, out: Path, title: str, references: dict[str, float] | None = None
) -> Path:
    """Validation loss in bits per byte against training step.

    `references` draws labelled horizontal lines, e.g. {"xz -9e": 2.24}, so the
    curve can be read as "when did the model pass each compressor".
    """
    rows = _read(log_csv)
    if not rows:
        raise ValueError(f"{log_csv} has no evaluation rows yet")
    steps = [int(r["step"]) for r in rows]
    raw = [float(r["val_bpb"]) for r in rows]
    ema = [float(r["val_bpb_ema"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot(steps, raw, color=SERIES_1, linewidth=2, label="validation")
    ax.plot(steps, ema, color=SERIES_2, linewidth=2, label="validation, averaged weights (EMA)")
    for name, value in (references or {}).items():
        ax.axhline(value, color=NEUTRAL, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(
            f"{name}  {value:.2f}",
            xy=(steps[-1], value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=TEXT_SECONDARY,
        )
    ax.set_xlabel("training step", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel("bits per byte", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylim(bottom=0)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    return _save(fig, out)


def plot_bench(bench_csv: Path, out: Path) -> Path:
    """One panel per test set: bits per byte for every compressor, smallest at the top."""
    rows = _read(bench_csv)
    if not rows:
        raise ValueError(f"{bench_csv} has no rows")
    sets = list(dict.fromkeys(r["test_set"] for r in rows))  # file order, no duplicates
    # One colour per model, the same in every panel; at most two models.
    models = list(dict.fromkeys(r["compressor"] for r in rows if r["with_model_bytes"]))
    if len(models) > 2:
        raise ValueError("the benchmark plot colours at most two models")
    model_colors = dict(zip(models, (SERIES_1, SERIES_2), strict=False))
    most = max(sum(r["test_set"] == s for r in rows) for s in sets)

    fig, axes = plt.subplots(
        len(sets), 1, figsize=(8, 0.42 * most * len(sets) + 1.1 * len(sets)), facecolor=SURFACE
    )
    axes = [axes] if len(sets) == 1 else list(axes)
    # One shared scale so panels can be compared with each other.
    limit = max(float(r["bits_per_byte"]) for r in rows) * 1.32
    for ax, name in zip(axes, sets, strict=True):
        group = sorted(
            (r for r in rows if r["test_set"] == name), key=lambda r: float(r["bits_per_byte"])
        )
        labels = [r["compressor"] for r in group]
        values = [float(r["bits_per_byte"]) for r in group]
        # Rows with a model file to count are this project's; the rest are context.
        colors = [model_colors.get(r["compressor"], NEUTRAL) for r in group]
        _style(ax)
        ax.barh(labels, values, color=colors, height=0.62)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.tick_params(axis="y", labelsize=10, labelcolor=TEXT)
        for y, (value, row) in enumerate(zip(values, group, strict=True)):
            ax.text(
                value,
                y,
                f"  {value:.2f}   ({int(row['compressed_bytes']):,} bytes)",
                va="center",
                fontsize=9,
                color=TEXT,
            )
        size = int(group[0]["original_bytes"])
        ax.set_title(f"{name}  ({size:,} bytes)", color=TEXT, fontsize=11, loc="left")
    axes[-1].set_xlabel("bits per byte (lower is better)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout(h_pad=1.6)
    return _save(fig, out)


def plot_chunk_sweep(sweep_csv: Path, out: Path) -> Path:
    """Compression and speed against chunk size: two panels, one measure each."""
    rows = _read(sweep_csv)
    if not rows:
        raise ValueError(f"{sweep_csv} has no rows")
    sizes = [int(r["chunk_size"]) for r in rows]
    bpb = [float(r["bits_per_byte"]) for r in rows]
    speed = [float(r["compress_kb_s"]) for r in rows]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, facecolor=SURFACE)
    for ax, values, label, fmt in (
        (top, bpb, "bits per byte", "{:.3f}"),
        (bottom, speed, "compress speed, KB/s", "{:.1f}"),
    ):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.plot(sizes, values, color=SERIES_1, linewidth=2, marker="o", markersize=6)
        for x, v in zip(sizes, values, strict=True):
            ax.annotate(
                fmt.format(v),
                xy=(x, v),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
            )
        ax.set_ylabel(label, color=TEXT_SECONDARY, fontsize=10)
        ax.set_ylim(0, max(values) * 1.25)
    bottom.set_xscale("log", base=2)
    bottom.set_xticks(sizes)
    bottom.set_xticklabels([f"{s:,}" for s in sizes])
    bottom.minorticks_off()
    bottom.set_xlabel("chunk size, bytes", color=TEXT_SECONDARY, fontsize=10)
    n = int(rows[0]["original_bytes"])
    top.set_title(
        f"Compression and speed against chunk size  ({n:,} bytes of {rows[0]['test_set']})",
        color=TEXT,
        fontsize=12,
        loc="left",
    )
    fig.tight_layout()
    return _save(fig, out)


def make_all(
    results: Path = Path("results"), log: Path | None = None, references: bool = True
) -> list[Path]:
    """Draw every plot whose CSV exists. A training log, if given, is copied
    into results/ first so the loss curve can be redrawn without the run folder.

    The loss curve's reference lines are gzip and xz on the main benchmark's first
    test set (English). They only mean something for a run validated on the same
    kind of text, so `references=False` leaves them off (e.g. for small-multi)."""
    made = []
    lines: dict[str, float] = {}
    bench_csv = results / "bench.csv"
    for table in sorted(results.glob("bench*.csv")):
        made.append(plot_bench(table, table.with_suffix(".png")))
    if references and bench_csv.exists():
        first_set = _read(bench_csv)[0]["test_set"]
        for r in _read(bench_csv):
            if r["test_set"] == first_set and r["compressor"] in ("gzip -9", "xz -9e"):
                lines[f"{r['compressor']} on {first_set}"] = float(r["bits_per_byte"])
    if (results / "chunk_size.csv").exists():
        made.append(plot_chunk_sweep(results / "chunk_size.csv", results / "chunk_size.png"))
    if log is not None:
        name = log.parent.name
        kept = results / f"loss_{name}.csv"
        results.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, kept)
        made.append(
            plot_loss_curve(
                kept,
                results / f"loss_{name}.png",
                f"{name}: validation loss as a compression rate",
                lines,
            )
        )
    return made
