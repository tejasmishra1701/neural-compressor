"""Training loop with checkpoints and exact resume.

One run = one YAML config. Everything needed to continue a stopped run
(weights, EMA weights, optimizer state, step count, random state) goes into a
single checkpoint file, because free GPU sessions end without warning.
"""

import copy
import csv
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch
import yaml
from torch import Tensor

from nc.data import get_batch, load_bytes, split_bytes
from nc.model import ByteTransformer, ModelConfig, loss_nats, nats_to_bits

LOG_COLUMNS = ["step", "elapsed_s", "lr", "train_bpb", "val_bpb", "val_bpb_ema"]


@dataclass
class TrainConfig:
    name: str = "run"
    data_path: str = ""
    # Contiguous split fractions. If the validation part is too small to draw a
    # crop from (as in overfitting runs with 0.0), evaluation uses the training bytes.
    val_fraction: float = 0.05
    test_fraction: float = 0.05
    # Several corpora at once (the multilingual model): files that are already
    # split, given explicitly. When train_paths is set it replaces data_path and
    # the fractions; the files are joined end to end, so a random crop lands in
    # each corpus in proportion to its size in bytes.
    train_paths: list[str] = field(default_factory=list)
    val_paths: list[str] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)

    batch_size: int = 32
    max_steps: int = 1000
    lr: float = 1e-3  # peak learning rate
    min_lr_ratio: float = 0.1  # cosine decays to this fraction of the peak
    warmup_fraction: float = 0.02
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    ema_decay: float = 0.999

    log_interval: int = 50
    eval_interval: int = 200
    eval_batches: int = 20
    checkpoint_interval: int = 1000  # steps
    checkpoint_minutes: float = 10.0  # and also by wall clock, whichever comes first

    seed: int = 0
    amp: bool = False  # mixed precision; keep false on the GTX 1650 (NaN in half precision)
    device: str = "auto"
    # CPU threads for training; 0 keeps PyTorch's default. Tiny models run several
    # times faster with 1, because thread hand-off costs more than the maths.
    threads: int = 0
    out_dir: str = "runs"

    def __post_init__(self) -> None:
        # PyYAML reads "1e-3" (no decimal point) as a string; coerce by declared type.
        for f in fields(self):
            if f.type in (float, int):
                setattr(self, f.name, f.type(getattr(self, f.name)))

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name


def load_train_val(cfg: TrainConfig) -> tuple[Tensor, Tensor]:
    """The bytes to train on and the bytes to evaluate on.

    If there is no usable validation data, evaluation falls back to the
    training bytes (the same object, so callers can tell).
    """
    if cfg.train_paths:
        # A crop can straddle the join between two files; with a handful of
        # joins in hundreds of megabytes that is too rare to matter.
        train = torch.cat([load_bytes(p) for p in cfg.train_paths])
        val = torch.cat([load_bytes(p) for p in cfg.val_paths]) if cfg.val_paths else train
    else:
        splits = split_bytes(load_bytes(cfg.data_path), cfg.val_fraction, cfg.test_fraction)
        train, val = splits.train, splits.val
    return train, (val if val.numel() >= cfg.model.context + 1 else train)


def _read_config_dict(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("base", None)
    if base is None:
        return raw
    # `base: other.yaml` (path relative to this file) loads that config first;
    # the keys in this file then override it. Used by the learning-rate sweep.
    merged = _read_config_dict(path.parent / base)
    model = {**merged.get("model", {}), **raw.pop("model", {})}
    merged.update(raw)
    if model:
        merged["model"] = model
    return merged


def load_config(path: str | Path) -> TrainConfig:
    raw = _read_config_dict(Path(path))
    model = ModelConfig(**raw.pop("model", {}))
    return TrainConfig(model=model, **raw)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate for a given step: linear warm-up, then cosine decay.

    Warm-up: the first updates come from random weights and are unreliable, so
    start with tiny steps. Cosine decay: take smaller steps as training settles.
    It is a pure function of the step, so resuming needs no scheduler state.
    """
    warmup = max(1, round(cfg.warmup_fraction * cfg.max_steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.max_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def param_groups(model: ByteTransformer, weight_decay: float) -> list[dict]:
    """Weight decay on weight matrices only; not on biases, norms or embeddings.

    Decay pulls weights towards zero as a regulariser. That makes sense for the
    matrices that mix features, but not for biases and norm scales (1-D), nor
    for embedding tables, where each row is updated only when its byte appears.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        is_embedding = name in ("tok_emb.weight", "pos_emb.weight")
        (no_decay if p.dim() < 2 or is_embedding else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.no_grad()
def update_ema(ema: ByteTransformer, model: ByteTransformer, decay: float, step: int) -> None:
    """Exponential moving average of the weights: ema = d * ema + (1 - d) * current.

    The average of recent weights is often a slightly better model than the
    latest weights, which jitter from batch to batch. Early on, a decay of 0.999
    would leave the average stuck near the random initial weights, so the decay
    ramps up from small values.
    """
    d = min(decay, (1 + step) / (10 + step))
    for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
        p_ema.lerp_(p, 1.0 - d)


@torch.no_grad()
def evaluate(model: ByteTransformer, data: Tensor, cfg: TrainConfig, device: torch.device) -> float:
    """Mean loss in bits per byte over a fixed set of crops (same crops every call)."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(cfg.seed + 1)  # separate from the training stream
    total = 0.0
    for _ in range(cfg.eval_batches):
        x, y = get_batch(data, cfg.batch_size, cfg.model.context, gen, device)
        total += loss_nats(model(x), y).item()
    model.train(was_training)
    return nats_to_bits(total / cfg.eval_batches)


@dataclass
class TrainResult:
    step: int  # steps completed in total, across resumes
    finished: bool  # reached max_steps
    losses: list[float]  # training loss in nats for each step run in this call
    seconds: float  # wall-clock time spent in the training loop in this call
    val_bpb: float | None
    val_bpb_ema: float | None
    checkpoint_path: Path
    final_path: Path | None  # exported best weights, written when finished


def _save_atomic(obj: dict, path: Path) -> None:
    # Write to a temporary file and rename, so a session dying mid-write cannot
    # leave a half-written checkpoint in place of the last good one.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _trim_log(log_path: Path, last_step: int) -> None:
    """Drop log rows past the checkpoint being resumed, so steps are not listed twice."""
    if not log_path.exists():
        return
    with log_path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= last_step]
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(
    cfg: TrainConfig,
    resume: bool = True,
    stop_after_steps: int | None = None,
    max_minutes: float | None = None,
    quiet: bool = False,
) -> TrainResult:
    """Run (or continue) training.

    stop_after_steps and max_minutes end this call early with a checkpoint, the
    way a session limit would; calling train() again with resume=True continues.
    """

    def say(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    device = resolve_device(cfg.device)
    if cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    use_amp = cfg.amp and device.type == "cuda"
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "latest.pt"
    log_path = run_dir / "log.csv"

    train_data, val_data = load_train_val(cfg)
    val_on_train = val_data is train_data

    torch.manual_seed(cfg.seed)
    batch_gen = torch.Generator().manual_seed(cfg.seed)
    model = ByteTransformer(cfg.model).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    step = 0
    elapsed_before = 0.0  # seconds of training done by earlier calls of this run
    since_eval: list[float] = []  # training losses since the last evaluation
    val_bpb: float | None = None
    val_bpb_ema: float | None = None
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ckpt["config"]["model"] != asdict(cfg.model):
            raise ValueError(
                f"checkpoint in {run_dir} was made with a different model config; "
                "use a new run name or pass resume=False"
            )
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        batch_gen.set_state(ckpt["batch_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda" and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        step = ckpt["step"]
        elapsed_before = ckpt["elapsed_s"]
        since_eval = ckpt["since_eval"]
        val_bpb, val_bpb_ema = ckpt["val_bpb"], ckpt["val_bpb_ema"]
        _trim_log(log_path, step)
        say(f"resumed {cfg.name} from step {step}")
    else:
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_COLUMNS)

    def save_checkpoint() -> None:
        _save_atomic(
            {
                "step": step,
                "elapsed_s": elapsed_before + time.perf_counter() - start_time,
                "since_eval": since_eval,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "batch_rng": batch_gen.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "config": asdict(cfg),
                "val_bpb": val_bpb,
                "val_bpb_ema": val_bpb_ema,
            },
            ckpt_path,
        )

    say(
        f"{cfg.name}: {model.num_parameters():,} parameters on {device}, "
        f"{train_data.numel():,} training bytes"
        + (", evaluating on the training bytes" if val_on_train else "")
    )

    model.train()
    losses: list[float] = []
    start_time = last_ckpt_time = time.perf_counter()
    steps_this_call = 0

    while step < cfg.max_steps:
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, cfg.model.context, batch_gen, device)
        with torch.autocast(device.type, enabled=use_amp):
            loss = loss_nats(model(x), y)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Cap the gradient's overall length so one odd batch cannot throw the weights far off.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        update_ema(ema, model, cfg.ema_decay, step)

        step += 1
        steps_this_call += 1
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"loss became {loss_value} at step {step}")
        losses.append(loss_value)
        since_eval.append(loss_value)
        now = time.perf_counter()

        if step % cfg.log_interval == 0:
            rate = steps_this_call / (now - start_time)
            say(
                f"step {step:>6}/{cfg.max_steps}  train {nats_to_bits(loss_value):.3f} bpb  "
                f"lr {lr:.2e}  {rate:.1f} steps/s"
            )

        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_bpb = evaluate(model, val_data, cfg, device)
            val_bpb_ema = evaluate(ema, val_data, cfg, device)
            train_bpb = nats_to_bits(sum(since_eval) / len(since_eval))
            since_eval = []
            with log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [
                        step,
                        f"{elapsed_before + now - start_time:.1f}",
                        f"{lr:.6g}",
                        f"{train_bpb:.4f}",
                        f"{val_bpb:.4f}",
                        f"{val_bpb_ema:.4f}",
                    ]
                )
            say(f"step {step:>6}  val {val_bpb:.4f} bpb  val(ema) {val_bpb_ema:.4f} bpb")

        out_of_steps = stop_after_steps is not None and steps_this_call >= stop_after_steps
        out_of_time = max_minutes is not None and (now - start_time) >= max_minutes * 60
        due = (
            step % cfg.checkpoint_interval == 0
            or (now - last_ckpt_time) >= cfg.checkpoint_minutes * 60
        )
        if due or out_of_steps or out_of_time or step == cfg.max_steps:
            save_checkpoint()
            last_ckpt_time = time.perf_counter()
        if out_of_steps or out_of_time:
            say(f"stopping early at step {step}; resume to continue")
            break

    finished = step >= cfg.max_steps
    final_path: Path | None = None
    if finished and val_bpb is not None and val_bpb_ema is not None:
        # Ship whichever set of weights did better on validation.
        use_ema = val_bpb_ema < val_bpb
        final_path = run_dir / "final.pt"
        _save_atomic(
            {
                "model": (ema if use_ema else model).state_dict(),
                "model_config": asdict(cfg.model),
                "weights": "ema" if use_ema else "raw",
                "val_bpb": min(val_bpb, val_bpb_ema),
                "step": step,
            },
            final_path,
        )
        say(f"finished: saved {'EMA' if use_ema else 'raw'} weights to {final_path}")

    return TrainResult(
        step=step,
        finished=finished,
        losses=losses,
        seconds=time.perf_counter() - start_time,
        val_bpb=val_bpb,
        val_bpb_ema=val_bpb_ema,
        checkpoint_path=ckpt_path,
        final_path=final_path,
    )


def time_steps(cfg: TrainConfig, steps: int = 200) -> float:
    """Run a few real training steps and return steps per second.

    Used to size a run before starting it: measure, then set max_steps so the
    run fits the session with time to spare. Nothing is kept from the trial.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        never = 10**12
        trial = replace(
            cfg,
            out_dir=tmp,
            max_steps=max(cfg.max_steps, steps + 1),
            log_interval=never,
            eval_interval=never,
            checkpoint_interval=never,
            checkpoint_minutes=1e9,
        )
        result = train(trial, resume=False, stop_after_steps=steps, quiet=True)
    return steps / result.seconds
