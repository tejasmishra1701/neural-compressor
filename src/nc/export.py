"""Export a trained model to ONNX for the browser demo.

    uv run nc export runs/<name>/final.pt web/public/model

writes `model.onnx` (one self-contained file) and `model.json` (its shape and
fingerprint). The browser runs the graph with onnxruntime-web.

What is exported is one *step*, not the whole forward pass. The obvious export
(bytes in, logits for every position out; `export_full`) makes the browser
redo the whole window for every byte. The step graph does what stepper.py
does: it takes one new byte plus the attention keys and values of the bytes
before it, and returns the logits for the next byte plus that byte's own key
and value. The page keeps the keys and values between calls.

ONNX graphs are easiest to run when every tensor has a fixed shape, so the
step graph always receives the full-size stores (room for `context` positions)
and a position number. Slots after that position hold stale or zero data, and
a mask stops the new byte from attending to them.

Browser archives are not interchangeable with `nc compress` archives: a
different runtime rounds differently. They do not need to be; the page encodes
and decodes with the same session.
"""

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from nc.codec import model_hash
from nc.model import Block, ByteTransformer

if TYPE_CHECKING:
    import numpy as np

TINY = 1e-30  # attention weights below this become exactly zero (see StepModule)
FORMAT = 1  # bump when the step graph's inputs, outputs or window policy change


class StepModule(nn.Module):
    """One byte of incremental inference with fixed shapes (batch of one).

    Shapes: L layers, H heads, T = context, D = head width (d_model / H).

    Inputs
      token   (1,)  int64   the new byte
      pos     (1,)  int64   its position in the window, 0..T-1
      keys    (L, H, T, D)  attention keys of positions 0..pos-1 (rest ignored)
      values  (L, H, T, D)  attention values, likewise
    Outputs
      logits  (256,)        scores for the byte that follows
      new_keys    (L, H, D) this byte's key in each layer; the caller stores it
      new_values  (L, H, D)   at [:, :, pos] before the next call
    """

    def __init__(self, model: ByteTransformer) -> None:
        super().__init__()
        self.model = model
        self.n_heads = model.cfg.n_heads
        self.head_dim = model.cfg.d_model // model.cfg.n_heads
        self.context = model.cfg.context

    def forward(
        self, token: Tensor, pos: Tensor, keys: Tensor, values: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        m = self.model
        H, D = self.n_heads, self.head_dim
        # (T,): slots that hold nothing yet for this byte, `pos` itself included.
        # The new byte's own key and value are not in the stores; they are
        # handled separately below, which avoids rewriting the stores each step.
        hidden = torch.arange(self.context) >= pos
        x = m.tok_emb(token) + m.pos_emb(pos)  # (1, C)
        new_keys, new_values = [], []
        for i, block in enumerate(m.blocks):
            assert isinstance(block, Block)
            q, k, v = block.attn.qkv(block.norm1(x)).split(H * D, dim=1)
            q, k, v = q.view(H, D), k.view(H, D), v.view(H, D)
            new_keys.append(k)
            new_values.append(v)
            # One query against every stored key: (H, T, D) @ (H, D, 1) -> (H, T).
            old = (keys[i] @ q[:, :, None]).squeeze(2)
            old = torch.where(hidden, torch.full_like(old, -torch.inf), old)
            # The byte also attends to itself: its query against its own key.
            own = (q * k).sum(dim=1, keepdim=True)  # (H, 1)
            # Softmax over the T stored slots plus itself, as one row of T + 1.
            weights = torch.softmax(torch.cat([old, own], dim=1) / math.sqrt(D), dim=1)
            # A trained model gives slots it does not care about weights like
            # 1e-40. Floats that small ("denormal") are computed many times
            # slower than ordinary ones in WebAssembly. Anything under 1e-30 is
            # set to exactly zero: far too small to change the result.
            weights = torch.where(weights < TINY, torch.zeros_like(weights), weights)
            # Weighted average of the values: stored ones, plus its own.
            y = (weights[:, None, :-1] @ values[i]).squeeze(1) + weights[:, -1:] * v  # (H, D)
            x = x + block.attn.proj(y.reshape(1, H * D))
            x = x + block.mlp(block.norm2(x))
        logits = m.head(m.norm_f(x))[0]
        return logits, torch.stack(new_keys), torch.stack(new_values)


def _export(module: nn.Module, args: tuple[Any, ...], out: Path, ins: list[str], outs: list[str]):
    out.parent.mkdir(parents=True, exist_ok=True)
    # external_data=False keeps the weights inside the .onnx file, so the
    # browser has one file to fetch. verbose=False: the exporter's progress
    # lines contain emoji, which a Windows console may be unable to print.
    torch.onnx.export(
        module.eval(),
        args,
        str(out),
        input_names=ins,
        output_names=outs,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    return out


def export_step(model: ByteTransformer, out: Path) -> Path:
    """Write the one-byte step graph (see StepModule)."""
    cfg = model.cfg
    if cfg.context < 2:
        raise ValueError("context must be at least 2 for incremental stepping")
    shape = (cfg.n_layers, cfg.n_heads, cfg.context, cfg.d_model // cfg.n_heads)
    args = (
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(shape),
        torch.zeros(shape),
    )
    return _export(
        StepModule(model),
        args,
        out,
        ["token", "pos", "keys", "values"],
        ["logits", "new_keys", "new_values"],
    )


def export_full(model: ByteTransformer, out: Path) -> Path:
    """Write the plain forward pass at a fixed length: tokens (1, context) ->
    logits (1, context, 256). Kept to measure against the step graph."""
    args = (torch.zeros((1, model.cfg.context), dtype=torch.long),)
    return _export(model, args, out, ["tokens"], ["logits"])


def write_web_model(
    model: ByteTransformer, out_dir: Path, trained: bool = True, keep: int | None = None
) -> Path:
    """Write model.onnx and model.json into `out_dir`, the folder the page loads.

    `trained=False` marks weights that were never trained (exported for timing),
    so the page can say its sizes mean nothing.

    `keep` is how many of the newest bytes survive when the window fills
    (default: half the context, as in stepper.py). Refilling re-feeds those
    bytes, so a smaller `keep` is faster and compresses a little worse. It is
    part of the format: both directions read it from model.json."""
    cfg = model.cfg
    keep = cfg.context // 2 if keep is None else keep
    if not 0 <= keep < cfg.context:
        raise ValueError(f"keep must be from 0 to context - 1, got {keep}")
    onnx_path = export_step(model, out_dir / "model.onnx")
    meta = {
        "format": FORMAT,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_model": cfg.d_model,
        "head_dim": cfg.d_model // cfg.n_heads,
        "context": cfg.context,
        "keep": keep,
        "parameters": model.num_parameters(),
        "hash": model_hash(model).hex(),
        "onnx_bytes": onnx_path.stat().st_size,
        "trained": trained,
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


class OnnxStepper:
    """The browser's procedure, in Python, on the exported files.

    This is the specification the TypeScript in web/ follows, and what the
    tests check against PyTorch. Window policy, same as stepper.py: when all
    `context` slots are full, keep the newest `keep` bytes (model.json; half
    the context by default) and feed those again from position 0. Their logits
    are thrown away; only their keys and values are wanted.
    """

    def __init__(self, web_dir: Path, keep: int | None = None) -> None:
        import numpy as np
        import onnxruntime as ort  # dev dependency: only tests and checks need it

        self.np = np
        meta = json.loads((web_dir / "model.json").read_text(encoding="utf-8"))
        if meta["format"] != FORMAT:
            raise ValueError(f"model.json format {meta['format']}, expected {FORMAT}")
        self.context: int = meta["context"]
        self.keep: int = meta["keep"] if keep is None else keep
        shape = (meta["n_layers"], meta["n_heads"], self.context, meta["head_dim"])
        self.keys = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.tokens: list[int] = []  # the bytes currently in the window
        self.session = ort.InferenceSession(
            str(web_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def _step(self, token: int, pos: int) -> "np.ndarray":
        np = self.np
        logits, k, v = self.session.run(
            None,
            {
                "token": np.array([token], dtype=np.int64),
                "pos": np.array([pos], dtype=np.int64),
                "keys": self.keys,
                "values": self.values,
            },
        )
        self.keys[:, :, pos] = k
        self.values[:, :, pos] = v
        return np.asarray(logits)

    def feed(self, token: int) -> "np.ndarray":
        """Append one byte; returns the 256 logits for the byte that follows."""
        if len(self.tokens) == self.context:
            kept = self.tokens[self.context - self.keep :]
            self.tokens = []
            for t in kept:
                self._step(t, len(self.tokens))
                self.tokens.append(t)
        logits = self._step(token, len(self.tokens))
        self.tokens.append(token)
        return logits


def web_cost(web_dir: Path, data: bytes, keep: int | None = None) -> tuple[int, list[float]]:
    """Code `data` the way the page does, in Python: (payload bytes, bits per byte).

    Used to choose `keep` and to cross-check the page. The payload size will
    not match the browser's to the byte: the two runtimes round differently.
    """
    from nc.cdf import logits_to_cum, symbol_bits
    from nc.codec import PRIME
    from nc.coder import Encoder

    stepper = OnnxStepper(web_dir, keep)
    enc = Encoder()
    bits = []
    token = PRIME
    for byte in data:
        cum = logits_to_cum(torch.from_numpy(stepper.feed(token)))
        enc.encode(cum, byte)
        bits.append(symbol_bits(cum, byte))
        token = byte
    return len(enc.finish()), bits
