"""Byte datasets: load a file as bytes, split it, and draw random training crops."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


def load_bytes(path: str | Path) -> Tensor:
    """Read a file as a 1-D uint8 tensor, one element per byte."""
    raw = Path(path).read_bytes()
    # bytearray gives torch a writable buffer to wrap; the tensor owns no copy beyond it.
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8)


@dataclass
class Splits:
    train: Tensor
    val: Tensor
    test: Tensor


def split_bytes(data: Tensor, val_fraction: float, test_fraction: float) -> Splits:
    """Contiguous split: train first, then validation, then test.

    Contiguous (not shuffled) matters: shuffled crops of one document would put
    near-identical text on both sides of the line and make validation look
    better than it is. For enwik8, 0.05 and 0.05 give the standard 90/5/5 MB.
    """
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")
    n = data.numel()
    n_val = int(n * val_fraction)
    n_test = int(n * test_fraction)
    n_train = n - n_val - n_test
    return Splits(
        train=data[:n_train],
        val=data[n_train : n_train + n_val],
        test=data[n_train + n_val :],
    )


def get_batch(
    data: Tensor,
    batch_size: int,
    context: int,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Draw `batch_size` random crops of context + 1 bytes.

    Returns (x, y), each (batch_size, context). y is x shifted left by one byte,
    so y[:, t] is the byte that follows x[:, : t + 1]: every position in the
    crop is a training example for "predict the next byte".
    """
    if data.numel() < context + 1:
        raise ValueError(f"need at least {context + 1} bytes, got {data.numel()}")
    starts = torch.randint(0, data.numel() - context, (batch_size,), generator=generator)
    offsets = torch.arange(context + 1)
    crops = data[starts[:, None] + offsets[None, :]].long()
    return crops[:, :-1].to(device), crops[:, 1:].to(device)


def fetch(url: str, dest: Path, size: int | None = None, done=None) -> Path:
    """Download url to dest, resuming a partial file instead of starting again.

    The file is complete when it has `size` bytes, or when `done()` says so.
    Slow servers drop connections; each retry asks only for the missing tail.
    """
    import urllib.error
    import urllib.request

    def complete() -> bool:
        if not dest.exists():
            return False
        return done() if done is not None else dest.stat().st_size == size

    dest.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(200):
        if complete():
            return dest
        have = dest.stat().st_size if dest.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = response.status == 206
                with dest.open("ab" if resumed else "wb") as f:
                    while chunk := response.read(1 << 16):
                        f.write(chunk)
        except urllib.error.HTTPError as err:
            if err.code != 416:  # 416 = nothing left to fetch
                raise
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            continue  # stalled or dropped connection: reconnect and resume
    if complete():
        return dest
    raise RuntimeError(f"could not finish downloading {url}")


ENWIK8_URL = "https://mattmahoney.net/dc/enwik8.zip"
ENWIK8_SIZE = 100_000_000  # the first 10^8 bytes of an English Wikipedia dump
ENWIK8_SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"


def download_enwik8(dest_dir: str | Path = "data") -> Path:
    """Fetch and unpack enwik8 into dest_dir, resuming a partial download if one exists.

    The standard split is by position: first 90 MB train, next 5 MB validation,
    last 5 MB test, which split_bytes(data, 0.05, 0.05) reproduces exactly.
    """
    import hashlib
    import zipfile

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "enwik8"
    if target.exists() and target.stat().st_size == ENWIK8_SIZE:
        return target

    archive = dest_dir / "enwik8.zip"
    if not (archive.exists() and zipfile.is_zipfile(archive)):
        fetch(ENWIK8_URL, archive, done=lambda: zipfile.is_zipfile(archive))

    with zipfile.ZipFile(archive) as z:
        z.extract("enwik8", dest_dir)
    data = target.read_bytes()
    if len(data) != ENWIK8_SIZE or hashlib.sha256(data).hexdigest() != ENWIK8_SHA256:
        target.unlink()
        raise RuntimeError("enwik8 failed its size or checksum check; delete the zip and retry")
    return target
