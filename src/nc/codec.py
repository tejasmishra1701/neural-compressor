"""Neural compression: the transformer predicts each byte, the coder stores it.

This is the simplest correct version (Phase 3): the whole input is one chunk,
coded one byte at a time, with a full forward pass of the model per byte, on
CPU. It is slow on purpose. Speed comes in Phase 5, and every faster version
must still produce exactly what this one does.

The loop is the same shape as the order-0 compressor:

    table = predict(bytes so far)      # model + cdf.py
    code the next byte with table      # coder.py
    append the byte to "bytes so far"

The decoder runs the identical loop; it can, because after decoding a byte it
knows exactly what the encoder knew at that point.

File layout (version 1):

    magic "NCZ1" | version | device | flags | model hash (16 bytes) | original length
    payload (arithmetic-coded bytes)
    crc32 of the original data
"""

import hashlib
import struct
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from nc.cdf import logits_to_cum, symbol_bits
from nc.coder import Decoder, Encoder
from nc.model import ByteTransformer, ModelConfig

MAGIC = b"NCZ1"
VERSION = 1
DEVICE_CPU = 0

_HEADER = struct.Struct("<4sBBH16sQ")  # magic, version, device, flags, model hash, length
_TRAILER = struct.Struct("<I")  # crc32
HEADER_SIZE = _HEADER.size
TRAILER_SIZE = _TRAILER.size

# The model predicts "the byte after these bytes", so the very first byte needs
# something before it. Both sides start from this one fixed byte (a newline,
# which the model has seen text follow many times).
PRIME = 0x0A

# No byte can cost less than -log2((65536 - 255) / 65536) = 0.0056 bits, so a
# payload of n bytes can hold at most about 1423 * n symbols. A length field
# claiming more is corrupt; rejecting it avoids decoding garbage for hours.
_MAX_SYMBOLS_PER_PAYLOAD_BYTE = 1500


class CodecError(ValueError):
    """The archive cannot be decoded: damaged, not an archive, or made with another model."""


def load_model(path: str | Path) -> ByteTransformer:
    """Load the weights exported by training (`final.pt`) onto the CPU."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ByteTransformer(ModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    return model.eval()


def model_hash(model: ByteTransformer) -> bytes:
    """A 16-byte fingerprint of the configuration and every weight.

    An archive is only decodable with the exact model that made it, so the
    fingerprint goes in the header and is checked before decoding.
    """
    h = hashlib.sha256()
    h.update(repr(sorted(vars(model.cfg).items())).encode())
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().to("cpu").contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.digest()[:16]


@contextmanager
def _coding_mode() -> Iterator[None]:
    """Pin down everything that could make two runs of the model differ.

    One thread: with several, the order in which partial sums are added can
    change between runs, and floating-point addition is not associative, so the
    last bit of a logit can flip. One flipped bit can change a frequency table,
    and then everything after it decodes as garbage.
    """
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with torch.inference_mode():
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)


class Codec:
    def __init__(self, model: ByteTransformer) -> None:
        self.model = model.to("cpu").eval()
        self.context = model.cfg.context
        self.hash = model_hash(self.model)

    def _next_table(self, history: list[int]) -> list[int]:
        """The frequency table for the byte that follows `history`.

        Both directions call this, and only this, to get a table. The input is
        always a batch of one sequence holding the last `context` bytes, so the
        computation has the same shape on both sides.
        """
        window = history[-self.context :]
        logits = self.model(torch.tensor([window], dtype=torch.long))[0, -1]
        return logits_to_cum(logits)

    def _encode(self, data: bytes) -> bytes:
        enc = Encoder()
        history = [PRIME]
        for byte in data:
            enc.encode(self._next_table(history), byte)
            history.append(byte)
        return enc.finish()

    def _decode(self, payload: bytes, length: int) -> bytes:
        dec = Decoder(payload)
        history = [PRIME]
        for _ in range(length):
            history.append(dec.decode(self._next_table(history)))
        return bytes(history[1:])

    def compress(self, data: bytes, verify: bool = True) -> bytes:
        """Compress `data`. With verify (the default), decode the result and
        compare before returning, so a broken archive is never handed out."""
        with _coding_mode():
            payload = self._encode(data)
            if verify and self._decode(payload, len(data)) != data:
                raise RuntimeError(
                    "verification failed: the archive does not decode to the input. "
                    "Nothing was written. This means the model is not running "
                    "deterministically on this machine."
                )
        header = _HEADER.pack(MAGIC, VERSION, DEVICE_CPU, 0, self.hash, len(data))
        return header + payload + _TRAILER.pack(zlib.crc32(data))

    def decompress(self, blob: bytes) -> bytes:
        if len(blob) < HEADER_SIZE + TRAILER_SIZE:
            raise CodecError("not an NCZ archive: too short")
        magic, version, device, _flags, stored_hash, length = _HEADER.unpack_from(blob)
        if magic != MAGIC:
            raise CodecError("not an NCZ archive: bad magic bytes")
        if version != VERSION:
            raise CodecError(f"archive version {version} is not supported (expected {VERSION})")
        if device != DEVICE_CPU:
            raise CodecError("archive was made on a device type this build cannot reproduce")
        if stored_hash != self.hash:
            raise CodecError(
                "archive was made with a different model "
                f"(archive {stored_hash.hex()[:12]}, loaded {self.hash.hex()[:12]})"
            )
        payload = blob[HEADER_SIZE:-TRAILER_SIZE]
        (stored_crc,) = _TRAILER.unpack_from(blob, len(blob) - TRAILER_SIZE)
        if length > _MAX_SYMBOLS_PER_PAYLOAD_BYTE * (len(payload) + 1):
            raise CodecError("archive is corrupt: length field is impossible for this payload")

        with _coding_mode():
            data = self._decode(payload, length)
        if zlib.crc32(data) != stored_crc:
            raise CodecError("archive is corrupt: checksum mismatch after decoding")
        return data

    def cost_bits(self, data: bytes) -> list[float]:
        """Bits each byte costs under the integer tables: -log2(freq / total).

        The sum is what a perfect coder would emit; the real payload should be
        within a couple of bytes of it. Later this drives the per-character heat map.
        """
        costs = []
        history = [PRIME]
        with _coding_mode():
            for byte in data:
                costs.append(symbol_bits(self._next_table(history), byte))
                history.append(byte)
        return costs
