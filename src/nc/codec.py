"""Neural compression: the transformer predicts each byte, the coder stores it.

The loop is the same shape as the order-0 compressor:

    table = predict(bytes so far)      # model + cdf.py
    code the next byte with table      # coder.py
    append the byte to "bytes so far"

The decoder runs the identical loop; it can, because after decoding a byte it
knows exactly what the encoder knew at that point.

How this version is made fast enough to use (format version 2):

  * Chunks. The input is cut into fixed-size chunks, each coded on its own
    with an empty history. That costs a little compression (the first bytes of
    every chunk are predicted with almost no context) and buys parallelism.
  * Batches. Up to `batch_size` chunks advance together, one byte each per
    model call, so the model does B bytes of work per call instead of one.
  * Key-value cache. Each call processes only the new byte (see stepper.py).
  * Sliding window. Inside a chunk longer than the model's context, the oldest
    half of the window is dropped whenever it fills (also in stepper.py).

Chunk size, batch size and thread count all change the floating-point
operations the model performs, so they are written in the header and the
decoder uses the archive's values, never its own defaults.

File layout (version 2):

    magic "NCZ1" | version | device | threads | model hash (16 bytes)
    original length | chunk size | batch size
    compressed length of each chunk (4 bytes each)
    chunk payloads, in order
    crc32 of the original data
"""

import hashlib
import struct
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from nc.cdf import logits_to_cum, logits_to_cum_batch, symbol_bits
from nc.coder import Decoder, Encoder
from nc.model import ByteTransformer, ModelConfig
from nc.stepper import Stepper, window_starts

MAGIC = b"NCZ1"
VERSION = 2
DEVICE_CPU = 0

# magic, version, device, threads, model hash, original length, chunk size, batch size
_HEADER = struct.Struct("<4sBBH16sQIH")
_TRAILER = struct.Struct("<I")  # crc32
HEADER_SIZE = _HEADER.size
TRAILER_SIZE = _TRAILER.size

DEFAULT_CHUNK_SIZE = 4096
DEFAULT_BATCH_SIZE = 64

# The model predicts "the byte after these bytes", so the first byte of a chunk
# needs something before it. Every chunk starts from this one fixed byte (a
# newline, which the model has seen text follow many times).
PRIME = 0x0A

# No byte can cost less than -log2((65536 - 255) / 65536) = 0.0056 bits, so a
# payload of n bytes can hold at most about 1423 * n symbols. A header claiming
# more is corrupt; rejecting it avoids decoding garbage for hours.
_MAX_SYMBOLS_PER_PAYLOAD_BYTE = 1500

# Called with the number of bytes just coded, so a caller can show progress.
Progress = Callable[[int], None]
# Called as handle(row, position, table) and returns the byte at that position:
# the encoder looks it up and encodes it, the decoder decodes it.
_Handle = Callable[[int, int, list[int]], int]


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
def _coding_mode(threads: int) -> Iterator[None]:
    """Pin down everything that could make two runs of the model differ.

    Thread count matters because with several threads the order in which
    partial sums are added can differ, and floating-point addition is not
    associative: the last bit of a logit can flip, a frequency table changes,
    and everything after it decodes as garbage. So the count used to encode is
    stored in the archive and reused to decode.
    """
    before = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    try:
        with torch.inference_mode():
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(before)


@dataclass
class ArchiveInfo:
    threads: int
    model_hash: bytes
    length: int  # original size in bytes
    chunk_size: int
    batch_size: int
    chunk_payload_sizes: list[int]
    payload_offset: int  # where the first chunk payload starts
    crc32: int

    @property
    def payload_size(self) -> int:
        """Bytes of arithmetic-coded data, without header, chunk table or checksum."""
        return sum(self.chunk_payload_sizes)

    @property
    def chunk_lengths(self) -> list[int]:
        """Original length of each chunk: all `chunk_size` except possibly the last."""
        n = len(self.chunk_payload_sizes)
        if n == 0:
            return []
        return [self.chunk_size] * (n - 1) + [self.length - self.chunk_size * (n - 1)]


def read_header(blob: bytes) -> ArchiveInfo:
    """Parse and sanity-check everything in an archive except the coded data itself."""
    if len(blob) < HEADER_SIZE + TRAILER_SIZE:
        raise CodecError("not an NCZ archive: too short")
    magic, version, device, threads, stored_hash, length, chunk_size, batch_size = (
        _HEADER.unpack_from(blob)
    )
    if magic != MAGIC:
        raise CodecError("not an NCZ archive: bad magic bytes")
    if version != VERSION:
        raise CodecError(f"archive version {version} is not supported (expected {VERSION})")
    if device != DEVICE_CPU:
        raise CodecError("archive was made on a device type this build cannot reproduce")
    if threads < 1 or chunk_size < 1 or batch_size < 1:
        raise CodecError("archive is corrupt: impossible settings in the header")

    n_chunks = -(-length // chunk_size)  # ceiling division
    payload_offset = HEADER_SIZE + 4 * n_chunks
    if payload_offset + TRAILER_SIZE > len(blob):
        raise CodecError("archive is corrupt: length field is impossible for this file size")
    sizes = list(struct.unpack_from(f"<{n_chunks}I", blob, HEADER_SIZE))
    if payload_offset + sum(sizes) + TRAILER_SIZE != len(blob):
        raise CodecError("archive is corrupt or truncated: chunk sizes do not add up")
    (crc,) = _TRAILER.unpack_from(blob, len(blob) - TRAILER_SIZE)
    info = ArchiveInfo(
        threads, stored_hash, length, chunk_size, batch_size, sizes, payload_offset, crc
    )
    for original, packed in zip(info.chunk_lengths, sizes, strict=True):
        if original > _MAX_SYMBOLS_PER_PAYLOAD_BYTE * (packed + 1):
            raise CodecError("archive is corrupt: a chunk is too small for its claimed length")
    return info


class Codec:
    def __init__(
        self,
        model: ByteTransformer,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE,
        threads: int = 1,
    ) -> None:
        if not (1 <= chunk_size < 2**32 and 1 <= batch_size < 2**16 and 1 <= threads < 2**16):
            raise ValueError("chunk_size, batch_size and threads must be positive and in range")
        self.model = model.to("cpu").eval()
        self.context = model.cfg.context
        self.hash = model_hash(self.model)
        # These apply to compress(); decompress() takes them from the archive.
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        self.threads = threads

    # ------------------------------------------------------------------ core

    def _run_group(self, lengths: list[int], handle: _Handle, progress: Progress | None) -> None:
        """Advance one batch of chunks from start to finish, one byte per chunk per step.

        This is the only place the model is called while coding, and both
        directions come through here, so they perform the same operations.
        """
        rows = len(lengths)
        stepper = Stepper(self.model, rows)
        tokens = torch.full((rows,), PRIME, dtype=torch.long)
        for t in range(max(lengths)):
            tables = logits_to_cum_batch(stepper.feed(tokens))
            # A chunk that has ended (only ever the last, shorter one) keeps its
            # row and is fed a filler byte, so the batch shape never changes
            # mid-group and no cache rows have to be removed.
            active = [r for r in range(rows) if t < lengths[r]]
            tokens = torch.full((rows,), PRIME, dtype=torch.long)
            for r in active:
                tokens[r] = handle(r, t, tables[r])
            if progress is not None:
                progress(len(active))

    def _run(
        self,
        lengths: list[int],
        batch_size: int,
        make_handle: Callable[[int, int], _Handle],
        progress: Progress | None,
    ) -> None:
        """Process all chunks in groups of `batch_size`, in order.

        make_handle(first, count) returns the handle for chunks first..first+count-1.
        """
        for first in range(0, len(lengths), batch_size):
            group = lengths[first : first + batch_size]
            self._run_group(group, make_handle(first, len(group)), progress)

    def _encode_chunks(
        self, chunks: list[bytes], batch_size: int, progress: Progress | None
    ) -> list[bytes]:
        encoders = [Encoder() for _ in chunks]

        def make_handle(first: int, _count: int) -> _Handle:
            def handle(row: int, t: int, table: list[int]) -> int:
                byte = chunks[first + row][t]
                encoders[first + row].encode(table, byte)
                return byte

            return handle

        self._run([len(c) for c in chunks], batch_size, make_handle, progress)
        return [e.finish() for e in encoders]

    def _decode_chunks(
        self,
        payloads: list[bytes],
        lengths: list[int],
        batch_size: int,
        progress: Progress | None,
    ) -> bytes:
        decoders = [Decoder(p) for p in payloads]
        outputs = [bytearray() for _ in payloads]

        def make_handle(first: int, _count: int) -> _Handle:
            def handle(row: int, _t: int, table: list[int]) -> int:
                byte = decoders[first + row].decode(table)
                outputs[first + row].append(byte)
                return byte

            return handle

        self._run(lengths, batch_size, make_handle, progress)
        return b"".join(outputs)

    def _split(self, data: bytes) -> list[bytes]:
        return [data[i : i + self.chunk_size] for i in range(0, len(data), self.chunk_size)]

    # ------------------------------------------------------------ public API

    def compress(self, data: bytes, verify: bool = True, progress: Progress | None = None) -> bytes:
        """Compress `data`. With verify (the default), decode the result and
        compare before returning, so a broken archive is never handed out.

        `progress` is called with byte counts as they are coded; with verify it
        sees the data twice (once encoding, once checking).
        """
        chunks = self._split(data)
        with _coding_mode(self.threads):
            payloads = self._encode_chunks(chunks, self.batch_size, progress)
            if verify:
                lengths = [len(c) for c in chunks]
                if self._decode_chunks(payloads, lengths, self.batch_size, progress) != data:
                    raise RuntimeError(
                        "verification failed: the archive does not decode to the input. "
                        "Nothing was written. This means the model is not running "
                        "deterministically on this machine with these settings."
                    )
        header = _HEADER.pack(
            MAGIC,
            VERSION,
            DEVICE_CPU,
            self.threads,
            self.hash,
            len(data),
            self.chunk_size,
            self.batch_size,
        )
        table = struct.pack(f"<{len(payloads)}I", *(len(p) for p in payloads))
        return header + table + b"".join(payloads) + _TRAILER.pack(zlib.crc32(data))

    def decompress(self, blob: bytes, progress: Progress | None = None) -> bytes:
        info = read_header(blob)
        if info.model_hash != self.hash:
            raise CodecError(
                "archive was made with a different model "
                f"(archive {info.model_hash.hex()[:12]}, loaded {self.hash.hex()[:12]})"
            )
        payloads = []
        offset = info.payload_offset
        for size in info.chunk_payload_sizes:
            payloads.append(blob[offset : offset + size])
            offset += size

        with _coding_mode(info.threads):
            data = self._decode_chunks(payloads, info.chunk_lengths, info.batch_size, progress)
        if zlib.crc32(data) != info.crc32:
            raise CodecError("archive is corrupt: checksum mismatch after decoding")
        return data

    def cost_bits(self, data: bytes) -> list[float]:
        """Bits each byte costs under the integer tables: -log2(freq / total).

        Runs the same stepping as compress() without the coder. The sum is what
        a perfect coder would emit; the real payload is about 1 byte per chunk
        more. Later this drives the per-character heat map.
        """
        chunks = self._split(data)
        costs: list[list[float]] = [[] for _ in chunks]

        def make_handle(first: int, _count: int) -> _Handle:
            def handle(row: int, t: int, table: list[int]) -> int:
                byte = chunks[first + row][t]
                costs[first + row].append(symbol_bits(table, byte))
                return byte

            return handle

        with _coding_mode(self.threads):
            self._run([len(c) for c in chunks], self.batch_size, make_handle, None)
        return [bits for chunk_costs in costs for bits in chunk_costs]

    def reference_cost_bits(self, data: bytes) -> list[float]:
        """The same quantity as cost_bits(), computed the slow, obvious way.

        No batching and no cache: for every byte, a fresh full forward pass over
        exactly the window the fast path is supposed to be using. It exists to
        check the fast path (the two agree to within floating-point noise) and
        as a plain statement of what the format means. Far too slow for real use.
        """
        costs = []
        with _coding_mode(1):
            for chunk in self._split(data):
                fed = [PRIME, *chunk[:-1]]  # the byte at j is predicted after feeding fed[j]
                starts = window_starts(len(chunk), self.context)
                for j, byte in enumerate(chunk):
                    window = torch.tensor([fed[starts[j] : j + 1]], dtype=torch.long)
                    table = logits_to_cum(self.model(window)[0, -1])
                    costs.append(symbol_bits(table, byte))
        return costs
