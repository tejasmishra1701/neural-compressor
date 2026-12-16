# Benchmark

Generated on 2026-12-17 by `uv run nc bench configs/bench.yaml`. Do not edit by hand.

- Machine: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel, Windows
- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.
- Neural model: `runs/small-en/final.pt`, 4,935,680 parameters, 19,770,193 bytes on disk, hash `0cc605e2295a`.
- Neural settings: chunk 4096, batch 64, 6 thread(s), CPU, timed once.
- Neural archives decode only with that model file, on the machine that made them.

## enwik8-test

5,000,000 bytes from `data/enwik8` from byte 95,000,000. The standard enwik8 test split (last 5 MB). The model trained only on the first 90 MB.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc (this project) | 796,960 | 1.275 | 1.83 KB/s | 2.64 KB/s |
| xz -9e | 1,356,736 | 2.171 | 2.54 MB/s | 86 MB/s |
| zstd --ultra -22 | 1,394,302 | 2.231 | 3.08 MB/s | 683 MB/s |
| zstd -19 | 1,394,418 | 2.231 | 3.05 MB/s | 644 MB/s |
| bzip2 -9 | 1,408,792 | 2.254 | 14 MB/s | 36 MB/s |
| gzip -9 | 1,761,271 | 2.818 | 16 MB/s | 229 MB/s |

Counting the model file, the neural result is 20,567,153 bytes.
At these rates the model file pays for itself against xz -9e at about 177 MB of input (an extrapolation, not a measurement).

## build-guide

22,435 bytes from `docs/build-guide.md`. Out of domain. English prose in Markdown, not Wikipedia markup.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc (this project) | 6,652 | 2.372 | 1.09 KB/s | 1.10 KB/s |
| bzip2 -9 | 8,441 | 3.010 | 9.06 MB/s | 26 MB/s |
| xz -9e | 8,964 | 3.196 | 1.06 MB/s | 36 MB/s |
| zstd -19 | 8,983 | 3.203 | 3.85 MB/s | 362 MB/s |
| zstd --ultra -22 | 8,983 | 3.203 | 3.84 MB/s | 415 MB/s |
| gzip -9 | 9,305 | 3.318 | 23 MB/s | 174 MB/s |

Counting the model file, the neural result is 19,776,845 bytes.
At these rates the model file pays for itself against bzip2 -9 at about 248 MB of input (an extrapolation, not a measurement).

## python-source

15,574 bytes from `src/nc/train.py`. Out of domain. Python source code.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 5,095 | 2.617 | 8.83 MB/s | 29 MB/s |
| zstd -19 | 5,200 | 2.671 | 3.67 MB/s | 496 MB/s |
| zstd --ultra -22 | 5,200 | 2.671 | 3.67 MB/s | 501 MB/s |
| xz -9e | 5,288 | 2.716 | 0.83 MB/s | 40 MB/s |
| gzip -9 | 5,357 | 2.752 | 17 MB/s | 187 MB/s |
| nc (this project) | 5,565 | 2.859 | 0.88 KB/s | 0.88 KB/s |

Counting the model file, the neural result is 19,775,758 bytes.
The best baseline (bzip2 -9) is smaller even without it.
