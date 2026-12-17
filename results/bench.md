# Benchmark

Generated on 2026-12-17 by `uv run nc bench configs/bench.yaml`. Do not edit by hand.

- Machine: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel, Windows
- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.
- Neural model nc (this project): `runs/small-en/final.pt`, 4,935,680 parameters, 19,770,193 bytes on disk, hash `0cc605e2295a`.
- Neural settings: chunk 4096, batch 64, 6 thread(s), CPU, timed once. A measurement is kept and reused while the bytes, the model and these settings stay the same.
- Neural archives decode only with their model file, on the machine that made them.

## enwik8-test

5,000,000 bytes from `data/enwik8` from byte 95,000,000. The standard enwik8 test split (last 5 MB). The model trained only on the first 90 MB.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc (this project) | 796,960 | 1.275 | 2.66 KB/s | 2.53 KB/s |
| xz -9e | 1,356,736 | 2.171 | 2.73 MB/s | 85 MB/s |
| zstd --ultra -22 | 1,394,302 | 2.231 | 3.05 MB/s | 691 MB/s |
| zstd -19 | 1,394,418 | 2.231 | 3.20 MB/s | 674 MB/s |
| bzip2 -9 | 1,408,792 | 2.254 | 14 MB/s | 36 MB/s |
| gzip -9 | 1,761,271 | 2.818 | 17 MB/s | 247 MB/s |

Counting the model file, the neural result is 20,567,153 bytes.
At these rates the model file pays for itself against xz -9e at about 177 MB of input (an extrapolation, not a measurement).

## build-guide

22,435 bytes from `docs/build-guide.md`. Out of domain. English prose in Markdown, not Wikipedia markup.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc (this project) | 6,652 | 2.372 | 0.96 KB/s | 1.14 KB/s |
| bzip2 -9 | 8,441 | 3.010 | 11 MB/s | 33 MB/s |
| xz -9e | 8,964 | 3.196 | 1.36 MB/s | 49 MB/s |
| zstd -19 | 8,983 | 3.203 | 4.58 MB/s | 511 MB/s |
| zstd --ultra -22 | 8,983 | 3.203 | 4.58 MB/s | 496 MB/s |
| gzip -9 | 9,305 | 3.318 | 29 MB/s | 214 MB/s |

Counting the model file, the neural result is 19,776,845 bytes.
At these rates the model file pays for itself against bzip2 -9 at about 248 MB of input (an extrapolation, not a measurement).

## novel

737,914 bytes from `data/pride-and-prejudice.txt`. Out of domain. Pride and Prejudice (Project Gutenberg 1342), the book's text without Gutenberg's header and footer. Fetch it with uv run nc data novel.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc (this project) | 170,676 | 1.850 | 2.82 KB/s | 2.87 KB/s |
| bzip2 -9 | 186,250 | 2.019 | 13 MB/s | 33 MB/s |
| xz -9e | 216,044 | 2.342 | 3.15 MB/s | 80 MB/s |
| zstd -19 | 218,676 | 2.371 | 3.59 MB/s | 677 MB/s |
| zstd --ultra -22 | 218,676 | 2.371 | 3.65 MB/s | 685 MB/s |
| gzip -9 | 264,621 | 2.869 | 11 MB/s | 220 MB/s |

Counting the model file, the neural result is 19,940,869 bytes.
At these rates the model file pays for itself against bzip2 -9 at about 937 MB of input (an extrapolation, not a measurement).

## python-source

16,647 bytes from `src/nc/train.py`. Out of domain. Python source code.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 5,429 | 2.609 | 8.68 MB/s | 29 MB/s |
| zstd -19 | 5,584 | 2.683 | 3.49 MB/s | 483 MB/s |
| zstd --ultra -22 | 5,584 | 2.683 | 3.53 MB/s | 481 MB/s |
| xz -9e | 5,676 | 2.728 | 0.85 MB/s | 38 MB/s |
| gzip -9 | 5,759 | 2.768 | 17 MB/s | 164 MB/s |
| nc (this project) | 5,892 | 2.832 | 0.84 KB/s | 0.85 KB/s |

Counting the model file, the neural result is 19,776,085 bytes.
The best baseline (bzip2 -9) is smaller even without it.
