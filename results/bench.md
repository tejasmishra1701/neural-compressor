# Benchmark

Generated on 2026-12-16 by `uv run nc bench configs/bench.yaml`. Do not edit by hand.

- Machine: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel, Windows
- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.
- **Incomplete:** model file runs/small-en/final.pt not found: neural rows not measured.

## enwik8-test

5,000,000 bytes from `data/enwik8` from byte 95,000,000. The standard enwik8 test split (last 5 MB). The model trained only on the first 90 MB.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| xz -9e | 1,356,736 | 2.171 | 2.49 MB/s | 73 MB/s |
| zstd --ultra -22 | 1,394,302 | 2.231 | 2.74 MB/s | 657 MB/s |
| zstd -19 | 1,394,418 | 2.231 | 2.86 MB/s | 597 MB/s |
| bzip2 -9 | 1,408,792 | 2.254 | 14 MB/s | 33 MB/s |
| gzip -9 | 1,761,271 | 2.818 | 16 MB/s | 218 MB/s |

## build-guide

22,527 bytes from `docs/build-guide.md`. Out of domain. English prose in Markdown, not Wikipedia markup.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 8,468 | 3.007 | 10 MB/s | 30 MB/s |
| xz -9e | 8,996 | 3.195 | 1.26 MB/s | 42 MB/s |
| zstd -19 | 9,018 | 3.203 | 4.11 MB/s | 427 MB/s |
| zstd --ultra -22 | 9,018 | 3.203 | 3.95 MB/s | 430 MB/s |
| gzip -9 | 9,340 | 3.317 | 27 MB/s | 191 MB/s |

## python-source

15,574 bytes from `src/nc/train.py`. Out of domain. Python source code.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 5,095 | 2.617 | 9.67 MB/s | 32 MB/s |
| zstd -19 | 5,200 | 2.671 | 3.88 MB/s | 514 MB/s |
| zstd --ultra -22 | 5,200 | 2.671 | 3.68 MB/s | 496 MB/s |
| xz -9e | 5,288 | 2.716 | 0.95 MB/s | 46 MB/s |
| gzip -9 | 5,357 | 2.752 | 22 MB/s | 185 MB/s |
