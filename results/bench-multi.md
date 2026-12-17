# Benchmark

Generated on 2026-12-17 by `uv run nc bench configs/bench-multi.yaml`. Do not edit by hand.

- Machine: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel, Windows
- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.
- **Incomplete:** model file runs/small-multi/final.pt not found: neural rows not measured.

## english-test

5,000,000 bytes from `data/multi/english.test.txt`. The enwik8 test split (the same bytes as enwik8-test in the main benchmark).

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| xz -9e | 1,356,736 | 2.171 | 2.47 MB/s | 89 MB/s |
| zstd --ultra -22 | 1,394,302 | 2.231 | 2.77 MB/s | 662 MB/s |
| zstd -19 | 1,394,418 | 2.231 | 2.95 MB/s | 539 MB/s |
| bzip2 -9 | 1,408,792 | 2.254 | 14 MB/s | 35 MB/s |
| gzip -9 | 1,761,271 | 2.818 | 18 MB/s | 240 MB/s |

## hindi-test

5,000,195 bytes from `data/multi/hindi.test.txt`. Hindi Wikipedia articles held out from training (Devanagari, 3 bytes per letter).

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 611,381 | 0.978 | 15 MB/s | 48 MB/s |
| xz -9e | 632,584 | 1.012 | 2.13 MB/s | 175 MB/s |
| zstd --ultra -22 | 647,151 | 1.035 | 2.28 MB/s | 1,072 MB/s |
| zstd -19 | 647,225 | 1.036 | 2.47 MB/s | 978 MB/s |
| gzip -9 | 918,754 | 1.470 | 3.19 MB/s | 348 MB/s |

## hinglish-test

1,924,423 bytes from `data/multi/hinglish.test.txt`. Held-out Hinglish. COMI-LINGUA test sentences in mixed script, their Roman-script versions, and PHINC tweets.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 429,119 | 1.784 | 16 MB/s | 38 MB/s |
| xz -9e | 439,904 | 1.829 | 2.60 MB/s | 93 MB/s |
| zstd --ultra -22 | 450,932 | 1.875 | 3.23 MB/s | 701 MB/s |
| zstd -19 | 450,933 | 1.875 | 3.26 MB/s | 744 MB/s |
| gzip -9 | 626,753 | 2.605 | 4.08 MB/s | 256 MB/s |
