# Benchmark

Generated on 2026-12-17 by `uv run nc bench configs/bench-multi.yaml`. Do not edit by hand.

- Machine: Intel64 Family 6 Model 165 Stepping 2, GenuineIntel, Windows
- Baselines: Python `gzip`, `bz2`, `lzma` and `zstandard`, fastest of 3 runs.
- Neural model nc small-en (English only): `runs/small-en/final.pt`, 4,935,680 parameters, 19,770,193 bytes on disk, hash `0cc605e2295a`.
- Neural settings: chunk 4096, batch 64, 6 thread(s), CPU, timed once. A measurement is kept and reused while the bytes, the model and these settings stay the same.
- Neural archives decode only with their model file, on the machine that made them.
- **Incomplete:** model file runs/small-multi/final.pt not found: nc small-multi (three languages) rows not measured.

## english-test

5,000,000 bytes from `data/multi/english.test.txt`. The enwik8 test split (the same bytes as enwik8-test in the main benchmark).

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| nc small-en (English only) | 796,960 | 1.275 | 2.66 KB/s | 2.53 KB/s |
| xz -9e | 1,356,736 | 2.171 | 2.76 MB/s | 84 MB/s |
| zstd --ultra -22 | 1,394,302 | 2.231 | 2.99 MB/s | 672 MB/s |
| zstd -19 | 1,394,418 | 2.231 | 3.23 MB/s | 651 MB/s |
| bzip2 -9 | 1,408,792 | 2.254 | 15 MB/s | 36 MB/s |
| gzip -9 | 1,761,271 | 2.818 | 18 MB/s | 248 MB/s |

Counting the model file, nc small-en (English only) is 20,567,153 bytes.
At these rates the model file pays for itself against xz -9e at about 177 MB of input (an extrapolation, not a measurement).

## hindi-test

5,000,195 bytes from `data/multi/hindi.test.txt`. Hindi Wikipedia articles held out from training (Devanagari, 3 bytes per letter).

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 611,381 | 0.978 | 14 MB/s | 45 MB/s |
| xz -9e | 632,584 | 1.012 | 2.04 MB/s | 166 MB/s |
| zstd --ultra -22 | 647,151 | 1.035 | 2.19 MB/s | 928 MB/s |
| zstd -19 | 647,225 | 1.036 | 2.31 MB/s | 907 MB/s |
| gzip -9 | 918,754 | 1.470 | 3.00 MB/s | 334 MB/s |
| nc small-en (English only) | 1,279,657 | 2.047 | 2.54 KB/s | 2.46 KB/s |

Counting the model file, nc small-en (English only) is 21,049,850 bytes.
The best baseline (bzip2 -9) is smaller even without it.

## hinglish-test

1,924,423 bytes from `data/multi/hinglish.test.txt`. Held-out Hinglish. COMI-LINGUA test sentences in mixed script, their Roman-script versions, and PHINC tweets.

| Compressor | Size (bytes) | Bits per byte | Compress | Decompress |
|---|---:|---:|---:|---:|
| bzip2 -9 | 429,119 | 1.784 | 15 MB/s | 36 MB/s |
| xz -9e | 439,904 | 1.829 | 2.60 MB/s | 93 MB/s |
| zstd --ultra -22 | 450,932 | 1.875 | 2.59 MB/s | 649 MB/s |
| zstd -19 | 450,933 | 1.875 | 2.89 MB/s | 591 MB/s |
| gzip -9 | 626,753 | 2.605 | 3.64 MB/s | 238 MB/s |
| nc small-en (English only) | 643,685 | 2.676 | 2.59 KB/s | 2.80 KB/s |

Counting the model file, nc small-en (English only) is 20,413,878 bytes.
The best baseline (bzip2 -9) is smaller even without it.
