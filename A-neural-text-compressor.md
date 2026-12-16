# Project A: a text compressor that beats zip

A small transformer language model, trained by you, paired with arithmetic coding so that it compresses text smaller than gzip, zstd and xz, including Hindi and Hinglish.

Read `README.md` in this folder first: it holds the working rules shared by all three projects.

---

## 1. What you are building and why it is impressive

**One sentence:** a command-line tool and browser demo that compresses text using a language model you trained, with a benchmark table showing it beats standard compressors on size.

**The idea it proves:** a language model is a probability model over the next symbol. A symbol predicted with probability `p` can be stored in `-log2(p)` bits. So a model's cross-entropy loss *is* its compression ratio. Building this shows you understand what a language model is, not only how to call one.

**The number you quote:** "X bits per byte on held-out English, against Y for gzip and Z for xz" plus the same for Hindi and Hinglish.

**What makes it honest:** you report the trade-off too. Your compressor will be thousands of times slower than gzip and needs the model file to decompress. That is the expected result and stating it is part of the credibility.

**Prior work to cite in the write-up (verify each before citing):**
- The Hutter Prize and the enwik8 / enwik9 benchmarks (compressing Wikipedia as a test of intelligence).
- "Language Modeling Is Compression" (Delétang et al., DeepMind).
- Fabrice Bellard's `nncp` and `ts_zip` (neural network compressors).
- `cmix` (the context-mixing compressor at the top of the text benchmarks).

You are not beating these. You are reproducing the core idea at small scale, cleanly, with your own model and a multilingual angle.

---

## 2. Success criteria

| Level | Criterion |
|---|---|
| Must | Lossless round trip on every input, proven by tests, including empty input, one byte, random bytes and mixed scripts |
| Must | Beats `gzip -9` on held-out English, Hindi and Hinglish, with the model trained only on the training split |
| Must | A benchmark table with bits per byte, compressed size, and compress and decompress speed, against gzip, bzip2, zstd and xz |
| Should | Beats `xz -9` on held-out English |
| Should | A browser demo where a visitor pastes text and sees the sizes side by side |
| Stretch | Decompression that is bit-exact across different machines (see section 6.4) |
| Stretch | Online adaptation: the model keeps learning from the file as it compresses it |

---

## 3. Tech stack

| Piece | Choice | Why and how it is used |
|---|---|---|
| Language | Python 3.11 or 3.12 | Widest PyTorch support |
| Environment | `uv` | Fast, reproducible installs; one `pyproject.toml` and a lock file |
| Model and training | PyTorch (current stable) | You write the transformer yourself; no Hugging Face `transformers` for the model |
| Tokens | Raw bytes, vocabulary of 256 | Works for every script with no tokenizer to ship; makes "bits per byte" exact |
| Entropy coder | Your own arithmetic coder, integer-only | The second half of the project; small enough to write and test fully |
| Coder cross-check | `constriction` (verify it is still maintained) | A known-good range coder to test yours against |
| Baselines | `gzip`, `bz2`, `lzma` from the standard library, plus `zstandard` | The comparison columns |
| Data | Hugging Face `datasets`, plus direct downloads | Fetching corpora |
| Experiment log | CSV plus TensorBoard, or Weights & Biases free tier | Loss curves for the write-up |
| Config | Plain dataclasses, YAML files | One file per experiment so every result is reproducible |
| Tests | `pytest`, `hypothesis` | Property tests for round trips |
| Lint and types | `ruff`, `pyright` or `mypy` | Keeps style and types consistent |
| CLI | `typer` | `compress`, `decompress`, `bench`, `train` |
| Browser demo | ONNX export, `onnxruntime-web` | Runs the model in the visitor's browser at no hosting cost |
| Hosting | Vercel for the page, Hugging Face Hub for model files | Both free |
| Training compute | Laptop for debugging, Kaggle or Colab free GPU for real runs | See section 5 |

**Do not add:** LangChain, a vector database, a web backend. None of them belong here.

---

## 4. Repository layout

```
neural-compressor/
  pyproject.toml
  configs/
    tiny-debug.yaml         1 minute on a laptop CPU
    small-en.yaml           the first real English model
    small-multi.yaml        English + Hindi + Hinglish
  src/nc/
    model.py                the transformer
    data.py                 byte datasets, splits, batching
    train.py                training loop, checkpoints, resume
    coder.py                arithmetic encoder and decoder
    cdf.py                  logits -> integer frequency table
    codec.py                file format, chunking, compress/decompress
    bench.py                baselines and the benchmark table
    export.py               ONNX export
    cli.py
  tests/
    test_coder.py
    test_cdf.py
    test_codec_roundtrip.py
    test_model_causality.py
    test_determinism.py
  notebooks/
    kaggle_train.ipynb      thin wrapper that clones the repo and runs train.py
  web/                      the browser demo
  results/                  benchmark CSVs and plots, committed
  docs/writeup.md
```

Keep all logic in `src/`. The Kaggle notebook only clones the repository, installs it and calls `train.py`, so the code that trains is the code that is tested.

---

## 5. Compute plan for your hardware

| Work | Where | Notes |
|---|---|---|
| Unit tests, coder, codec | Laptop CPU | No GPU needed |
| `tiny-debug` model (about 0.2M parameters) | Laptop CPU or GTX 1650 | Must overfit a 1 MB file within minutes; this proves the loop works |
| Real training | Kaggle free GPU | Check the current weekly quota and session length before planning runs |
| Compression benchmark | Laptop CPU | Decode on the same machine that encoded |

**GTX 1650 warning:** GTX 16-series cards have a known problem with half precision that can produce NaN losses. Train in full precision (`float32`) locally and turn mixed precision on only on Kaggle. Add a config flag `amp: false` by default.

**Kaggle sessions end.** Every run must checkpoint every N minutes to the working directory and resume from the latest checkpoint, including optimizer, scheduler, step count and random state. Test resume locally before the first long run: train 200 steps, stop, resume, and check the loss curve continues smoothly.

**Budget by measuring.** Before a long run, time 200 steps and compute `steps_per_hour`. Size the run to fit the session, with 15% spare.

---

## 6. The design decisions that matter

### 6.1 Bytes, not words

Use raw UTF-8 bytes with a vocabulary of 256. A Devanagari character takes three bytes, so the model must learn those byte patterns, and it does so easily. The benefits: no tokenizer file to ship, nothing is ever out of vocabulary, and the metric is exactly bits per byte, the same unit every compressor reports.

### 6.2 Model

Decoder-only transformer, pre-norm.

| Setting | `tiny-debug` | `small` | `medium` (stretch) |
|---|---|---|---|
| Layers | 2 | 6 | 8 |
| Width | 64 | 256 | 384 |
| Heads | 2 | 4 | 6 |
| Context (bytes) | 128 | 512 | 1024 |
| Parameters (approx.) | 0.1M | 5M | 15M |

Details worth getting right:
- Pre-norm blocks (`x + attn(norm(x))`), GELU, a final norm before the output layer.
- Tie the input embedding and output projection weights.
- Rotary position embeddings, or learned absolute ones as the simpler first version.
- `torch.nn.functional.scaled_dot_product_attention` with `is_causal=True`.
- Dropout 0.0 to 0.1; small models on large corpora rarely overfit.
- Initialise output projection small so the first loss is close to `ln(256) = 5.55`.

**First sanity check:** the loss at step 0 should be about 5.55 nats (8 bits per byte). If it is not, the initialisation or the loss is wrong.

### 6.3 Training

- AdamW, betas `(0.9, 0.95)`, weight decay 0.1 on matrices only (not biases, norms or embeddings).
- Linear warm-up for about 2% of steps, then cosine decay to 10% of peak.
- Peak learning rate around `1e-3` for the small model; sweep `3e-4`, `1e-3`, `3e-3` on a short run.
- Gradient clipping at 1.0.
- Random crops of `context + 1` bytes from the training bytes.
- Log training and validation loss in **bits per byte** (`nats / ln 2`), so the curve reads as a compression ratio.
- Keep an exponential moving average of the weights and evaluate both; ship whichever is better on validation.

### 6.4 Determinism: the hard part of this project

The decoder has no access to the original text. It must reproduce exactly the same probability table the encoder used at every byte. One differing bit anywhere and everything after it decodes as garbage.

Floating-point results can differ between a batched pass and a one-at-a-time pass, between CPU and GPU, between thread counts and between machines. So:

**Rule 1: the encoder and the decoder run the identical computation.** The encoder knows the whole file and could compute every prediction in one pass, but the decoder cannot, so the encoder must not either. Both step through the bytes the same way, in the same batch shapes, on the same device.

**Rule 2: turn logits into integers through one shared function.** `cdf.py` takes logits and returns an integer frequency table with a fixed total (for example `2^16`), every symbol at least 1. Do it in a fixed order with `float64` on CPU. Both sides call this one function.

**Rule 3: verify on write.** After compressing, decompress in memory and compare with the input before writing the file. If they differ, fail loudly. This costs time and guarantees no corrupt archive is ever produced.

**Rule 4: pin the execution environment in the file header.** Store a hash of the model weights, the device type and the codec version. Refuse to decode on mismatch with a clear message.

**Settings to fix:** `torch.use_deterministic_algorithms(True)`, `torch.set_num_threads(1)` during coding (measure whether more threads stay bit-exact on your machine before allowing them), and `torch.inference_mode()`.

**State the limit honestly:** archives are guaranteed to decode on the machine and build that made them. Cross-machine exactness is a stretch goal, reached by running inference in integer arithmetic (quantised weights and activations). Describe this in the write-up as a known limitation; it is one the research compressors share.

### 6.5 Arithmetic coding

Write an integer range coder with 32-bit state.

- Encoder state: `low`, `high`, and a count of pending underflow bits.
- For each symbol, narrow `[low, high]` using the cumulative frequency of the symbol and the total; shift out matching top bits; handle the underflow case where `low` and `high` straddle the midpoint.
- Decoder mirrors it: maintain `low`, `high` and a `code` value read from the stream; find the symbol whose cumulative range contains the scaled code value (binary search over the table).
- The frequency total must be small enough that `range // total` never reaches zero: with 32-bit state, a total of `2^16` is safe.

**Study before writing:** Nayuki's "Reference arithmetic coding" article and code is the clearest explanation available. Read it, then write your own. Do not copy it in.

**Test the coder with no model at all first:** use a fixed, made-up frequency table and check round trips. Then use an adaptive order-0 model (byte counts). Only then connect the transformer. When something breaks later, you will know which half is at fault.

**Cross-check:** encode the same symbols with the same tables using `constriction` and confirm your compressed size is within a few bytes.

### 6.6 File format and chunking

```
magic "NCZ1" | version | model_hash | flags | original_length
chunk_count | [chunk_original_len, chunk_compressed_len] * n
chunk_payloads...
crc32 of original data
```

- Split the input into chunks (for example 4,096 or 16,384 bytes). Each chunk starts with an empty context.
- Chunks make batching possible: process `B` chunks in parallel, each stepping one byte at a time. The encoder and decoder must form the same batches in the same order.
- Chunks cost compression, because the first bytes of each chunk are predicted with little context. Measure this: plot bits per byte against chunk size. It is a good graph for the write-up.
- Stretch: prime each chunk with the last 128 bytes of the previous one (which the decoder already has), trading parallelism for ratio.

### 6.7 Speed

The first version will run a full forward pass per byte and be very slow. Improve it in this order, measuring bytes per second each time and re-running the round-trip tests after each step:

1. Batch across chunks.
2. Add a key-value cache so each new byte costs one token of attention, not a full recomputation.
3. Sliding window: when a chunk exceeds the context length, drop the oldest half and rebuild the cache. Both sides must do this at the same positions.
4. `torch.compile` where it works (it is limited on Windows; try it on Linux or WSL).

Report the final speed plainly, for example "about 2 KB per second on a laptop CPU, against tens of MB per second for gzip".

---

## 7. Data

| Language | Source | Notes |
|---|---|---|
| English | `enwik8` (first 100 MB of an English Wikipedia dump) | The standard benchmark. Use the standard split: first 90 MB train, next 5 MB validation, last 5 MB test |
| Hindi | Hindi Wikipedia text, or a Hindi news corpus on Hugging Face | Check the licence; strip markup to plain text |
| Hinglish | A code-mixed Hindi-English corpus on Hugging Face (search for "Hinglish" and "code-mixed") | Check the licence and size; these sets are smaller, so the multilingual model will lean on English and Hindi |

**Rules for a fair result:**
- Train only on the training split. Compress only the test split. Never report a number for text the model saw in training.
- Give every baseline the same test bytes, at its strongest setting (`gzip -9`, `bzip2 -9`, `zstd -19` and `--ultra -22`, `xz -9e`).
- Report two figures for your compressor: the compressed size alone, and the size including the model file. For a 5 MB test file a 20 MB model obviously loses the second comparison; say so, and say at what input size the model pays for itself.
- Keep a second, out-of-domain test set (a novel from Project Gutenberg, a code file, a chat log) to show how much the ratio drops off outside the training distribution.

**Expectation to check, not to quote:** on enwik8, gzip lands around 36 MB and xz around 25 MB for the full file. A small transformer reaching 1.3 to 1.5 bits per byte on the test split would beat both. Measure everything yourself; put only your own measurements in the write-up.

---

## 8. Execution phases

Each phase ends in a commit, passing tests and one line in `docs/progress.md` saying what was measured.

### Phase 0: scaffold (half a session)
- Create the repository, `pyproject.toml`, `ruff`, `pytest`, an empty CLI.
- **Done when:** `uv run pytest` and `uv run nc --help` both work.

### Phase 1: the arithmetic coder, with no neural network
- Write `coder.py` and tests against fixed tables.
- Add an adaptive order-0 byte model and compress a real file with it.
- Property tests with `hypothesis`: any byte string round-trips.
- **Done when:** round trips pass for empty input, one byte, 1 MB of random bytes and 1 MB of text, and the order-0 result is close to the file's byte entropy.

### Phase 2: the transformer and the training loop
- Write `model.py`, `data.py`, `train.py`.
- Test causality: changing byte `t+1` must not change the output at position `t`.
- Overfit one small file with `tiny-debug` until the loss is near zero.
- Test checkpoint and resume.
- **Done when:** step-0 loss is about 8 bits per byte, the tiny model overfits, and resume continues the curve.

### Phase 3: join them
- Write `cdf.py` and `codec.py` with the simplest correct path: one chunk, one byte at a time, full forward pass each step, CPU.
- Write `test_determinism.py`: compress and decompress the same input ten times and across process restarts.
- **Done when:** a 10 KB file round-trips with the tiny model, and its compressed size in bits matches the model's summed `-log2 p` on that file to within a few bytes. That match is the proof the two halves agree.

### Phase 4: real training on Kaggle
- Train `small-en` on the enwik8 training split.
- Sweep the learning rate on short runs first.
- Save the checkpoint to Hugging Face Hub or as a Kaggle dataset.
- **Done when:** validation bits per byte beats the figure needed to beat xz, or you have a documented reason why not and a plan (bigger model, longer run).

### Phase 5: make it usable
- Chunking, batching, key-value cache, sliding window, the file format with header and CRC, verify-on-write.
- Re-run every round-trip test after each optimisation.
- **Done when:** the 5 MB test split compresses and decompresses in a time you are willing to wait for, bit-exact.

### Phase 6: benchmark
- `bench.py` produces one CSV and one Markdown table: every compressor, every test set, size, bits per byte, both speeds.
- Plots: loss curve in bits per byte, ratio against chunk size, ratio against model size, in-domain against out-of-domain.
- **Done when:** the table regenerates from one command.

### Phase 7: multilingual model
- Train `small-multi` on English, Hindi and Hinglish mixed by bytes.
- Compare with the English-only model on all three test sets.
- **Done when:** the three-language table exists and the Hindi and Hinglish rows beat gzip.

### Phase 8: browser demo
- Export a small model (1 to 3M parameters) to ONNX; a fixed-length input with a causal mask is enough.
- In the browser, run the same step-by-step procedure for both directions with `onnxruntime-web`, with your coder ported to TypeScript using `BigInt` or careful 32-bit integer maths.
- Cap input at about 2,000 characters so it finishes in seconds.
- Show: original size, gzip size (the browser's `CompressionStream`), your size, and a per-character heat map of how many bits each character cost. The heat map is the part people remember.
- Decode in the page and show a "round trip verified" tick.
- **Done when:** it works in Chrome and Firefox on a phone and a laptop.

### Phase 9: write-up
- `docs/writeup.md`: the idea in three paragraphs, the method, the table, the plots, the limits (speed, model size, same-machine decoding), what you would do next.
- A README with the headline table at the top and a GIF of the demo.

---

## 9. Testing strategy

| Test | What it catches |
|---|---|
| Coder round trip with fixed tables | Bugs in range arithmetic and underflow handling |
| Coder against `constriction` | A coder that round-trips but wastes bits |
| `hypothesis` round trips over arbitrary bytes | Edge cases you did not think of |
| CDF table: total is exact, every entry at least 1, monotonic | A zero-width symbol, which makes decoding impossible |
| Model causality | A mask bug that leaks the future (which would make ratios look impossibly good) |
| Compressed bits equal summed `-log2 p` | Encoder and model disagreeing |
| Determinism across runs and restarts | Hidden nondeterminism |
| Corrupted archive | The CRC and header checks failing safely with a clear error |
| Wrong model file | The model hash check |

**The red flag to know:** if your ratio looks far better than expected, suspect a leak (causality bug, or test data inside the training split) before celebrating.

---

## 10. Improvements worth making, in priority order

1. **Per-character cost heat map** in the demo and the CLI (`nc explain file.txt`). It makes the model's knowledge visible.
2. **Ratio against input length curve**, showing where the model starts to win.
3. **Model-size ablation:** 1M, 5M, 15M parameters on the same data, ratio against speed.
4. **Online adaptation (stretch):** take a gradient step on each chunk after coding it; the decoder takes the same step after decoding it. This is how the strongest neural compressors work. Determinism becomes harder, since training must also be bit-exact.
5. **Mixing with a classical model (stretch):** blend the transformer's probabilities with a simple byte n-gram model that adapts within the file. It helps on repetitive input where the transformer has no advantage.
6. **Quantised integer inference (stretch):** the route to archives that decode on any machine.
7. **A fair-fight variant:** `zstd` with a dictionary trained on your training split. It is the strongest classical baseline for small inputs and including it shows rigour.

---

## 11. Risks and how to handle them

| Risk | Handling |
|---|---|
| Decode mismatch that appears only on long files | Verify-on-write; the determinism test on a 5 MB file, not only small ones |
| Kaggle session ends mid-run | Checkpoint by wall-clock time; resume tested before the first long run |
| Model does not beat xz | Train longer, widen the model, lengthen the context; report the true figure either way |
| Hinglish corpus too small or wrongly licensed | Fall back to transliterated Hindi or a mixed social-media corpus; note the substitution |
| Browser demo too slow | Smaller model, shorter input cap, WebAssembly threads |
| NaN loss on the GTX 1650 | Full precision locally |

---

## 12. What goes on the portfolio

- **Headline:** "A language model that compresses text smaller than zip"
- **Figures:** bits per byte against gzip and xz for three languages; parameter count; training time on a free GPU.
- **Highlights:** your own transformer and arithmetic coder; bit-exact round trips verified on write; the browser demo with the per-character heat map.
- **Links:** live demo, repository, write-up.
- **Logo idea for the particle system:** a block of grains squeezing into a much smaller block.

---

## 13. Check before relying on it

These are from memory and may have changed. Confirm each when you reach it.

- Kaggle's free GPU quota and maximum session length.
- That `constriction` is maintained and installs on your Python version.
- Licences and sizes of the Hindi and Hinglish corpora you choose.
- `onnxruntime-web` operator support for your exported model, and whether WebGPU is available in your target browsers.
- Baseline sizes on enwik8: measure them; do not quote the rough figures above.
- Titles and authors of the prior work before citing.
