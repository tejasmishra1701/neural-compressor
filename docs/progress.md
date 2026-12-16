# Progress

One line per phase: what was done and what was measured.

- 2026-12-16 Phase 0 (scaffold): uv project on Python 3.12, `src/nc` package, empty `nc` CLI. Measured: 2 tests pass, ruff and pyright clean, `nc --help` works.
- 2026-12-16 Phase 1 (arithmetic coder, no neural network): `coder.py` (32-bit integer encoder and decoder), `order0.py` (adaptive byte-count model), `nc order0 FILE`. Measured with `uv run nc order0 <file>`: `docs/build-guide.md` 22,527 -> 13,444 bytes (4.774 bits/byte; static byte entropy 4.747); 1 MB synthetic English/Hindi/Hinglish word text 1,048,576 -> 544,943 bytes (4.158 bits/byte; entropy 4.139); 1 MB random bytes -> 1,057,745 bytes (8.070 bits/byte). All round trips exact. Coded size within 2 bytes of the ideal and within 8 bytes of `constriction` on a fixed table (`tests/test_coder.py`). Speed about 65 KB/s each way in pure Python. Tests: 26 fast (`uv run pytest`) plus 2 slow 1 MB round trips (`uv run pytest -m slow`). Note: the 1 MB text is generated, not a real corpus; real corpora arrive in Phase 4.
