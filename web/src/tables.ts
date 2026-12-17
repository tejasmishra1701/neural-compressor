// Model scores (logits) -> the integer frequency table the coder needs.
// A port of src/nc/cdf.py: the one place floating point becomes integers.
// Encoding and decoding both call logitsToCum on identical logits, get
// identical tables, and everything after that is exact integer arithmetic.

import { MAX_TOTAL } from "./coder";

export const NUM_SYMBOLS = 256;
export const TOTAL = MAX_TOTAL; // every table sums to exactly 2^16

/** 256 logits -> cumulative table of 257 integers from 0 to TOTAL.
 *  Every byte gets a frequency of at least 1, so any byte can be encoded;
 *  the price is that no byte can cost more than 16 bits. */
export function logitsToCum(logits: ArrayLike<number>): Int32Array {
  if (logits.length !== NUM_SYMBOLS) throw new Error(`expected ${NUM_SYMBOLS} logits`);
  // Softmax in 64-bit floats. Subtracting the maximum first keeps exp() from
  // overflowing and does not change the result.
  let max = -Infinity;
  for (let i = 0; i < NUM_SYMBOLS; i++) {
    const x = logits[i];
    if (!Number.isFinite(x)) throw new Error("logits contain NaN or infinity");
    if (x > max) max = x;
  }
  const p = new Float64Array(NUM_SYMBOLS);
  let sum = 0;
  for (let i = 0; i < NUM_SYMBOLS; i++) sum += p[i] = Math.exp(logits[i] - max);

  // Hand every byte 1, then share out the remaining TOTAL - 256 in proportion
  // to p, rounding down. The shortfall from rounding goes to the most likely
  // byte (the first one, on ties), where extra probability saves the most bits.
  const cum = new Int32Array(NUM_SYMBOLS + 1);
  let top = 0;
  let used = 0;
  for (let i = 0; i < NUM_SYMBOLS; i++) {
    const f = Math.floor((p[i] / sum) * (TOTAL - NUM_SYMBOLS)) + 1;
    cum[i + 1] = f; // frequencies for now; summed below
    used += f;
    if (p[i] > p[top]) top = i;
  }
  cum[top + 1] += TOTAL - used;
  for (let i = 0; i < NUM_SYMBOLS; i++) cum[i + 1] += cum[i];
  return cum;
}

/** Bits an ideal coder spends on `symbol` under this table: -log2(freq / total). */
export function symbolBits(cum: ArrayLike<number>, symbol: number): number {
  return -Math.log2((cum[symbol + 1] - cum[symbol]) / cum[cum.length - 1]);
}
