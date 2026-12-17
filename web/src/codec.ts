// Compress and decompress bytes with the model and the arithmetic coder.
//
// Both directions go through `run`, so they feed the model the same bytes in
// the same order and get the same tables. That is what makes decoding exact:
// the decoder can only undo the encoder if it sees identical probabilities.

import { Decoder, Encoder } from "./coder";
import type { Stepper } from "./stepper";
import { logitsToCum, symbolBits } from "./tables";

// The model predicts "the byte after these bytes", so the first byte needs
// something before it: a newline, as in src/nc/codec.py.
export const PRIME = 0x0a;

/** Called after each byte with how many are done; may return a promise to
 *  pause (the page uses that to let the browser repaint). */
export type Progress = (done: number, total: number) => void | Promise<void>;

/** For byte t, given its table, return the byte. Encoding knows the byte and
 *  records it; decoding reads it out of the coder. */
type Handle = (t: number, table: Int32Array) => number;

async function run(n: number, stepper: Stepper, handle: Handle, progress?: Progress): Promise<void> {
  let token = PRIME;
  for (let t = 0; t < n; t++) {
    const table = logitsToCum(await stepper.feed(token));
    token = handle(t, table);
    if (progress) await progress(t + 1, n);
  }
}

export interface Compressed {
  /** The coder's output. With the length, this is all the decoder needs. */
  payload: Uint8Array;
  /** What each input byte cost, in bits: -log2 of the probability it was given. */
  bits: Float64Array;
}

/** `bits`, if given, is filled in as the bytes are coded, so a caller can show
 *  costs while the work is still going. */
export async function compress(
  data: Uint8Array,
  stepper: Stepper,
  progress?: Progress,
  bits: Float64Array = new Float64Array(data.length),
): Promise<Compressed> {
  const enc = new Encoder();
  await run(
    data.length,
    stepper,
    (t, table) => {
      enc.encode(table, data[t]);
      bits[t] = symbolBits(table, data[t]);
      return data[t];
    },
    progress,
  );
  return { payload: enc.finish(), bits };
}

export async function decompress(
  payload: Uint8Array,
  length: number,
  stepper: Stepper,
  progress?: Progress,
): Promise<Uint8Array> {
  const dec = new Decoder(payload);
  const out = new Uint8Array(length);
  await run(length, stepper, (t, table) => (out[t] = dec.decode(table)), progress);
  return out;
}

/** Bytes needed to write `n` as a variable-length integer (7 bits per byte).
 *  The decoder must be told the length, so an honest size includes it. */
export function lengthHeaderBytes(n: number): number {
  let bytes = 1;
  for (let v = Math.floor(n / 128); v > 0; v = Math.floor(v / 128)) bytes++;
  return bytes;
}
