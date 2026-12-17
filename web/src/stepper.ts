// Run the model one byte at a time, keeping each byte's attention keys and
// values between calls. The TypeScript counterpart of OnnxStepper in
// src/nc/export.py, which is the specification for this file.
//
// Window policy: the stores have room for `context` bytes. When they are full,
// keep the newest `keep` bytes (a setting in model.json) and feed those again
// from position 0. Their predictions are thrown away; only their keys and
// values are wanted. Fewer kept bytes means less re-feeding and a little less
// history right after a refill.

/** What model.json says about the exported model. */
export interface ModelMeta {
  format: number;
  n_layers: number;
  n_heads: number;
  d_model: number;
  head_dim: number;
  context: number;
  /** How many of the newest bytes survive when the window fills. */
  keep: number;
  parameters: number;
  hash: string;
  onnx_bytes: number;
  /** False for weights exported only to time the page. */
  trained: boolean;
}

export const FORMAT = 1; // must equal FORMAT in src/nc/export.py

export interface StepResult {
  logits: Float32Array; // (256,)  scores for the byte that follows
  newKeys: Float32Array; // (L, H, D)  this byte's key in each layer and head
  newValues: Float32Array; // (L, H, D)
}

/** One call of the exported graph. keys and values have shape (L, H, T, D). */
export type StepFn = (
  token: number,
  pos: number,
  keys: Float32Array,
  values: Float32Array,
) => Promise<StepResult>;

export class Stepper {
  readonly context: number;
  readonly keep: number;
  private readonly keys: Float32Array;
  private readonly values: Float32Array;
  private tokens: number[] = []; // the bytes currently in the window
  /** How many times the graph has run, refills included. */
  steps = 0;

  constructor(
    private readonly meta: ModelMeta,
    private readonly stepFn: StepFn,
  ) {
    if (meta.format !== FORMAT) throw new Error(`model format ${meta.format}, expected ${FORMAT}`);
    if (meta.context < 2) throw new Error("context must be at least 2");
    this.context = meta.context;
    if (!(meta.keep >= 0 && meta.keep < meta.context)) throw new Error("keep must be below context");
    this.keep = meta.keep;
    const size = meta.n_layers * meta.n_heads * meta.context * meta.head_dim;
    this.keys = new Float32Array(size);
    this.values = new Float32Array(size);
  }

  private async step(token: number, pos: number): Promise<Float32Array> {
    const { n_layers, n_heads, head_dim: D } = this.meta;
    const r = await this.stepFn(token, pos, this.keys, this.values);
    // Store this byte's key and value at slot `pos` of every layer and head.
    // Layout (L, H, T, D): row (l, h) starts at (l * H + h) * T * D.
    for (let row = 0; row < n_layers * n_heads; row++) {
      const at = (row * this.context + pos) * D;
      this.keys.set(r.newKeys.subarray(row * D, (row + 1) * D), at);
      this.values.set(r.newValues.subarray(row * D, (row + 1) * D), at);
    }
    this.steps++;
    return r.logits;
  }

  /** Append one byte; returns the 256 logits for the byte that follows. */
  async feed(token: number): Promise<Float32Array> {
    if (this.tokens.length === this.context) {
      const kept = this.tokens.slice(this.context - this.keep);
      this.tokens = [];
      for (const t of kept) {
        await this.step(t, this.tokens.length);
        this.tokens.push(t);
      }
    }
    const logits = await this.step(token, this.tokens.length);
    this.tokens.push(token);
    return logits;
  }
}

/** How many graph runs feeding `n` bytes takes, refills included. */
export function stepsFor(n: number, context: number, keep: number): number {
  if (n <= context) return n;
  const refills = Math.ceil((n - context) / (context - keep));
  return n + refills * keep;
}
