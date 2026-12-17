// A stand-in for the exported model: no ONNX, but the same contract. Its
// predictions depend on every byte in the window and on their positions, the
// way the real model's do, so the window policy is really exercised.
import type { ModelMeta, StepFn } from "../src/stepper";

export const meta = (context: number, keep = Math.floor(context / 2)): ModelMeta => ({
  format: 1,
  n_layers: 2,
  n_heads: 2,
  d_model: 4,
  head_dim: 2,
  context,
  keep,
  parameters: 0,
  hash: "fake",
  onnx_bytes: 0,
  trained: true,
});

/** Records every call as [token, pos]. */
export function fakeStep(m: ModelMeta, calls: number[][] = []): StepFn {
  const rows = m.n_layers * m.n_heads;
  return async (token, pos, keys) => {
    calls.push([token, pos]);
    // "Attend" to the stored bytes: slot j of row 0 holds byte j's token.
    let mix = 0;
    for (let j = 0; j < pos; j++) mix += keys[j * m.head_dim] * (j + 1);
    const logits = new Float32Array(256);
    // Favour repeating the current byte and one byte picked by the history.
    logits[token] = 8;
    logits[(mix + token * 7 + pos) % 256] += 3;
    const newKeys = new Float32Array(rows * m.head_dim).fill(token);
    return { logits, newKeys, newValues: newKeys.slice() };
  };
}
