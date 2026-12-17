// Load the exported model and wrap it as a step function for the Stepper.
//
// onnxruntime-web runs the graph in WebAssembly. One thread: more needs
// special server headers that a static host does not send, and a single
// thread also keeps the arithmetic identical from run to run.

import * as ort from "onnxruntime-web/wasm";
import type { ModelMeta, StepFn } from "./stepper";

ort.env.wasm.numThreads = 1;

export interface Loaded {
  meta: ModelMeta;
  step: StepFn;
}

async function fetchBytes(url: string, expected: number, onProgress: (fraction: number) => void): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`could not load ${url} (HTTP ${res.status})`);
  const reader = res.body.getReader();
  const parts: Uint8Array[] = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(Math.min(1, got / expected));
  }
  const all = new Uint8Array(got);
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  return all;
}

/** `folder` holds model.json and model.onnx, as written by `nc export`. */
export async function loadModel(folder: string, onProgress: (fraction: number) => void): Promise<Loaded> {
  const res = await fetch(`${folder}/model.json`);
  // A development server answers a missing file with the page itself, so check
  // the reply really is JSON before reading it.
  const isJson = (res.headers.get("content-type") ?? "").includes("json");
  if (!res.ok || !isJson) throw new Error(`no model found at ${folder}/model.json`);
  const meta: ModelMeta = await res.json();
  const bytes = await fetchBytes(`${folder}/model.onnx`, meta.onnx_bytes, onProgress);
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });

  const dims = [meta.n_layers, meta.n_heads, meta.context, meta.head_dim];
  const step: StepFn = async (token, pos, keys, values) => {
    const out = await session.run({
      token: new ort.Tensor("int64", BigInt64Array.of(BigInt(token)), [1]),
      pos: new ort.Tensor("int64", BigInt64Array.of(BigInt(pos)), [1]),
      // The stores are passed as they are; the runtime copies them in.
      keys: new ort.Tensor("float32", keys, dims),
      values: new ort.Tensor("float32", values, dims),
    });
    return {
      logits: out.logits.data as Float32Array,
      newKeys: out.new_keys.data as Float32Array,
      newValues: out.new_values.data as Float32Array,
    };
  };
  return { meta, step };
}
