// Development tool, not part of the built site: times the step graph (and the
// whole-window graph, if full.onnx is there) for one exported model folder.
//   uv run nc export configs/web-multi.yaml web/public/probe --full
//   npm run dev, then open /probe.html?m=probe
import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1;
const out = document.getElementById("out")!;
const lines: string[] = [];
const say = (s: string) => {
  lines.push(s);
  out.textContent = lines.join("\n");
};

async function probe(name: string) {
  const meta = await (await fetch(`./${name}/model.json`)).json();
  const opts = { executionProviders: ["wasm"] };
  const step = await ort.InferenceSession.create(`./${name}/model.onnx`, opts);
  const dims = [meta.n_layers, meta.n_heads, meta.context, meta.head_dim];
  const size = dims.reduce((a: number, b: number) => a * b, 1);
  const keys = new Float32Array(size);
  const values = new Float32Array(size);
  const stride = meta.context * meta.head_dim;
  const n = 400;
  const times: number[] = [];
  for (let i = 0; i < n; i++) {
    const t0 = performance.now();
    const r = await step.run({
      token: new ort.Tensor("int64", BigInt64Array.from([BigInt(i % 256)]), [1]),
      pos: new ort.Tensor("int64", BigInt64Array.from([BigInt(i)]), [1]),
      keys: new ort.Tensor("float32", keys, dims),
      values: new ort.Tensor("float32", values, dims),
    });
    const k = r.new_keys.data as Float32Array;
    const v = r.new_values.data as Float32Array;
    for (let j = 0; j < meta.n_layers * meta.n_heads; j++) {
      keys.set(k.subarray(j * meta.head_dim, (j + 1) * meta.head_dim), j * stride + i * meta.head_dim);
      values.set(v.subarray(j * meta.head_dim, (j + 1) * meta.head_dim), j * stride + i * meta.head_dim);
    }
    times.push(performance.now() - t0);
  }
  const warm = times.slice(50).sort((a, b) => a - b);
  const median = warm[warm.length >> 1];
  const mean = warm.reduce((a, b) => a + b, 0) / warm.length;
  say(`${name} (${meta.parameters} params) step: median ${median.toFixed(2)} ms, mean ${mean.toFixed(2)} ms`);

  const head = await fetch(`./${name}/full.onnx`, { method: "HEAD" });
  if (!head.ok || (head.headers.get("content-type") ?? "").includes("html")) return;
  const full = await ort.InferenceSession.create(`./${name}/full.onnx`, opts);
  const tokens = new ort.Tensor("int64", new BigInt64Array(meta.context), [1, meta.context]);
  const ft: number[] = [];
  for (let i = 0; i < 4; i++) {
    const t0 = performance.now();
    await full.run({ tokens });
    ft.push(performance.now() - t0);
  }
  say(`${name} full pass of ${meta.context}: ${ft.slice(1).map((x) => x.toFixed(0)).join(", ")} ms`);
}

(async () => {
  try {
    await probe(new URLSearchParams(location.search).get("m") ?? "model");
    say("done");
  } catch (e) {
    say("ERROR " + String(e));
  }
})();
