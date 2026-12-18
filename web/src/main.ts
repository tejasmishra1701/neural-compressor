// The page: load the model, compress what was typed, show the sizes and the
// heat map, then decode and check the result is the input, byte for byte.

import { compress, decompress, lengthHeaderBytes } from "./codec";
import { gzipSize } from "./gzip";
import { bin, BIN_LABELS, segmentBits, segments, type Segment } from "./heatmap";
import { loadModel, type Loaded } from "./model";
import { Stepper, stepsFor } from "./stepper";

const SAMPLES: Record<string, string> = {
  english:
    "A language model guesses the next letter before it sees it. When the guess is good, " +
    "the letter costs almost nothing to store. When the guess is bad, it costs a lot. " +
    "That is all this compressor does: it writes down how surprised the model was.",
  hindi:
    "भाषा का मॉडल हर अगले अक्षर का अनुमान लगाता है। अनुमान सही हो तो उस अक्षर को लिखने में " +
    "बहुत कम जगह लगती है। अनुमान गलत हो तो ज़्यादा जगह लगती है। यह कंप्रेसर बस इतना ही " +
    "लिखता है कि मॉडल कितना चौंका।",
  hinglish:
    "Yaar ye model har agla letter guess karta hai. Guess sahi nikla to letter almost free " +
    "mein store ho jata hai, galat nikla to zyada bits lagte hain. Bas itna hi hai, बाकी सब maths है!",
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const text = $<HTMLTextAreaElement>("text");
const go = $<HTMLButtonElement>("go");
const count = $("count");
const progress = $("progress");
const bar = $("bar");
const progressText = $("progress-text");
const errorBox = $("error");
const results = $("results");
const sizes = $("sizes");
const verified = $("verified");
const timing = $("timing");
const mapCard = $("map-card");
const map = $("map");
const legend = $("legend");
const readout = $("readout");

const utf8 = new TextEncoder();
const num = (n: number) => n.toLocaleString("en-US");
const bytesWord = (n: number) => `${num(n)} ${n === 1 ? "byte" : "bytes"}`;

let model: Loaded | null = null;
let runId = 0; // a newer run makes older ones stop

class Stopped extends Error {}

/** Hand control back to the browser for a moment. A message to ourselves is
 *  used instead of setTimeout: timers are held back to 4 ms or more, and to a
 *  second or more on a page that is not in view; messages are not. */
function yieldToBrowser(): Promise<void> {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => resolve();
    channel.port2.postMessage(null);
  });
}

/** Let the browser repaint now and then. The model runs on the page's own
 *  thread, so without these pauses nothing on screen would move until the end. */
function pacer(everyMs = 40) {
  let last = performance.now();
  return async (): Promise<boolean> => {
    if (performance.now() - last < everyMs) return false;
    await yieldToBrowser();
    last = performance.now();
    return true;
  };
}

function updateCount(): void {
  const chars = text.value.length;
  const bytes = utf8.encode(text.value).length;
  count.textContent = `${num(chars)} of 2,000 characters · ${bytesWord(bytes)} as UTF-8`;
  go.disabled = !model || bytes === 0;
}

function showError(message: string): void {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

// ---------------------------------------------------------------- sizes

interface SizeRow {
  name: string;
  bytes: number | null;
  note?: string;
  model?: boolean;
}

function drawSizes(rows: SizeRow[], original: number): void {
  const scale = Math.max(original, ...rows.map((r) => r.bytes ?? 0), 1);
  sizes.replaceChildren(
    ...rows.map((r) => {
      const row = document.createElement("div");
      row.className = "size-row" + (r.model ? " model" : "");
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = r.name;
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar";
      fill.style.width = r.bytes === null ? "0" : `${(100 * r.bytes) / scale}%`;
      track.append(fill);
      const value = document.createElement("span");
      value.className = "value";
      if (r.bytes === null) {
        value.textContent = r.note ?? "…";
      } else {
        const pct = original ? ` · ${((100 * r.bytes) / original).toFixed(0)}%` : "";
        value.append(bytesWord(r.bytes));
        const small = document.createElement("small");
        small.textContent = (r.bytes === original ? "" : pct) + (r.note ? ` ${r.note}` : "");
        value.append(small);
      }
      row.append(name, track, value);
      return row;
    }),
  );
}

// ---------------------------------------------------------------- heat map

function drawLegend(): void {
  const title = document.createElement("span");
  title.textContent = "Bits per character:";
  legend.replaceChildren(
    title,
    ...BIN_LABELS.map((label, i) => {
      const key = document.createElement("span");
      key.className = "key";
      const swatch = document.createElement("span");
      swatch.className = `swatch b${i}`;
      key.append(swatch, label);
      return key;
    }),
  );
}

let segs: Segment[] = [];
let spans: HTMLSpanElement[] = [];
let costs: Float64Array = new Float64Array(0);
let painted = 0; // characters coloured so far
let picked: HTMLSpanElement | null = null;

function drawMapSkeleton(source: string): void {
  segs = segments(source);
  painted = 0;
  picked = null;
  spans = segs.map((seg, i) => {
    const span = document.createElement("span");
    span.className = "todo";
    span.dataset.i = String(i);
    span.tabIndex = -1;
    if (seg.text === "\n" || seg.text === "\r\n") {
      // Show the line break as a mark that can carry a colour, then break.
      span.classList.add("nl");
      span.textContent = "↵\n";
    } else {
      span.textContent = seg.text;
    }
    return span;
  });
  map.replaceChildren(...spans);
  readout.textContent = "Hover or tap a character.";
}

/** Colour every character whose bytes are all coded. */
function paint(doneBytes: number): void {
  while (painted < segs.length && segs[painted].end <= doneBytes) {
    const span = spans[painted];
    span.classList.remove("todo");
    span.classList.add(`b${bin(segmentBits(segs[painted], costs))}`);
    painted++;
  }
}

function describe(i: number): string {
  const seg = segs[i];
  const shown = seg.text === "\n" || seg.text === "\r\n" ? "line break" : seg.text === " " ? "space" : `“${seg.text}”`;
  const n = seg.end - seg.start;
  if (i >= painted) return `${shown}: not coded yet`;
  const bits = segmentBits(seg, costs);
  return `${shown}: ${bits.toFixed(2)} bits (${n} ${n === 1 ? "byte" : "bytes"}; plain UTF-8 is ${n * 8} bits)`;
}

function pick(target: EventTarget | null): void {
  const span = target instanceof HTMLElement ? target.closest<HTMLSpanElement>("span[data-i]") : null;
  if (!span || span === picked) return;
  picked?.classList.remove("picked");
  picked = span;
  span.classList.add("picked");
  readout.textContent = describe(Number(span.dataset.i));
}
map.addEventListener("pointerover", (e) => pick(e.target));
map.addEventListener("click", (e) => pick(e.target));

// ---------------------------------------------------------------- the run

async function run(): Promise<void> {
  if (!model) return;
  const id = ++runId;
  const source = text.value;
  const data = utf8.encode(source);
  if (data.length === 0) return;
  const { meta, step } = model;
  const live = () => {
    if (id !== runId) throw new Stopped();
  };

  errorBox.hidden = true;
  verified.textContent = "";
  verified.className = "status";
  timing.textContent = "";
  results.hidden = false;
  mapCard.hidden = false;
  progress.hidden = false;
  go.textContent = "Compress again";
  drawMapSkeleton(source);

  let gz: number | null | undefined; // undefined: still working
  gzipSize(data).then((n) => {
    gz = n;
  });
  const rows = (modelBytes: number | null, note?: string): SizeRow[] => [
    { name: "Original", bytes: data.length },
    { name: "gzip", bytes: gz ?? null, note: gz === null ? "not available in this browser" : undefined },
    { name: "This model", bytes: modelBytes, note, model: true },
  ];

  costs = new Float64Array(data.length);
  const totalSteps = stepsFor(data.length, meta.context, meta.keep) * 2; // encode, then decode to check
  const setBar = (steps: number, label: string) => {
    bar.style.width = `${(100 * steps) / totalSteps}%`;
    progressText.textContent = label;
  };

  try {
    // Encode.
    const encoder = new Stepper(meta, step);
    const pause = pacer();
    const t0 = performance.now();
    const { payload } = await compress(
      data,
      encoder,
      async (done, total) => {
        live();
        if (done < total && !(await pause())) return;
        live();
        paint(done);
        let soFar = 0;
        for (let i = 0; i < done; i++) soFar += costs[i];
        drawSizes(rows(done < total ? Math.ceil(soFar / 8) : null, done < total ? "so far" : undefined), data.length);
        setBar(encoder.steps, `Compressing: ${num(done)} of ${bytesWord(total)}`);
      },
      costs,
    );
    const encodeMs = performance.now() - t0;
    const size = payload.length + lengthHeaderBytes(data.length);
    paint(data.length);
    if (gz === undefined) gz = await gzipSize(data);
    drawSizes(rows(size), data.length);

    // Decode what was just produced, with a fresh stepper, and compare.
    const decoder = new Stepper(meta, step);
    const t1 = performance.now();
    const back = await decompress(payload, data.length, decoder, async (done, total) => {
      live();
      if (done < total && !(await pause())) return;
      live();
      setBar(encoder.steps + decoder.steps, `Checking: decoded ${num(done)} of ${bytesWord(total)}`);
    });
    const decodeMs = performance.now() - t1;
    live();

    const same = back.length === data.length && back.every((b, i) => b === data[i]);
    verified.className = `status ${same ? "good" : "bad"}`;
    verified.textContent = same
      ? `✓ Round trip verified: decoding gave back all ${bytesWord(data.length)} exactly.`
      : "✗ Round trip failed: decoding did not give back the input. The size above cannot be trusted.";
    const perByte = (encodeMs + decodeMs) / (encoder.steps + decoder.steps);
    timing.textContent =
      `Compressed in ${(encodeMs / 1000).toFixed(1)} s and decoded in ${(decodeMs / 1000).toFixed(1)} s ` +
      `(${perByte.toFixed(1)} ms per model step). ` +
      `${(costs.reduce((a, b) => a + b, 0) / segs.length).toFixed(2)} bits per character on average.`;
    progress.hidden = true;
  } catch (e) {
    if (e instanceof Stopped) return;
    progress.hidden = true;
    showError(`Something went wrong: ${e instanceof Error ? e.message : String(e)}`);
  }
}

// ---------------------------------------------------------------- start-up

text.addEventListener("input", updateCount);
go.addEventListener("click", () => void run());
for (const b of document.querySelectorAll<HTMLButtonElement>("button[data-sample]")) {
  b.addEventListener("click", () => {
    text.value = SAMPLES[b.dataset.sample ?? ""] ?? "";
    updateCount();
    if (model) void run();
  });
}
drawLegend();
text.value = SAMPLES.english;
updateCount();

// `?m=folder` loads another exported model from public/, for development.
const folder = `./${new URLSearchParams(location.search).get("m") ?? "model"}`;
loadModel(folder, (f) => {
  go.textContent = `Loading model… ${(f * 100).toFixed(0)}%`;
})
  .then((m) => {
    model = m;
    go.textContent = "Compress";
    updateCount();
    $("model-size").textContent = `${(m.meta.onnx_bytes / 1e6).toFixed(1)} MB`;
    $("model-note").textContent =
      `Model: ${num(m.meta.parameters)} parameters, ${m.meta.n_layers} layers, ` +
      `sees the last ${m.meta.keep} to ${m.meta.context} bytes. ` +
      (m.meta.trained
        ? "Trained on English, Hindi and Hinglish."
        : "UNTRAINED weights, for timing only: the sizes on this page mean nothing.");
  })
  .catch((e) => {
    go.textContent = "Model failed to load";
    showError(`The model could not be loaded: ${e instanceof Error ? e.message : String(e)}`);
  });
