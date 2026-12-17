import { describe, expect, it } from "vitest";
import { Stepper, stepsFor } from "../src/stepper";
import { fakeStep, meta } from "./fake";

// The window policy written out plainly, as window_starts in src/nc/stepper.py:
// for each fed byte j, where its window begins.
function windowStarts(length: number, context: number, keep = Math.floor(context / 2)): number[] {
  const starts: number[] = [];
  let start = 0;
  let n = 0;
  for (let j = 0; j < length; j++) {
    if (n === context) {
      start = j - keep;
      n = keep;
    }
    starts.push(start);
    n++;
  }
  return starts;
}

describe("stepper window policy", () => {
  it("matches the Python examples", () => {
    expect(windowStarts(9, 4)).toEqual([0, 0, 0, 0, 2, 2, 4, 4, 6]);
    expect(windowStarts(9, 5)).toEqual([0, 0, 0, 0, 0, 3, 3, 3, 6]);
  });

  for (const [context, keep] of [[4, 2], [5, 2], [16, 8], [16, 3], [16, 0], [16, 15]]) {
    it(`feeds each byte at its place in the window (context ${context}, keep ${keep})`, async () => {
      const m = meta(context, keep);
      const calls: number[][] = [];
      const stepper = new Stepper(m, fakeStep(m, calls));
      const data = Array.from({ length: context * 3 + 2 }, (_, i) => (i * 37 + 5) % 256);
      const starts = windowStarts(data.length, context, keep);
      for (let j = 0; j < data.length; j++) {
        const before = calls.length;
        await stepper.feed(data[j]);
        // The last call is byte j at its position within the window.
        expect(calls[calls.length - 1]).toEqual([data[j], j - starts[j]]);
        // A refill re-feeds the kept bytes from position 0, in order.
        const refill = calls.slice(before, -1);
        const refilled = j > 0 && starts[j] !== starts[j - 1];
        expect(refill).toEqual(refilled ? data.slice(starts[j], j).map((b, i) => [b, i]) : []);
        if (refilled) expect(refill.length).toBe(stepper.keep);
      }
      expect(stepper.steps).toBe(calls.length);
      expect(stepsFor(data.length, context, keep)).toBe(calls.length);
    });
  }

  it("counts steps without refills inside the window", () => {
    expect(stepsFor(0, 512, 256)).toBe(0);
    expect(stepsFor(512, 512, 256)).toBe(512);
    expect(stepsFor(513, 512, 256)).toBe(513 + 256);
    expect(stepsFor(768, 512, 256)).toBe(768 + 256);
    expect(stepsFor(769, 512, 256)).toBe(769 + 512);
    expect(stepsFor(2612, 512, 64)).toBe(2612 + 5 * 64);
  });

  it("stores each byte's key where the next step can see it", async () => {
    const m = meta(8);
    const seen: number[][] = [];
    const inner = fakeStep(m);
    const stepper = new Stepper(m, async (token, pos, keys, values) => {
      // Slots 0..pos-1 of the first row, first component: the earlier tokens.
      seen.push(Array.from({ length: pos }, (_, j) => keys[j * m.head_dim]));
      return inner(token, pos, keys, values);
    });
    for (const b of [10, 20, 30]) await stepper.feed(b);
    expect(seen).toEqual([[], [10], [10, 20]]);
  });

  it("refuses a keep that leaves no room", () => {
    const m = meta(8, 8);
    expect(() => new Stepper(m, fakeStep(m))).toThrow(/keep/);
  });

  it("refuses a model file of another format", () => {
    const m = { ...meta(8), format: 2 };
    expect(() => new Stepper(m, fakeStep(m))).toThrow(/format/);
  });
});
