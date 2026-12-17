import { describe, expect, it } from "vitest";
import { bin, BIN_LABELS, EDGES, segmentBits, segments } from "../src/heatmap";

describe("heat map characters", () => {
  it("covers every byte exactly once, in order", () => {
    const text = "Hi, नमस्ते! Kya हाल है? 🙂\nok";
    const segs = segments(text);
    const total = new TextEncoder().encode(text).length;
    expect(segs[0].start).toBe(0);
    expect(segs[segs.length - 1].end).toBe(total);
    for (let i = 1; i < segs.length; i++) expect(segs[i].start).toBe(segs[i - 1].end);
    expect(segs.map((s) => s.text).join("")).toBe(text);
  });

  it("keeps a letter and its vowel sign together", () => {
    // "कि" is two code points (ka + vowel sign i), six bytes, one character.
    const segs = segments("कि");
    expect(segs).toEqual([{ text: "कि", start: 0, end: 6 }]);
  });

  it("sums a character's bytes", () => {
    const [a, b] = segments("aक");
    const bits = [0.5, 1, 2, 3];
    expect(segmentBits(a, bits)).toBe(0.5);
    expect(segmentBits(b, bits)).toBe(6);
  });

  it("bins costs at the edges", () => {
    expect([0, 0.99, 1, 3.9, 4, 8.9, 11.9, 12, 40].map(bin)).toEqual([0, 0, 1, 2, 3, 4, 5, 6, 6]);
    expect(BIN_LABELS.length).toBe(EDGES.length + 1);
  });
});
