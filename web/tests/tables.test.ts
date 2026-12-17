import { describe, expect, it } from "vitest";
import { Decoder, Encoder } from "../src/coder";
import { logitsToCum, symbolBits, TOTAL } from "../src/tables";

// A small deterministic generator, so the tests need no fixture.
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
}

function randomLogits(seed: number, scale: number): Float32Array {
  const r = rng(seed);
  return Float32Array.from({ length: 256 }, () => (r() - 0.5) * scale);
}

describe("logits to frequency table", () => {
  it("sums to 65536 with every byte at least 1, whatever the logits", () => {
    for (const scale of [0, 1, 10, 100, 2000]) {
      const cum = logitsToCum(randomLogits(scale + 1, scale));
      expect(cum.length).toBe(257);
      expect(cum[0]).toBe(0);
      expect(cum[256]).toBe(TOTAL);
      for (let i = 0; i < 256; i++) expect(cum[i + 1] - cum[i]).toBeGreaterThanOrEqual(1);
    }
  });

  it("gives equal logits equal shares", () => {
    const cum = logitsToCum(new Float32Array(256));
    // 65280 / 256 = 255 each, plus the 1 every byte starts with; nothing left over.
    for (let i = 0; i < 256; i++) expect(cum[i + 1] - cum[i]).toBe(256);
    expect(symbolBits(cum, 7)).toBe(8);
  });

  it("gives a certain byte nearly everything, and the rest one each", () => {
    const logits = new Float32Array(256).fill(-50);
    logits[65] = 50;
    const cum = logitsToCum(logits);
    expect(cum[66] - cum[65]).toBe(TOTAL - 255);
    expect(symbolBits(cum, 65)).toBeLessThan(0.006);
    expect(symbolBits(cum, 66)).toBe(16);
  });

  it("is the same table every time for the same logits", () => {
    const logits = randomLogits(9, 12);
    expect(Array.from(logitsToCum(logits))).toEqual(Array.from(logitsToCum(logits)));
  });

  it("rejects NaN and infinity", () => {
    const logits = new Float32Array(256);
    logits[3] = NaN;
    expect(() => logitsToCum(logits)).toThrow(/NaN/);
    logits[3] = Infinity;
    expect(() => logitsToCum(logits)).toThrow(/infinity/);
  });

  it("round-trips through the coder at about the ideal size", () => {
    const r = rng(42);
    const tables = Array.from({ length: 300 }, (_, i) => logitsToCum(randomLogits(i, 8)));
    const symbols = tables.map(() => Math.floor(r() * 256));
    const enc = new Encoder();
    let ideal = 0;
    tables.forEach((cum, i) => {
      enc.encode(cum, symbols[i]);
      ideal += symbolBits(cum, symbols[i]);
    });
    const bytes = enc.finish();
    const dec = new Decoder(bytes);
    expect(tables.map((cum) => dec.decode(cum))).toEqual(symbols);
    expect(Math.abs(bytes.length - ideal / 8)).toBeLessThanOrEqual(2);
  });
});
