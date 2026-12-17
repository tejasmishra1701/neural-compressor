import { describe, expect, it } from "vitest";
import { Decoder, Encoder } from "../src/coder";
import vectors from "./fixtures/coder.json";

const hex = (bytes: Uint8Array) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
const unhex = (s: string) => Uint8Array.from(s.match(/../g) ?? [], (h) => parseInt(h, 16));

describe("arithmetic coder against vectors from coder.py", () => {
  for (const c of vectors.cases) {
    it(`encodes "${c.name}" to the same bytes`, () => {
      const enc = new Encoder();
      for (const [t, s] of c.steps) enc.encode(c.tables[t], s);
      expect(hex(enc.finish())).toBe(c.encoded);
    });
    it(`decodes "${c.name}" back to the same symbols`, () => {
      const dec = new Decoder(unhex(c.encoded));
      expect(c.steps.map(([t]) => dec.decode(c.tables[t]))).toEqual(c.steps.map(([, s]) => s));
    });
  }

  it("has cases to run", () => {
    expect(vectors.cases.length).toBeGreaterThanOrEqual(5);
  });

  it("refuses a symbol with zero frequency", () => {
    expect(() => new Encoder().encode([0, 0, 4], 0)).toThrow(/zero frequency/);
  });
});
