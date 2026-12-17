import { describe, expect, it } from "vitest";
import { compress, decompress, lengthHeaderBytes } from "../src/codec";
import { Stepper } from "../src/stepper";
import { fakeStep, meta } from "./fake";

const fresh = (context = 16) => {
  const m = meta(context);
  return new Stepper(m, fakeStep(m));
};
const utf8 = (s: string) => new TextEncoder().encode(s);

describe("codec", () => {
  const samples: Record<string, Uint8Array> = {
    empty: new Uint8Array(0),
    "one byte": Uint8Array.of(200),
    "repeats (cheap for the fake model)": utf8("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    "three scripts": utf8("The model reads bytes. यह मॉडल बाइट पढ़ता है। Kya baat hai yaar, bahut accha!"),
    "every byte value": Uint8Array.from({ length: 256 }, (_, i) => i),
  };

  for (const [name, data] of Object.entries(samples)) {
    it(`round-trips ${name}`, async () => {
      const { payload, bits } = await compress(data, fresh());
      expect(bits.length).toBe(data.length);
      const back = await decompress(payload, data.length, fresh());
      expect(Array.from(back)).toEqual(Array.from(data));
      // The payload is about the sum of the per-byte costs (within 2 bytes).
      const ideal = bits.reduce((a, b) => a + b, 0) / 8;
      expect(Math.abs(payload.length - ideal)).toBeLessThanOrEqual(2);
    });
  }

  it("spends less on bytes the model expects", async () => {
    const { bits } = await compress(utf8("aaaaaaaaaa"), fresh());
    // After the first, each "a" follows an "a", which the fake model favours.
    expect(bits[5]).toBeLessThan(2);
    const surprise = await compress(utf8("aaaaaZaaaa"), fresh());
    expect(surprise.bits[5]).toBeGreaterThan(6);
  });

  it("is the same payload every time", async () => {
    const data = samples["three scripts"];
    const a = await compress(data, fresh());
    const b = await compress(data, fresh());
    expect(Array.from(a.payload)).toEqual(Array.from(b.payload));
  });

  it("cannot be decoded by a different model", async () => {
    const data = samples["three scripts"];
    const { payload } = await compress(data, fresh(16));
    const back = await decompress(payload, data.length, fresh(8)); // another window size
    expect(Array.from(back)).not.toEqual(Array.from(data));
  });

  it("reports progress once per byte and waits for it", async () => {
    const data = utf8("hello");
    const seen: number[] = [];
    await compress(data, fresh(), async (done, total) => {
      await Promise.resolve();
      seen.push(done * 10 + total);
    });
    expect(seen).toEqual([15, 25, 35, 45, 55]);
  });

  it("counts the bytes of the length header", () => {
    expect([0, 127, 128, 16383, 16384].map(lengthHeaderBytes)).toEqual([1, 1, 2, 2, 3]);
  });
});
