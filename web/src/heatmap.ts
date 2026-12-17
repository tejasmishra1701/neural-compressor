// Turning per-byte costs into per-character costs for the heat map.
//
// The model works on bytes, but people read characters, and a character can be
// several bytes (a Devanagari letter is 3, and a letter with its vowel sign is
// 6 or more). A "character" here is what a reader would call one: a grapheme
// cluster. Splitting inside one would also break how the script is drawn.

export interface Segment {
  text: string;
  /** Byte range [start, end) of this character in the UTF-8 input. */
  start: number;
  end: number;
}

const utf8 = new TextEncoder();

export function splitCharacters(text: string): string[] {
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    const seg = new Intl.Segmenter(undefined, { granularity: "grapheme" });
    return Array.from(seg.segment(text), (s) => s.segment);
  }
  return Array.from(text); // code points: good enough where Segmenter is missing
}

export function segments(text: string): Segment[] {
  let at = 0;
  return splitCharacters(text).map((t) => {
    const start = at;
    at += utf8.encode(t).length;
    return { text: t, start, end: at };
  });
}

/** Total cost of one character: the sum over its bytes. */
export function segmentBits(seg: Segment, bits: ArrayLike<number>): number {
  let sum = 0;
  for (let i = seg.start; i < seg.end; i++) sum += bits[i];
  return sum;
}

/** Colour steps: a character costing under EDGES[i] bits falls in bin i.
 *  Uneven on purpose: most characters are cheap, and the detail is there. */
export const EDGES = [1, 2, 4, 6, 9, 12];
export const BIN_LABELS = ["under 1", "1–2", "2–4", "4–6", "6–9", "9–12", "12 or more"];

export function bin(bits: number): number {
  let b = 0;
  while (b < EDGES.length && bits >= EDGES[b]) b++;
  return b;
}
