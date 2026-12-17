// Integer arithmetic coder with 32-bit state: a port of src/nc/coder.py.
// That file explains the method; this one only notes what differs in JavaScript.
//
// JavaScript numbers are 64-bit floats, which hold integers exactly up to 2^53.
// The largest product here is width * count <= 2^32 * 2^16 = 2^48, so plain
// numbers are exact and BigInt is not needed. Two things to respect:
//  - no bitwise operators on the state (they truncate to 32 bits *signed*);
//    doubling is written `x * 2`, not `x << 1`;
//  - integer division is Math.floor(a / b). The float quotient is within one
//    part in 2^53 of the true one, and the true quotient is never closer than
//    one part in 2^48 to the next integer, so the floor is always right.
//
// tests/coder.test.ts checks this file byte for byte against vectors that
// coder.py produced.

const FULL = 2 ** 32;
const HALF = FULL / 2;
const QUARTER = FULL / 4;
const MASK = FULL - 1;

/** Largest allowed frequency total, as in coder.py. */
export const MAX_TOTAL = 1 << 16;

/** A cumulative table: symbol s owns [cum[s], cum[s + 1]) out of cum[last]. */
export type Cum = ArrayLike<number>;

export class Encoder {
  private low = 0;
  private high = MASK;
  private pending = 0; // bits owed to the output but not yet decided
  private out: number[] = [];
  private acc = 0; // bits collected towards the next output byte
  private nacc = 0;

  private push(bit: number): void {
    this.acc = (this.acc << 1) | bit; // at most 8 bits: bitwise is safe here
    if (++this.nacc === 8) {
      this.out.push(this.acc);
      this.acc = this.nacc = 0;
    }
  }

  /** Write one decided bit, then the pending bits, which are its opposite. */
  private emit(bit: number): void {
    this.push(bit);
    for (; this.pending > 0; this.pending--) this.push(bit ^ 1);
  }

  encode(cum: Cum, symbol: number): void {
    const lo = cum[symbol];
    const hi = cum[symbol + 1];
    const total = cum[cum.length - 1];
    if (lo === hi) throw new Error(`symbol ${symbol} has zero frequency and cannot be encoded`);

    const width = this.high - this.low + 1;
    let high = this.low + Math.floor((width * hi) / total) - 1;
    let low = this.low + Math.floor((width * lo) / total);

    for (;;) {
      if (high < HALF) {
        this.emit(0);
      } else if (low >= HALF) {
        this.emit(1);
        low -= HALF;
        high -= HALF;
      } else if (low >= QUARTER && high < 3 * QUARTER) {
        this.pending++;
        low -= QUARTER;
        high -= QUARTER;
      } else {
        break;
      }
      low = low * 2;
      high = high * 2 + 1;
    }
    this.low = low;
    this.high = high;
  }

  finish(): Uint8Array {
    this.pending++;
    this.emit(this.low < QUARTER ? 0 : 1);
    if (this.nacc > 0) {
      this.out.push(this.acc << (8 - this.nacc));
      this.acc = this.nacc = 0;
    }
    return Uint8Array.from(this.out);
  }
}

export class Decoder {
  private low = 0;
  private high = MASK;
  private code = 0; // a 32-bit window onto the encoded number
  private pos = 0;
  private readonly nbits: number;

  constructor(private readonly data: Uint8Array) {
    this.nbits = data.length * 8;
    for (let i = 0; i < 32; i++) this.code = this.code * 2 + this.readBit();
  }

  private readBit(): number {
    const pos = this.pos++;
    if (pos >= this.nbits) return 0; // past the end reads as zeros
    return (this.data[pos >> 3] >> (7 - (pos & 7))) & 1;
  }

  decode(cum: Cum): number {
    const total = cum[cum.length - 1];
    const width = this.high - this.low + 1;
    const value = Math.floor(((this.code - this.low + 1) * total - 1) / width);

    // Binary search for the symbol whose slice contains `value`:
    // the last s with cum[s] <= value.
    let a = 0;
    let b = cum.length - 1;
    while (b - a > 1) {
      const mid = (a + b) >> 1;
      if (cum[mid] <= value) a = mid;
      else b = mid;
    }
    const symbol = a;

    let high = this.low + Math.floor((width * cum[symbol + 1]) / total) - 1;
    let low = this.low + Math.floor((width * cum[symbol]) / total);
    let code = this.code;
    for (;;) {
      if (high < HALF) {
        // top bit settled as 0: nothing to subtract
      } else if (low >= HALF) {
        low -= HALF;
        high -= HALF;
        code -= HALF;
      } else if (low >= QUARTER && high < 3 * QUARTER) {
        low -= QUARTER;
        high -= QUARTER;
        code -= QUARTER;
      } else {
        break;
      }
      low = low * 2;
      high = high * 2 + 1;
      code = code * 2 + this.readBit();
    }
    this.low = low;
    this.high = high;
    this.code = code;
    return symbol;
  }
}
