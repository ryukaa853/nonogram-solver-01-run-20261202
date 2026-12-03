// Nonogram solver: exact DP line solving + probing + depth-first search with
// line-placement branching.
//
// Approach (written from scratch for this bounty):
//  1. Propagate: every row/column is solved exactly by a forward/backward DP
//     over its block placements; cells every placement agrees on are fixed.
//     Only lines touched by a change are re-solved.
//  2. Probe: unknown cells are tried both ways (with propagation); a value
//     that contradicts is ruled out, and cells both trials agree on are
//     fixed. Cells are tried most-constrained first. Probing is strong on
//     small and medium puzzles and is capped hard on large ones, where a
//     single cell rarely cascades.
//  3. Search: depth-first, propagation only at each node (no probing: a
//     node must stay cheap so thousands can be explored). The branch line
//     is the one with the fewest placements among lines with few unknowns;
//     the solver branches over that line's placements when there are few
//     (each branch fixes a whole line at once), or over its most uncertain
//     single cell otherwise, likelier value first. Any grid satisfying
//     every clue counts, so the search stops at the first solution found.
// All budgets are counted in line solves, never in wall time, so two runs
// on the same set produce byte-identical output. No network, no clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted in line solves). Calibrated on the practice set plus
// freshly drawn sets from the kit generator.
const PROBE_PASS_MAX = 8;
const PLACEMENT_BRANCH_MAX = 48;
const BRANCH_LINE_MAX_UNKNOWN = 12;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Per-puzzle reusable scratch: every hot buffer is allocated once, so the
// solver allocates nothing in its inner loops. The DP tables are cleared
// over exactly the rows they write, because the recurrences read edge cells
// (fwd[j][0], bwd[j][L]) they never write.
// ---------------------------------------------------------------------------
interface State {
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  fCnt: Float64Array;
  bCnt: Float64Array;
  prob: Float64Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
}

function makeState(maxL: number, maxK: number): State {
  return {
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    fCnt: new Float64Array((maxK + 1) * (maxL + 1)),
    bCnt: new Float64Array((maxK + 1) * (maxL + 2)),
    prob: new Float64Array(maxL),
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(maxL),
    rowOut: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
  };
}

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY, `clue` its block
// lengths, `out` receives the forced values (UNKNOWN where placements
// disagree). Returns false on contradiction.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: State): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = s.fwd;
  const bwd = s.bwd;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  const eb = s.emptyBefore;
  const fb = s.filledBefore;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && eb[i]! - eb[st]! === 0) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && eb[e]! - eb[i]! === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = s.canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = s.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (eb[st + len]! - eb[st]! !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Number of placements of `clue` consistent with `line` (a double; counts
// here stay far below 2^53). Only meaningful when the line is consistent.
function linePlacementCount(line: Int8Array, clue: number[], s: State): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const fCnt = s.fCnt;
  fCnt.fill(0, 0, (k + 1) * W1);
  const eb = s.emptyBefore;
  const fb = s.filledBefore;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fCnt[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fCnt[base + i - 1]! : 0;
      const st = i - len;
      if (st >= 0 && eb[i]! - eb[st]! === 0) {
        if (j === 1) v += fCnt[st]!;
        else if (st >= 1 && line[st - 1] !== FILLED) v += fCnt[prev + st - 1]!;
      }
      fCnt[base + i] = v;
    }
  }
  return fCnt[k * W1 + L]!;
}

// Fill probability of each cell of `line` over all placements consistent
// with it. Writes into s.prob and returns it.
function lineFillProb(line: Int8Array, clue: number[], s: State): Float64Array {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fCnt = s.fCnt;
  const bCnt = s.bCnt;
  const prob = s.prob;
  fCnt.fill(0, 0, (k + 1) * W1);
  bCnt.fill(0, 0, (k + 1) * W2);
  const eb = s.emptyBefore;
  const fb = s.filledBefore;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) fCnt[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fCnt[base + i - 1]! : 0;
      const st = i - len;
      if (st >= 0 && eb[i]! - eb[st]! === 0) {
        if (j === 1) v += fCnt[st]!;
        else if (st >= 1 && line[st - 1] !== FILLED) v += fCnt[prev + st - 1]!;
      }
      fCnt[base + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) bCnt[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bCnt[base + i + 1]! : 0;
      const e = i + len;
      if (e <= L && eb[e]! - eb[i]! === 0) {
        if (j === k - 1) v += bCnt[k * W2 + e]!;
        else if (e < L && line[e] !== FILLED) v += bCnt[next + e + 1]!;
      }
      bCnt[base + i] = v;
    }
  }
  const total = fCnt[k * W1 + L]!;
  prob.fill(0, 0, L);
  if (total <= 0) return prob;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (eb[st + len]! - eb[st]! !== 0) continue;
      const left = j === 0 ? fCnt[st]! : st >= 1 && line[st - 1] !== FILLED ? fCnt[j * W1 + st - 1]! : 0;
      if (left === 0) continue;
      const e = st + len;
      const right = j === k - 1 ? bCnt[k * W2 + e]! : e < L && line[e] !== FILLED ? bCnt[(j + 1) * W2 + e + 1]! : 0;
      if (right === 0) continue;
      const w = (left * right) / total;
      for (let c = st; c < e; c++) prob[c]! += w;
    }
  }
  return prob;
}

// All placements of `clue` consistent with `line`, as FILLED/EMPTY arrays,
// or null when there are more than `cap` of them.
function enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const minLen = (j: number): number => {
    let n = 0;
    for (let t = j; t < k; t++) n += clue[t]! + (t > j ? 1 : 0);
    return n;
  };
  const rec = (j: number, pos: number): boolean => {
    if (out.length > cap) return false;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
      out.push(cur.slice());
      return true;
    }
    const len = clue[j]!;
    for (let st = pos; st + len <= L && st + minLen(j) <= L; st++) {
      let ok = true;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) {
        ok = false;
        break;
      }
      if (!ok) break;
      for (let i = st; i < st + len; i++) if (line[i] === EMPTY) {
        ok = false;
        break;
      }
      if (!ok) continue;
      if (j < k - 1 && line[st + len] === FILLED) continue;
      const saved = cur.slice(st, st + len);
      for (let i = st; i < st + len; i++) cur[i] = FILLED;
      // The cell after the last block has no separator check above, so the
      // base case must still see it: pass st+len, not st+len+1, for it.
      if (!rec(j + 1, j === k - 1 ? st + len : st + len + 1)) return false;
      for (let i = st; i < st + len; i++) cur[i] = saved[i - st]!;
      if (line[st] === FILLED) break;
    }
    return true;
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, over dirty lines only.
// ---------------------------------------------------------------------------
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface Work {
  n: number; // line solves spent
  limit: number;
}

function verifyGrid(puz: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puz;
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const row: number[] = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]!);
    if (!same(clueOf(row), puz.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(clueOf(col), puz.cols[x]!)) return false;
  }
  return true;
}

function propagate(
  puz: Puzzle,
  grid: Int8Array,
  work: Work,
  s: State,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): Status {
  const { width: W, height: H } = puz;
  const rowBuf = s.rowBuf.subarray(0, W);
  const rowOut = s.rowOut.subarray(0, W);
  const colBuf = s.colBuf.subarray(0, H);
  const colOut = s.colOut.subarray(0, H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > work.limit) return 'budget';
      if (!solveLine(rowBuf, puz.rows[y]!, rowOut, s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > work.limit) return 'budget';
      if (!solveLine(colBuf, puz.cols[x]!, colOut, s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
}

function allDirty(puz: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(puz.height).fill(1), new Uint8Array(puz.width).fill(1)];
}

function dirtyForCell(puz: Puzzle, cell: number): [Uint8Array, Uint8Array] {
  const r = new Uint8Array(puz.height);
  const c = new Uint8Array(puz.width);
  r[(cell / puz.width) | 0] = 1;
  c[cell % puz.width] = 1;
  return [r, c];
}

function dirtyForRow(puz: Puzzle, y: number): [Uint8Array, Uint8Array] {
  const r = new Uint8Array(puz.height);
  const c = new Uint8Array(puz.width).fill(1);
  r[y] = 1;
  return [r, c];
}

function dirtyForCol(puz: Puzzle, x: number): [Uint8Array, Uint8Array] {
  const r = new Uint8Array(puz.height).fill(1);
  const c = new Uint8Array(puz.width);
  c[x] = 1;
  return [r, c];
}

// ---------------------------------------------------------------------------
// Probing over a given list of cells: try each both ways; rule out
// contradicting values, adopt cells both trials agree on. Repeats until a
// pass moves nothing.
// ---------------------------------------------------------------------------
function probeCells(
  puz: Puzzle,
  grid: Int8Array,
  work: Work,
  s: State,
  cells: number[],
  maxPasses: number,
): Status {
  let status = propagate(puz, grid, work, s, ...allDirty(puz));
  if (status !== 'stuck') return status;
  for (let pass = 0; pass < maxPasses; pass++) {
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.n > work.limit) return 'budget';
      const gA = grid.slice();
      gA[cell] = FILLED;
      const stA = propagate(puz, gA, work, s, ...dirtyForCell(puz, cell));
      if (stA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      if (stA === 'budget') return 'budget';
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const stB = propagate(puz, gB, work, s, ...dirtyForCell(puz, cell));
      if (stB === 'solved') {
        grid.set(gB);
        return 'solved';
      }
      if (stB === 'budget') return 'budget';
      if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
      if (stA === 'contradiction') {
        grid.set(gB);
        moved = true;
        continue;
      }
      if (stB === 'contradiction') {
        grid.set(gA);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
          grid[i] = gA[i]!;
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const st = propagate(puz, grid, work, s, ...allDirty(puz));
        if (st !== 'stuck') return st;
      }
    }
    if (!moved) break;
    const st = propagate(puz, grid, work, s, ...allDirty(puz));
    if (st !== 'stuck') return st;
  }
  return 'stuck';
}

// Full probing: every unknown cell, most-constrained first (by the smaller
// of its row's and column's unknown counts).
function probe(puz: Puzzle, grid: Int8Array, work: Work, s: State): Status {
  const { width: W, height: H } = puz;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
    rowUnk[y]!++;
    colUnk[x]!++;
  }
  const cells: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
  cells.sort((a, b) => {
    const ka = Math.min(rowUnk[(a / W) | 0]!, colUnk[a % W]!);
    const kb = Math.min(rowUnk[(b / W) | 0]!, colUnk[b % W]!);
    return ka - kb || a - b;
  });
  return probeCells(puz, grid, work, s, cells, PROBE_PASS_MAX);
}

// ---------------------------------------------------------------------------
// Search: depth-first, propagation only at each node, placement branching.
// ---------------------------------------------------------------------------
interface LinePick {
  isRow: boolean;
  idx: number;
  unknowns: number;
}

function lineCells(puz: Puzzle, grid: Int8Array, pick: LinePick): Int8Array {
  const { width: W, height: H } = puz;
  const len = pick.isRow ? W : H;
  const buf = new Int8Array(len);
  for (let i = 0; i < len; i++) buf[i] = pick.isRow ? grid[pick.idx * W + i]! : grid[i * W + pick.idx]!;
  return buf;
}

function mostConstrainedLine(puz: Puzzle, grid: Int8Array): LinePick | null {
  const { width: W, height: H } = puz;
  let best: LinePick | null = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unknowns)) best = { isRow: true, idx: y, unknowns: n };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && (!best || n < best.unknowns)) best = { isRow: false, idx: x, unknowns: n };
  }
  return best;
}

// The branch line: among lines with few unknowns, the one with the fewest
// placements (a near-forced choice). Returns null when no line qualifies.
function branchLine(puz: Puzzle, grid: Int8Array, work: Work, s: State): (LinePick & { count: number }) | null {
  const { width: W, height: H } = puz;
  let best: (LinePick & { count: number }) | null = null;
  const consider = (isRow: boolean, idx: number, clue: number[]): void => {
    const len = isRow ? W : H;
    let n = 0;
    for (let i = 0; i < len; i++) {
      const cell = isRow ? idx * W + i : i * W + idx;
      if (grid[cell] === UNKNOWN) n++;
    }
    if (n === 0 || n > BRANCH_LINE_MAX_UNKNOWN) return;
    if (best && best.count <= 2) return;
    const buf = lineCells(puz, grid, { isRow, idx, unknowns: n });
    const count = linePlacementCount(buf, clue, s);
    work.n += 1; // a counting DP costs about one line solve
    if (count < 2) return;
    if (!best || count < best.count) best = { isRow, idx, unknowns: n, count };
  };
  for (let y = 0; y < H; y++) consider(true, y, puz.rows[y]!);
  for (let x = 0; x < W; x++) consider(false, x, puz.cols[x]!);
  return best;
}

// Settle a search node: probe the most-constrained line's cells. Only
// used for small/medium puzzles, where a probe pass is cheap and prunes
// hard; on large puzzles a node must stay cheap.
function settleNode(puz: Puzzle, grid: Int8Array, work: Work, s: State): Status {
  const pick = mostConstrainedLine(puz, grid);
  if (!pick) return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
  const cells: number[] = [];
  const { width: W, height: H } = puz;
  const len = pick.isRow ? W : H;
  for (let i = 0; i < len; i++) {
    const cell = pick.isRow ? pick.idx * W + i : i * W + pick.idx;
    if (grid[cell] === UNKNOWN) cells.push(cell);
  }
  return probeCells(puz, grid, work, s, cells, 2);
}

// `grid` enters at a fixed point. Returns a solved grid or null.
function dfs(puz: Puzzle, grid: Int8Array, work: Work, s: State, settle: boolean): Int8Array | null {
  if (work.n > work.limit) return null;
  if (settle) {
    const st = settleNode(puz, grid, work, s);
    if (st === 'solved') return grid;
    if (st !== 'stuck') return null;
    if (work.n > work.limit) return null;
  }
  const pick = branchLine(puz, grid, work, s);
  if (!pick) {
    // No line with few unknowns qualifies: fall back to the most
    // constrained line and its most uncertain single cell.
    const mc = mostConstrainedLine(puz, grid);
    if (!mc) return verifyGrid(puz, grid) ? grid : null;
    const line = lineCells(puz, grid, mc);
    const clue = mc.isRow ? puz.rows[mc.idx]! : puz.cols[mc.idx]!;
    const prob = lineFillProb(line, clue, s);
    let bestCell = -1;
    let bestScore = Infinity;
    let bestProb = 0.5;
    const { width: W, height: H } = puz;
    const len = mc.isRow ? W : H;
    for (let i = 0; i < len; i++) {
      const cell = mc.isRow ? mc.idx * W + i : i * W + mc.idx;
      if (grid[cell] !== UNKNOWN) continue;
      const d = Math.abs(prob[i]! - 0.5);
      if (d < bestScore) {
        bestScore = d;
        bestCell = cell;
        bestProb = prob[i]!;
      }
    }
    if (bestCell < 0) return null;
    const order = bestProb >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g = grid.slice();
      g[bestCell] = v;
      const st = propagate(puz, g, work, s, ...dirtyForCell(puz, bestCell));
      if (st === 'solved') return g;
      if (st === 'contradiction' || st === 'budget') continue;
      const found = dfs(puz, g, work, s, settle);
      if (found) return found;
      if (work.n > work.limit) return null;
    }
    return null;
  }
  const line = lineCells(puz, grid, pick);
  const clue = pick.isRow ? puz.rows[pick.idx]! : puz.cols[pick.idx]!;
  if (pick.count <= PLACEMENT_BRANCH_MAX) {
    const placements = enumeratePlacements(line, clue, PLACEMENT_BRANCH_MAX);
    if (placements) {
      const prob = lineFillProb(line, clue, s);
      const scored = placements.map((pl) => {
        let score = 0;
        for (let i = 0; i < pl.length; i++) score += pl[i] === FILLED ? prob[i]! : 1 - prob[i]!;
        return { pl, score };
      });
      scored.sort((a, b) => b.score - a.score);
      for (const { pl } of scored) {
        const g = grid.slice();
        const { width: W, height: H } = puz;
        if (pick.isRow) for (let x = 0; x < W; x++) g[pick.idx * W + x] = pl[x]!;
        else for (let y = 0; y < H; y++) g[y * W + pick.idx] = pl[y]!;
        const [r, c] = pick.isRow ? dirtyForRow(puz, pick.idx) : dirtyForCol(puz, pick.idx);
        const st = propagate(puz, g, work, s, r, c);
        if (st === 'solved') return g;
        if (st === 'contradiction' || st === 'budget') continue;
        const found = dfs(puz, g, work, s, settle);
        if (found) return found;
        if (work.n > work.limit) return null;
      }
      return null;
    }
  }
  // Too many placements to enumerate: single-cell branch on this line.
  const prob = lineFillProb(line, clue, s);
  let bestCell = -1;
  let bestScore = Infinity;
  let bestProb = 0.5;
  const { width: W, height: H } = puz;
  const len = pick.isRow ? W : H;
  for (let i = 0; i < len; i++) {
    const cell = pick.isRow ? pick.idx * W + i : i * W + pick.idx;
    if (grid[cell] !== UNKNOWN) continue;
    const d = Math.abs(prob[i]! - 0.5);
    if (d < bestScore) {
      bestScore = d;
      bestCell = cell;
      bestProb = prob[i]!;
    }
  }
  if (bestCell < 0) return null;
  const order = bestProb >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[bestCell] = v;
    const st = propagate(puz, g, work, s, ...dirtyForCell(puz, bestCell));
    if (st === 'solved') return g;
    if (st === 'contradiction' || st === 'budget') continue;
    const found = dfs(puz, g, work, s, settle);
    if (found) return found;
    if (work.n > work.limit) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Solve one puzzle: probe, then search. Returns a solved grid or the best
// partial grid (unknowns written as empty by the caller).
// ---------------------------------------------------------------------------
function solvePuzzle(puz: Puzzle, s: State): { grid: Int8Array; solved: boolean; work: number } {
  const cells = puz.width * puz.height;
  // Big random puzzles resist probing (a single cell rarely cascades) and
  // systematic search (a 2M-work DFS still fails on practice i007), so
  // their budgets are capped hard: the work goes where it wins instead.
  const probeLimit = cells <= 2500 ? 250000 : 10000;
  const searchLimit = cells <= 1200 ? 100000 : cells <= 2500 ? 100000 : 20000;
  const grid = new Int8Array(cells);
  const work: Work = { n: 0, limit: probeLimit };
  const status = probe(puz, grid, work, s);
  if (status === 'solved') return { grid, solved: true, work: work.n };
  work.limit = work.n + searchLimit;
  const found = dfs(puz, grid, work, s, cells <= 2500);
  if (found) return { grid: found, solved: true, work: work.n };
  return { grid, solved: false, work: work.n };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puz.height; y++) {
    let row = '';
    for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Solve smallest first: cheap wins bank work for the big puzzles, and the
  // per-puzzle budgets are counted in line solves, so order is deterministic.
  const jobs: { id: string; puz: Puzzle }[] = [];
  for (const id of ids) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    jobs.push({ id, puz });
  }
  jobs.sort((a, b) => a.puz.width * a.puz.height - b.puz.width * b.puz.height || (a.id < b.id ? -1 : 1));
  for (const { id, puz } of jobs) {
    const maxL = Math.max(puz.width, puz.height);
    const maxK = Math.max(...puz.rows.map((r) => r.length), ...puz.cols.map((c) => c.length), 1);
    const s = makeState(maxL, maxK);
    const { grid } = solvePuzzle(puz, s);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
  }
}

main();
