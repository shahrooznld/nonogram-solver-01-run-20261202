// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// Architecture: exact line DP (forward/backward counting tables) giving forced
// cells and fill marginals; DFS with line propagation + probing for small/medium
// puzzles; iterated local search (rows always hold a valid placement, cost is the
// column violation) for large puzzles. Fully deterministic: seeded PRNG only,
// budgets counted in work, never the clock. Every instance always gets a
// well-formed, row-valid grid.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Deterministic PRNG: FNV-1a seed from the puzzle text, mulberry32 stream.
// ---------------------------------------------------------------------------
function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Rng = { next: () => number; int: (n: number) => number };
function makeRng(seed: number): Rng {
  const next = mulberry32(seed);
  return { next, int: (n: number) => Math.floor(next() * n) };
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------
type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function lineClueOf(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(puz: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puz;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    const c = lineClueOf(buf.subarray(0, W));
    if (c.length !== puz.rows[y]!.length) return false;
    for (let i = 0; i < c.length; i++) if (c[i] !== puz.rows[y]![i]) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    const c = lineClueOf(buf.subarray(0, H));
    if (c.length !== puz.cols[x]!.length) return false;
    for (let i = 0; i < c.length; i++) if (c[i] !== puz.cols[x]![i]) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line DP. Counts placements (floats; relative marginals are what matter),
// derives forced cells and per-cell fill marginals. Scratch buffers are reused
// and fully re-initialised on every call.
// ---------------------------------------------------------------------------
class LineDP {
  maxL: number;
  fwd: Float64Array;
  bwd: Float64Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.fwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxL + 2));
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
  }

  // Solves one line exactly. Writes forced values for unknown cells into `out`
  // (known cells copied through), and fill probabilities into `marg` when given.
  // Returns false on contradiction.
  solve(line: Int8Array, clue: number[], out: Int8Array, marg: Float64Array | null): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b]! - eb[a]! === 0;
    const noFilled = (a: number, b: number): boolean => fb[b]! - fb[a]! === 0;

    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      fwd[j * W1] = 0;
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1]!;
        }
        fwd[base + i] = v;
      }
    }
    const total = fwd[k * W1 + L]!;
    if (total === 0) return false;

    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      bwd[j * W2 + L] = 0;
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? bwd[base + i + 1]! : 0;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) v += bwd[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1]!;
        }
        bwd[base + i] = v;
      }
    }

    for (let c = 0; c < L; c++) {
      if (line[c] !== UNKNOWN) {
        out[c] = line[c]!;
        if (marg) marg[c] = line[c] === FILLED ? 1 : 0;
        continue;
      }
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c]! > 0 && bwd[j * W2 + c + 1]! > 0) {
          canEmpty = true;
          break;
        }
      }
      let fillWays = 0;
      for (let j = 0; j < k; j++) {
        const len = clue[j]!;
        const lo = Math.max(0, c - len + 1);
        const hi = Math.min(c, L - len);
        for (let s = lo; s <= hi; s++) {
          const e = s + len;
          if (!noEmpty(s, e)) continue;
          let left: number;
          if (j === 0) left = noFilled(0, s) ? 1 : 0;
          else left = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1]! : 0;
          if (left === 0) continue;
          let right: number;
          if (j === k - 1) right = noFilled(e, L) ? 1 : 0;
          else right = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1]! : 0;
          if (right === 0) continue;
          fillWays += left * right;
        }
      }
      if (fillWays === 0 && !canEmpty) return false;
      if (fillWays > 0 && !canEmpty) out[c] = FILLED;
      else if (canEmpty && fillWays === 0) out[c] = EMPTY;
      else out[c] = UNKNOWN;
      if (marg) marg[c] = fillWays / total;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Work budget: counts line-DP calls per puzzle (and globally across the run).
// Deterministic. The global cap bounds total wall time: the 40-50 tier can
// need ~260k calls on a hard draw, so its per-puzzle cap is 300k, but the
// run as a whole never spends more than the global cap on exact search.
// ---------------------------------------------------------------------------
type SharedBudget = { calls: number; limit: number };
type Ctx = { dp: LineDP; calls: number; callLimit: number; over: boolean; shared: SharedBudget };
function makeCtx(puz: Puzzle, callLimit: number, shared: SharedBudget): Ctx {
  let maxK = 0;
  for (const r of puz.rows) maxK = Math.max(maxK, r.length);
  for (const c of puz.cols) maxK = Math.max(maxK, c.length);
  return {
    dp: new LineDP(Math.max(puz.width, puz.height), maxK),
    calls: 0,
    callLimit,
    over: false,
    shared,
  };
}
function dpCall(ctx: Ctx): boolean {
  if (++ctx.calls > ctx.callLimit || ++ctx.shared.calls > ctx.shared.limit) {
    ctx.over = true;
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, from dirty lines. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. `grid` is changed in place.
// ---------------------------------------------------------------------------
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

function propagate(
  puz: Puzzle,
  grid: Int8Array,
  ctx: Ctx,
  dirtyRows: Uint8Array | null,
  dirtyCols: Uint8Array | null,
): Status {
  const { width: W, height: H } = puz;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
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
      if (!dpCall(ctx)) return 'budget';
      if (!ctx.dp.solve(rowBuf, puz.rows[y]!, rowOut, null)) return 'contradiction';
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
      if (!dpCall(ctx)) return 'budget';
      if (!ctx.dp.solve(colBuf, puz.cols[x]!, colOut, null)) return 'contradiction';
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

// ---------------------------------------------------------------------------
// Probing: try each unknown cell both ways (propagation on a copy). A value
// that contradicts is ruled out; cells both trials agree on are fixed.
// `cellCap` bounds how many cells one call tries; `callCap` bounds DP calls.
// ---------------------------------------------------------------------------
function probe(puz: Puzzle, grid: Int8Array, ctx: Ctx, cellCap: number, callCap: number): Status {
  const { width: W, height: H } = puz;
  const startCalls = ctx.calls;
  let tried = 0;
  for (let pass = 0; pass < 100; pass++) {
    let moved = false;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown === 0) return verifyGrid(puz, grid) ? 'solved' : 'contradiction';
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (tried >= cellCap || ctx.calls - startCalls >= callCap) return 'stuck';
      tried++;
      const y = (cell / W) | 0;
      const x = cell % W;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[y] = 1;
      dc[x] = 1;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const stA = propagate(puz, gA, ctx, dr, dc);
      if (stA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      if (stA === 'budget') return 'budget';
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      dr2[y] = 1;
      dc2[x] = 1;
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const stB = propagate(puz, gB, ctx, dr2, dc2);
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
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
          grid[i] = gA[i]!;
          agreed = true;
        }
      }
      if (agreed) {
        const st = propagate(puz, grid, ctx, null, null);
        if (st !== 'stuck') return st;
        moved = true;
        continue;
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// DFS with propagation + probing. Branch cell: first unknown cell of the
// shortest line. Value order by the cell's fill marginal on its row.
// ---------------------------------------------------------------------------
function branchCell(puz: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puz;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function settle(puz: Puzzle, grid: Int8Array, ctx: Ctx, depth: number): Status {
  const st = propagate(puz, grid, ctx, null, null);
  if (st !== 'stuck') return st;
  // Probe at every node, uncapped: a truncated probe leaves the node
  // under-determined and blows up the search tree far more than the calls
  // it saves (measured: setB i005 needs 243k calls uncapped, >2M capped).
  // The per-puzzle and global DP budgets bound the total cost.
  return probe(puz, grid, ctx, 100000, Infinity);
}

function dfs(puz: Puzzle, grid: Int8Array, ctx: Ctx, depth: number): Int8Array | null {
  const st = settle(puz, grid, ctx, depth);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  const cell = branchCell(puz, grid);
  if (cell < 0) return null;
  // Value order by the row marginal of the branch cell.
  const { width: W } = puz;
  const y = (cell / W) | 0;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const marg = new Float64Array(W);
  for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
  let pFill = 0.5;
  if (dpCall(ctx) && ctx.dp.solve(rowBuf, puz.rows[y]!, rowOut, marg)) {
    pFill = marg[cell % W]!;
  } else if (ctx.over) {
    return null;
  }
  const order = pFill >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(puz, g, ctx, depth + 1);
    if (r) return r;
    if (ctx.over) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Row completion: a valid placement for a row clue, consistent with the row's
// known cells when possible, else the leftmost placement. Guarantees a
// row-valid grid, so every instance is always answered in the stated format.
// ---------------------------------------------------------------------------
function completeRow(puz: Puzzle, known: Int8Array, y: number): Int8Array {
  const { width: W } = puz;
  const clue = puz.rows[y]!;
  const out = new Int8Array(W).fill(EMPTY);
  // Greedy earliest placement consistent with `known`, via feasibility DP.
  const dp = new LineDP(W, clue.length);
  const tmp = new Int8Array(W);
  const marg = new Float64Array(W);
  // First try: is there any placement consistent with the known cells?
  const consistent = dp.solve(known, clue, tmp, null);
  const probe = consistent ? known : new Int8Array(W); // all unknown when inconsistent
  // Walk blocks left to right, placing each as early as feasible.
  let pos = 0;
  for (let j = 0; j < clue.length; j++) {
    const len = clue[j]!;
    let placed = -1;
    for (let s = pos; s + len <= W; s++) {
      // cells [s, s+len) must be fillable (not EMPTY in probe), and the cell
      // before must be empty-able (not FILLED in probe, unless s === 0).
      let ok = true;
      for (let c = s; c < s + len; c++) if (probe[c] === EMPTY) ok = false;
      if (!ok) continue;
      if (s > 0 && probe[s - 1] === FILLED) continue;
      // remaining blocks must fit after e+1
      let rem = 0;
      for (let t = j + 1; t < clue.length; t++) rem += clue[t]! + 1;
      if (s + len + rem > W && j < clue.length - 1) continue;
      placed = s;
      break;
    }
    if (placed < 0) {
      // Should not happen for a consistent probe; fall back to leftmost.
      placed = pos;
    }
    for (let c = placed; c < placed + len; c++) out[c] = FILLED;
    pos = placed + len + 1;
  }
  // If the greedy walk disagrees with known cells (inconsistent case), the
  // leftmost placement above is still a valid placement for the clue.
  void marg;
  return out;
}

function rowValidGrid(puz: Puzzle, grid: Int8Array): Int8Array {
  const { width: W, height: H } = puz;
  const out = new Int8Array(W * H);
  for (let y = 0; y < H; y++) {
    const known = new Int8Array(W);
    for (let x = 0; x < W; x++) known[x] = grid[y * W + x]!;
    const row = completeRow(puz, known, y);
    for (let x = 0; x < W; x++) out[y * W + x] = row[x]!;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Iterated local search for large puzzles (and as an exact-search fallback).
// Rows always hold a valid placement; cost is the sum over columns of the
// minimum flips needed to satisfy the column clue. Deterministic: seeded PRNG,
// move-count budget, temperature by move index.
// ---------------------------------------------------------------------------
function colMinFlips(col: Int8Array, clue: number[], prev: Float64Array, cur: Float64Array): number {
  const H = col.length;
  const k = clue.length;
  const filledBefore = new Int32Array(H + 1);
  for (let i = 0; i < H; i++) filledBefore[i + 1] = filledBefore[i]! + col[i]!;
  const flipsToFill = (a: number, b: number): number => (b - a) - (filledBefore[b]! - filledBefore[a]!);
  const INF = 1e9;
  // f[j][i]: min flips for first j blocks within first i cells.
  for (let i = 0; i <= H; i++) prev[i] = filledBefore[i]!; // j = 0: flip all filled to empty
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    cur[0] = INF;
    for (let i = 1; i <= H; i++) {
      let v = cur[i - 1]! + col[i - 1]!; // cell i-1 empty
      const s = i - len;
      if (s >= 0) {
        let cand: number;
        if (j === 1) cand = filledBefore[s]! + flipsToFill(s, i);
        else if (s >= 1) cand = prev[s - 1]! + col[s - 1]! + flipsToFill(s, i);
        else cand = INF;
        if (cand < v) v = cand;
      }
      cur[i] = v;
    }
    for (let i = 0; i <= H; i++) prev[i] = cur[i]!;
  }
  return prev[H]!;
}

function samplePlacement(L: number, clue: number[], rng: Rng): Int8Array {
  // Constructive sampler: pick each block start uniformly among feasible
  // starts. Placements are near-uniform and the ILS only needs variety.
  const out = new Int8Array(L);
  let pos = 0;
  const k = clue.length;
  for (let j = 0; j < k; j++) {
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t]! + 1;
    const last = L - clue[j]! - rem;
    const s = pos + rng.int(last - pos + 1);
    for (let c = s; c < s + clue[j]!; c++) out[c] = FILLED;
    pos = s + clue[j]! + 1;
  }
  return out;
}

function ils(puz: Puzzle, rng: Rng, moveBudget: number): Int8Array {
  const { width: W, height: H } = puz;
  const flipPrev = new Float64Array(H + 1);
  const flipCur = new Float64Array(H + 1);
  const rows: Int8Array[] = [];
  for (let y = 0; y < H; y++) rows.push(samplePlacement(W, puz.rows[y]!, rng));
  const colBuf = new Int8Array(H);
  const colCost = (x: number, overrideY: number, overrideRow: Int8Array | null): number => {
    for (let y = 0; y < H; y++) {
      colBuf[y] = y === overrideY && overrideRow ? overrideRow[x]! : rows[y]![x]!;
    }
    return colMinFlips(colBuf, puz.cols[x]!, flipPrev, flipCur);
  };
  const costs = new Int32Array(W);
  let total = 0;
  for (let x = 0; x < W; x++) {
    costs[x] = colCost(x, -1, null);
    total += costs[x]!;
  }
  const gridOf = (): Int8Array => {
    const g = new Int8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) g[y * W + x] = rows[y]![x]!;
    return g;
  };
  let best = gridOf();
  let bestCost = total;
  if (total === 0) return best;
  let sinceImprove = 0;
  const T0 = 2.0;
  const T1 = 0.05;
  for (let move = 0; move < moveBudget; move++) {
    const T = T0 * Math.pow(T1 / T0, move / moveBudget);
    const y = rng.int(H);
    const clue = puz.rows[y]!;
    const cur = rows[y]!;
    let cand: Int8Array | null = null;
    if (clue.length > 0 && rng.next() < 0.7) {
      // Shift one block by one cell.
      const j = rng.int(clue.length);
      const dir = rng.next() < 0.5 ? -1 : 1;
      // find block j's start
      let s = -1;
      let seen = -1;
      for (let x = 0; x < W; x++) {
        if (cur[x] === FILLED && (x === 0 || cur[x - 1] !== FILLED)) {
          seen++;
          if (seen === j) {
            s = x;
            break;
          }
        }
      }
      if (s < 0) continue;
      const len = clue[j]!;
      const ns = s + dir;
      if (ns < 0 || ns + len > W) continue;
      // neighbours must keep a one-cell gap
      if (j > 0) {
        // previous block end
        let pe = -1;
        let sc = -1;
        for (let x = 0; x < W; x++) {
          if (cur[x] === FILLED && (x === 0 || cur[x - 1] !== FILLED)) {
            sc++;
            if (sc === j - 1) pe = x + clue[j - 1]! - 1;
          }
        }
        if (ns <= pe) continue;
      }
      if (j < clue.length - 1) {
        let nsx = -1;
        let sc = -1;
        for (let x = 0; x < W; x++) {
          if (cur[x] === FILLED && (x === 0 || cur[x - 1] !== FILLED)) {
            sc++;
            if (sc === j + 1) nsx = x;
          }
        }
        if (ns + len >= nsx) continue;
      }
      cand = cur.slice();
      for (let c = s; c < s + len; c++) cand[c] = EMPTY;
      for (let c = ns; c < ns + len; c++) cand[c] = FILLED;
    } else {
      // Re-sample the row: try a few candidates, keep the best by delta cost.
      let bestCand: Int8Array | null = null;
      let bestDelta = Infinity;
      for (let t = 0; t < 3; t++) {
        const c2 = samplePlacement(W, clue, rng);
        let delta = 0;
        for (let x = 0; x < W; x++) {
          if (c2[x] !== cur[x]) delta += colCost(x, y, c2) - costs[x]!;
        }
        if (delta < bestDelta) {
          bestDelta = delta;
          bestCand = c2;
        }
      }
      cand = bestCand;
    }
    if (!cand) continue;
    let delta = 0;
    const changed: number[] = [];
    const newCosts: number[] = [];
    for (let x = 0; x < W; x++) {
      if (cand[x] !== cur[x]) {
        changed.push(x);
        const nc = colCost(x, y, cand);
        newCosts.push(nc);
        delta += nc - costs[x]!;
      }
    }
    if (changed.length === 0) continue;
    if (delta <= 0 || rng.next() < Math.exp(-delta / T)) {
      for (let i = 0; i < changed.length; i++) costs[changed[i]!] = newCosts[i]!;
      rows[y] = cand;
      total += delta;
      if (total < bestCost) {
        bestCost = total;
        best = gridOf();
        sinceImprove = 0;
        if (total === 0) return best;
      } else {
        sinceImprove++;
      }
    } else {
      sinceImprove++;
    }
    if (sinceImprove > 1200) {
      for (let t = 0; t < 6; t++) {
        const ry = rng.int(H);
        const rc = samplePlacement(W, puz.rows[ry]!, rng);
        for (let x = 0; x < W; x++) {
          if (rc[x] !== rows[ry]![x]) costs[x] = colCost(x, ry, rc);
        }
        rows[ry] = rc;
      }
      total = 0;
      for (let x = 0; x < W; x++) total += costs[x]!;
      sinceImprove = 0;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver.
// ---------------------------------------------------------------------------
function solvePuzzle(puz: Puzzle, text: string, shared: SharedBudget): Int8Array {
  const rng = makeRng(fnv1a(text));
  const cells = puz.width * puz.height;
  if (cells <= 2500) {
    // The 40-50 tier can need ~360k DP calls on a hard draw (setG i005:
    // 359k); smaller puzzles solve far below 150k. The shared cap bounds
    // the run total. Puzzles needing >1M calls (setH i006: 1.39M) are
    // beyond any feasible budget and stay unsolved.
    const ctx = makeCtx(puz, cells > 1000 ? 400000 : 150000, shared);
    const grid = new Int8Array(cells);
    const sol = dfs(puz, grid, ctx, 0);
    if (sol) return sol;
    // Exact search failed (budget): ILS fallback, then row-valid completion.
    const best = ils(puz, rng, 4000);
    if (verifyGrid(puz, best)) return best;
    return rowValidGrid(puz, best);
  }
  const best = ils(puz, rng, 3000);
  if (verifyGrid(puz, best)) return best;
  return rowValidGrid(puz, best);
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set.
// ---------------------------------------------------------------------------
function main(): void {
  const ids = readdirSync(I).sort();
  const shared: SharedBudget = { calls: 0, limit: 600000 };
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const puz = parsePuzzle(text);
    const grid = solvePuzzle(puz, text, shared);
    const lines: string[] = [];
    for (let y = 0; y < puz.height; y++) {
      let row = '';
      for (let x = 0; x < puz.width; x++) row += grid[y * puz.width + x] === FILLED ? '#' : '.';
      lines.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
