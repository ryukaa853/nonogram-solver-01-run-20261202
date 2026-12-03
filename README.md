[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ryukaa853/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ryukaa853/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver — exact DP line solving + probing + placement-branching search

A nonogram solver for make.fun's `nonogram-solver-01-run-20261202` bounty
($150 in USDC). `main.ts` (Node 22, no dependencies) reads a set of 10
puzzles from `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
for each.

## How it works

1. **Propagate.** Every row and column is solved exactly by a
   forward/backward dynamic program over its block placements; cells every
   placement agrees on are fixed. Only lines touched by a change are
   re-solved, and all scratch buffers are reused, so the hot loop allocates
   nothing.
2. **Probe.** Unknown cells are tried both ways (with propagation); a value
   that contradicts is ruled out, and cells both trials agree on are fixed.
   Cells are tried most-constrained first. Probing is strong on small and
   medium puzzles and is capped hard on large ones, where a single cell
   rarely cascades.
3. **Search.** Depth-first, propagation only at each node (a node must stay
   cheap so thousands can be explored). The branch line is the one with the
   fewest placements among lines with few unknowns; the solver branches over
   that line's placements when there are few (each branch fixes a whole line
   at once), or over its most uncertain single cell otherwise, likelier
   value first (fill probabilities come from a placement-counting DP). Any
   grid satisfying every clue counts, so the search stops at the first
   solution found.

All budgets are counted in line solves, never in wall time, so two runs on
the same set produce byte-identical output. No network, no clock, no
randomness.

## Measured results (kit `grade-local`, practice set)

| | |
|---|---|
| Score | **600,000** (6 of 10 puzzles solved: i001–i006) |
| House baseline (line-guess 1.0.0) | 200,000 (2 of 10) |
| Format | all 10 answered, passed |
| Wall | 18.1 s / 17.9 s of the 60 s budget (30%) |
| Determinism | two executions reproduced byte for byte |

The 60–70 puzzles (i007–i010) resist both probing and systematic search:
a 2,000,000-work depth-first search still fails on practice i007, and a
simulated-annealing local search over row placements plateaus at cost ~70,
so the entry caps their budgets hard and banks the wins it can prove
instead. The same build scores 600,000 on a freshly drawn set (testA) and
500,000 on another (testB), where one 41×42 puzzle defeats even the kit's
own probing search at a 1,000,000-work budget.

## Layout

- `main.ts` — the whole solver (entrypoint, run as `node /bot/main.ts`)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/owner.json` — payout wallet

<sub>Entered on [make.fun](https://make.fun/?ref=8tc4hwe6&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
