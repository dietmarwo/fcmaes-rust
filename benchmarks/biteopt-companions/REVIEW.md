# Review of the BiteOpt secondary-optimizer delivery

29 November 2026. The delivered patch, `fcmaes-rust-spheropt.patch`, was made
against `00110a32`, which was still `main`; it applies unchanged. The
delivered report is [RESULTS.md](RESULTS.md), unchanged. This page records
what the review reran, what it found and what it changed.

**The patch keeps every seeded run, and its SpherOpt speedup reproduces.**
The review gave Nelder–Mead, the other secondary optimizer, the same
treatment, replaced a test that could not fail, and corrected the stated
bound of the weight cache. The decision not to adopt MiniBiteOpt is the
delivered one; the review recomputed its numbers from the raw rows but did
not rerun the suites.

## The delivered numbers

A separate script recomputed the headline tables of the report from the
archived CSV files. All of these match to the printed digit:

- the full-corpus table, seven configurations on five suites (hits and mean
  calls);
- the paired rotated comparison against current Rust: 4/6, 1/82 and 2/16
  discordant pairs for Mini, SpherOpt disabled and both changes, with the
  same bootstrap intervals (20,000 resamples of the 57 functions);
- the screen of the patched crate: 1,796 of 1,796 trials with the same best
  value, number of calls and target verdict as the pinned source;
- the NIST midpoint: it meets the target in 20 of 27 fits with the supplied
  boxes and in none of 432 runs with the expanded boxes, where current Rust
  reaches 361 of 432 in 1,996 mean calls.

## Seeded replay

`replay_digest` hashes every evaluated point and the result of each run.
`bite-long` is new: seven objectives (rotated Rastrigin, Ackley, Rosenbrock
and ellipsoid, a staircase, a constant, and NaN and infinity holes),
dimensions 1 to 6, 14 and 33, six seeds, direct and deep runs of 20,000 to
40,000 evaluations. Temporary counters in a scratch copy showed what it
reaches: 2.85 million SpherOpt steps (1.26 million in dimensions up to 4,
where SpherOpt jitters the radius), 1,976 SpherOpt restarts, 1,844
Nelder–Mead restarts and all four Nelder–Mead states (202,062 reflections,
2,260 expansions, 37,863 contractions, 162,092 reduction steps).

| Kind | Runs | Delivered patch | Merged tree |
|---|---:|---:|---:|
| `bite` | 480 | 480 same | 480 same |
| `bite-long` | 672 | 672 same | 672 same |
| `mode`, `map`, `cma` | 1,714 | not run | 1,714 same |
| `de` | 576 | not run | 432 same |

The 144 DE runs that differ use `optimize_delayed` with eight threads. Two
runs of the unchanged `00110a32` binary differ in 87 of these 144 lines, so
their digests depend on thread timing, not on the change.

## Findings

1. **Correct and order-preserving.** The centroid is now accumulated row by
   row, but each coordinate still sums `value * weight * s1` over the rows in
   the same order from zero. `rotate_right` and `copy_within` move the sorted
   rows and costs exactly as the swap loop did. The cached weights are
   computed by the same expression, and `Iterator::sum` adds left to right.
2. **The cache bound was overstated.** The cycle length is
   `ceil(pop_size * eval_fac)` for one of three factors, and the initial 2.0
   is one of them. Each of the eight exponents therefore holds at most three
   weight vectors, 24 per SpherOpt, not four and 32. The code comment said
   four; it now states the bound and why.
3. **The new test could not fail.** It compared the cached weights with the
   same expression that computes them. It is replaced by
   `spher_update_matches_the_uncached_weights`: a twin with the same seed
   replays the three selector draws of each of 60 updates, and the centroid
   and radius must equal the original uncached formula bit for bit, across
   cache misses and hits. Changing the centroid term to
   `value * (weight * s1)`, the obvious next step of folding the
   normalization into the cache, makes it fail by one unit in the last
   place, so that step would change seeded runs and was not taken.
4. **Nelder–Mead still allocated about five times per step** (3.0 million
   allocations in 600,000 steps at dimension 6): clones of
   the highest vertex, of the trial point before evaluation, of the trial
   point again before replacing a vertex, of the replaced vertex inside
   `copy`, of the reduction base, and a fresh output vector. The review
   removed them. `wrap_into` and `evaluate` write into the caller's buffer,
   `accept` replaces `copy` and reads both vertices in place, the reduction
   reads its base in place, `calc_cent` sums into the stored centroid, and
   `init` splits the simplex instead of cloning its first vertex. Every
   expression and every random draw keeps its order.
5. **The caller.** Both secondary optimizers now take the same buffer from
   `real_tmp`, and their restarts borrow `best_values` instead of cloning it.

## Speed and allocations

A scratch probe called the two secondary optimizers alone and the whole
direct optimizer on the delivered cheap coupled quadratic, in three builds:
`00110a32`, the delivered patch and the merged tree. It ran 15 blocks with
the build order shuffled per workload, pinned to one core of a two-core
Intel Xeon at 2.3 GHz. Each block used a new seed; all three builds returned
the same best value and the same hash of all evaluated points in every
block. Speedups are the median of the 15 paired ratios of time before to
time after, with 95% intervals from 20,000 bootstrap resamples. Allocations
are means per run.

| Workload | Dim | Evaluations | Before, ms | Delivered patch | Merged | Allocations: before → patch → merged |
|---|---:|---:|---:|---:|---:|---|
| SpherOpt alone | 6 | 600,000 | 74.7 | 1.58 [1.54, 1.62] | 1.59 [1.57, 1.61] | 1,230,069 → 100 → 100 |
| SpherOpt alone | 14 | 600,000 | 103.3 | 1.44 [1.42, 1.45] | 1.43 [1.42, 1.43] | 1,221,364 → 100 → 100 |
| SpherOpt alone | 64 | 180,000 | 112.4 | 1.26 [1.24, 1.27] | 1.27 [1.26, 1.30] | 362,417 → 150 → 150 |
| Nelder–Mead alone | 6 | 600,000 | 61.9 | 0.99 [0.96, 1.00] | 1.83 [1.78, 1.84] | 2,996,115 → 2,996,115 → 39 |
| Nelder–Mead alone | 14 | 600,000 | 110.7 | 0.95 [0.93, 1.07] | 1.33 [1.30, 1.49] | 2,993,689 → 2,993,689 → 70 |
| Nelder–Mead alone | 64 | 180,000 | 119.8 | 1.00 [1.00, 1.03] | 1.07 [1.06, 1.12] | 885,905 → 885,905 → 270 |
| Direct BiteOpt | 6 | 600,000 | 227.4 | 1.04 [1.04, 1.08] | 1.07 [1.05, 1.10] | 468,323 → 211,893 → 93,887 |
| Direct BiteOpt | 14 | 600,000 | 265.7 | 1.06 [1.05, 1.18] | 1.05 [1.00, 1.07] | 406,503 → 123,081 → 93,035 |
| Direct BiteOpt | 64 | 180,000 | 251.5 | 1.02 [0.93, 1.11] | 1.04 [1.01, 1.14] | 89,095 → 23,938 → 23,937 |

The delivered SpherOpt speedups (1.14 to 1.37) reproduce and are larger on
this host. For the whole optimizer the two builds do not differ beyond the
intervals: the main generators take most of the time, and at dimension 64
Nelder–Mead hardly runs within 180,000 evaluations. The remaining
allocations of a direct run, 0.13 to 0.16 per evaluation, come from the rest
of the optimizer and were not part of this change.

## Checks

| Check | Result |
|---|---|
| `cargo fmt --all --check` | clean |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | clean |
| `cargo test --workspace --locked` | 456 passed |
| `cargo +1.88.0 check` | not run here (toolchain download blocked); the CI job covers it |
