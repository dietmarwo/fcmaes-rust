# Rust BiteOpt on Aleksey Vaneev’s test suites

29 November 2026 · fcmaes-rust `00110a32` · upstream BiteOpt `6f3a63a0`

**Keep SpherOpt and the existing NMSeqOpt fallback in the Rust direct solver.** Replacing NMSeqOpt with MiniBiteOpt produced a small gain on shifted functions and a small loss on rotated functions. The practical improvement was a trajectory-preserving patch to SpherOpt’s internal work. Its standalone CPU speedup was 1.14–1.37×. End-to-end timings of the direct optimizer were close to parity.

## What Aleksey’s explanation predicts

The current Rust direct path starts its companion search with SpherOpt. A SpherOpt stall can give the second companion, sequential Nelder–Mead, an evaluation. Upstream places MiniBiteOpt in that second slot. Mini combines a bitmask perturbation, population differences and centroid-based moves with its own sequential Nelder–Mead. This gives the secondary solver more ways to search. A companion step still consumes one physical objective callback. A change in evaluation count is a change in the number of steps needed to hit a target.

The upstream SpherOpt also signals a stall when an individual observation fails to beat its running bound. Rust signals stalls from group-average progress. The `stall` arm uses upstream’s per-call rule and clears pending selector feedback on reinitialization. The `mini` arm retains the Rust SpherOpt rule, ports the Mini proposal families and population logic, and uses the existing Rust selector, RNG and NM implementation. Its nested simplex size is 4/3 of the Mini population. Its outer restart threshold is 128 times the dimension, with 16 times the dimension for the nested simplex. The `both` arm combines these changes. Other differences between the two complete implementations include population sizing, generators and selectors. The isolated Rust comparisons control for those differences. [Rust source](https://github.com/dietmarwo/fcmaes-rust/blob/00110a32c58c73b14dfe65fc92a8185948e16959/crates/fcmaes-core/src/biteopt.rs) · [Upstream routing](https://github.com/avaneev/biteopt/blob/6f3a63a02da75f55242a5d51edf8f5b7e4ff680c/biteopt.h) · [MiniBiteOpt](https://github.com/avaneev/biteopt/blob/6f3a63a02da75f55242a5d51edf8f5b7e4ff680c/mbopt.h) · [SpherOpt](https://github.com/avaneev/biteopt/blob/6f3a63a02da75f55242a5d51edf8f5b7e4ff680c/spheropt.h)

## Full corpus at the upstream evaluation caps

Each cell gives **target hits / mean physical calls per attempt**, averaged across all attempts including failures at the cap. All arms saw the same eight new seeds per function. Rotated and unrotated test3 instances shared the same shift, scale and box.

| Search configuration | test2, 1,856 runs | test3 shifted, 456 | test3 rotated, 456 | test4 unshifted, 608 | NIST, 216 |
|---|---:|---:|---:|---:|---:|
| Current Rust | 1,744 / 444 | 393 / 31,546 | 352 / 49,436 | 608 / 1,136 | 214 / 716 |
| Rust with Mini | 1,737 / 450 | 397 / 31,642 | 350 / 50,086 | 606 / 1,326 | 215 / 754 |
| Rust with per-call stall detection | 1,749 / 439 | 400 / 31,121 | 343 / 52,172 | 604 / 1,294 | 215 / 395 |
| Rust with Mini and per-call stalls | 1,735 / 447 | 406 / 30,076 | 338 / 53,976 | 604 / 1,432 | 213 / 666 |
| Rust with SpherOpt calls routed to NM | 1,719 / 411 | 384 / 36,960 | 271 / 77,169 | 602 / 1,462 | 216 / 161 |
| Upstream C++ | 1,752 / 459 | 407 / 29,604 | 343 / 51,668 | 607 / 1,212 | 213 / 721 |
| Rust with Mini and elite directions | 1,737 / 449 | 396 / 32,801 | 338 / 54,927 | 603 / 1,518 | 216 / 662 |

On rotated problems SpherOpt added 81 net hits and reduced mean calls by 36% relative to sending all companion evaluations to NM. On shifted problems Mini with per-call SpherOpt stalls gave 13 more hits and used 4.7% fewer calls than current Rust. On the same functions with rotations it lost 14 hits and used 9.2% more calls. Mini alone increased mean calls by 1.3% on rotations and by 16.7% on the centered 14D corpus. Upstream C++ won 14 additional shifted trials and lost nine rotated trials against current Rust.

| Rotated comparison against current Rust | Only variant succeeded | Only current Rust succeeded | Hit-rate change, percentage points | 95% function-bootstrap interval |
|---|---:|---:|---:|---:|
| mini | 4 | 6 | -0.4 | [-2.2, +1.1] |
| no-spher | 1 | 82 | -17.8 | [-26.8, -9.6] |
| both | 2 | 16 | -3.1 | [-6.1, -0.7] |

On the rotated corpus the mean calls *among successful attempts* were 13,815 for current Rust, 13,769 for Mini and 13,798 with SpherOpt disabled. This metric hides the 81 additional failures when SpherOpt is disabled. Pooled evaluations per success, calculated as total calls including failures divided by hits, were 64,043, 65,255 and 129,850 respectively. Functions have different difficulty, so pooled evaluations per success describe this particular mixture. The paired intervals use 20,000 resamples of the 57 function entries, preserving all eight paired seeds in each entry.

## What happened on stalls

On eight preselected 14D rotated functions, a second seed block gave 73/96 hits for current Rust, 68/96 for Mini, 72/96 for both changes and 54/96 with SpherOpt disabled. Keeping SpherOpt raised rotated Ackley from 1/12 to 12/12 and rotated Rosenbrock from 7/12 to 12/12. Rotated Rastrigin remained at 0/12 in all these arms. Ellipsoid remained difficult for the default at 1/12. With Mini, disabling SpherOpt on the per-call-stall variant actually **raised** Ellipsoid from 2/12 to 8/12, while lowering Ackley from 12/12 to 1/12. Robustness to rotation is function-dependent.

The trace below counts **callbacks / strict incumbent improvements / plateau recoveries**. A recovery is the first strict improvement after at least 1,000 consecutive callbacks without one. The trace covers all 96 runs per arm up to the target or the 170,000-call cap.

| Configuration | Main generators | SpherOpt | NM in current Rust or Mini’s own generators | NM inside Mini |
|---|---:|---:|---:|---:|
| Current Rust | 4,743,247 / 130,117 / 8 | 1,037,769 / 154 / 22 | 124,964 / 0 / 0 | 0 / 0 / 0 |
| Rust with Mini | 5,321,693 / 134,199 / 14 | 1,235,862 / 161 / 23 | 82,058 / 1 / 0 | 20,732 / 0 / 0 |
| Rust with Mini and per-call stalls | 5,021,363 / 128,616 / 9 | 1,117,826 / 151 / 13 | 111,458 / 2 / 1 | 28,047 / 0 / 0 |

Mini’s own generators made one direct incumbent improvement and zero plateau recoveries with the original SpherOpt scheduler. With both upstream-inspired changes, they made two improvements, one of them a recovery. The companions also supply candidates to the main population, so this attribution measures only direct improvements. The callback trace supports SpherOpt’s practical role. It gives limited evidence of a Mini rescue benefit on these particular instances.

## Startup, orientation and the NIST midpoint

The four-seed screen covered all 449 suite entries. The 14D cap in this screen was 16,000 calls. Each cell again gives hits / mean calls.

| Configuration | test2, 928 runs | Shifted, 228 | Rotated, 228 | Unshifted, 304 | NIST, 108 |
|---|---:|---:|---:|---:|---:|
| Current Rust | 873 / 444 | 162 / 8,414 | 125 / 10,472 | 303 / 895 | 107 / 643 |
| Gaussian directions | 873 / 446 | 162 / 8,467 | 122 / 10,313 | 299 / 932 | 107 / 653 |
| Elite directions | 873 / 437 | 162 / 8,358 | 122 / 10,487 | 299 / 924 | 107 / 532 |
| Elite directions and Mini | 884 / 434 | 165 / 8,239 | 121 / 10,601 | 301 / 876 | 108 / 572 |
| Interleaved companions at startup | 873 / 398 | 164 / 8,262 | 125 / 10,565 | 297 / 865 | 108 / 152 |
| One early simplex probe | 879 / 396 | 164 / 8,397 | 128 / 10,114 | 298 / 778 | 108 / 147 |

The Gaussian variant changed the directions drawn on the sphere. The elite-direction variant used two differences between ranked points from the previous cycle on half the subsequent proposals. Neither established a broad gain. Starting the existing simplex earlier made NIST much faster. Its first point is the midpoint of the box, and the midpoint **already satisfies the target on 20 of the 27 NIST fits**. We therefore repeated all 27 fits with asymmetrically expanded boxes and 16 fresh seeds. All original feasible points remained feasible, the objective and target were identical, and zero of 432 new midpoints passed. Current Rust achieved 361/432 in 1,996 mean calls. One early simplex probe achieved 360/432 in 1,957 calls. Sending every companion call to NM achieved 347/432 in 2,071 calls. The large original NIST advantage depended heavily on the supplied boxes.

## Application check

A single start, 10,000 actual evaluations, 24 paired seeds per cell, with every returned point re-evaluated. Entries are median final objective values. Lower is better. Depth four uses the same total budget across all four populations.

| GTOP problem | Depth | Current Rust | Mini | Mini and per-call stalls | Early simplex probe |
|---|---:|---:|---:|---:|---:|
| Cassini1 | 1 | 11.2186 | 11.8030 | 11.0888 | 11.0625 |
| Cassini1 | 4 | 11.0320 | 11.0320 | 11.0320 | 11.0321 |
| Cassini2 | 1 | 23.5100 | 24.9478 | 25.2487 | 24.4447 |
| Cassini2 | 4 | 24.0161 | 24.1238 | 24.5302 | 23.8523 |

Mini alone raised the median objective for both single-population Cassini problems. The depth-four Cassini1 medians were indistinguishable at the displayed precision. These fixed-budget application checks provide no basis to promote Mini as the default.

## Implementation improvement

The supplied patch reuses the normalized trial and decoded candidate buffer, moves sorted population rows in bulk, and accumulates the centroid row by row while preserving arithmetic order per coordinate. SpherOpt also reuses rank weights when the same exponent and cycle length recur. The cache is lazy and bounded by four center and four radius exponents and at most four cycle lengths per exponent. It retains up to 32 population-sized weight vectors per SpherOpt instance. The proposed repository change is limited to SpherOpt internals, its direct caller, a cache regression test and the changelog. The Mini port and all scheduling changes are available as benchmark variants.

| Scope | Dimension | Median CPU speedup, 95% paired interval | Independent median elapsed speedup | Allocation calls per 50,000 evaluations, before → after |
|---|---:|---:|---:|---:|
| SpherOpt | 6 | 1.37× [1.20, 1.48] | 1.42× | 102,556 → 92 |
| SpherOpt | 14 | 1.32× [1.25, 1.40] | 1.31× | 101,837 → 100 |
| SpherOpt | 64 | 1.14× [1.09, 1.23] | 1.16× | 100,754 → 150 |
| Full direct BiteOpt | 6 | 0.99× [0.94, 1.02] | 0.99× | 33,752 → 11,858 |
| Full direct BiteOpt | 14 | 1.03× [0.97, 1.28] | 0.99× | 25,465 → 6,855 |
| Full direct BiteOpt | 64 | 1.02× [0.99, 1.13] | 1.01× | 26,882 → 8,820 |

Times are baseline divided by patch. CPU measurements used 15 paired blocks, pinned to one logical CPU, with 600,000 evaluations at dimensions 6 and 14, and 180,000 at dimension 64. Each estimated interval resamples the 15 paired ratios and takes the median. The independent elapsed-time experiment used 11 blocks and shorter budgets. Allocations are rounded means over two seeds, including construction, on the same cheap coupled quadratic. The end-to-end timing intervals include parity. The reduction in allocation traffic and SpherOpt time is reproducible here.

The patched crate reproduced the exact best value, callback count and target verdict on all **1,796** paired suite trials in the four-seed screen. Candidate-coordinate hashes also matched for one independent seed per dimension and path in the timing harness. The patch passed `git apply --check` at the pinned Rust commit.

## Protocol and validation

- We compiled the upstream C++ function bodies, bounds callbacks and known optimum values. test2 used all 232 entries at their declared dimensions, defaulting to 2 when unlimited, with a 2,000-call cap and absolute tolerance 1e−6. test3 used all 57 eligible functions at dimension 14 in both orientations, with a 170,000-call cap and absolute tolerance 0.01. test4 used all 76 entries at dimension 14, with 70,000 calls and tolerance 0.01. NIST used all 27 fits at 5,000 calls and tolerance 1e−6 × max(1, |optimum|). [Upstream test drivers and function definitions](https://github.com/avaneev/biteopt/tree/6f3a63a02da75f55242a5d51edf8f5b7e4ff680c/tests)
- We used the upstream shift, scale, bounds expansion, Gaussian rotation matrix construction and objective evaluator. Independent transform streams let orientation pairs share identical shifts/scales. Each measured solver began from its own seeded RNG. The run counts differ from the stock executables (500, 26, 20 and 10 attempts respectively). This is a paired implementation comparison with upstream problems and budgets.
- All suites counted physical callbacks, stopped at first observation at or below the threshold, and charged every failed attempt its full cap. Seeds were disjoint between screening, the eight-function confirmation and the full-corpus run. Independent jobs ran in eight-worker pools with one serial solver per job. Direct objective evaluation exercises the companions, including the Rust entry point used by the Python one-shot binding. The public batched ask/tell path resamples this generator and was outside the quality comparison.
- The targeted release test command was `cargo test --locked --release -p fcmaes-core`. It reported 253 passing tests across its unit, integration and documentation targets. The locked full workspace test run passed 456 tests, including documentation tests.
- All data, variant sources, compiler commands, allocation counters and the candidate-trace harness are in the download. See `research/REPRODUCE.md`. The CPU was an Intel Xeon Platinum 8573C. The Rust release build used Cargo 1.100.1 and the C++ bridge used GCC 14.
