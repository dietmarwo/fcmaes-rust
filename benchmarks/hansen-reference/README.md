# Hansen reference CMA-ES

`hansen_reference` selects Nikolaus Hansen's c-cmaes
([revision 4450d3d](https://github.com/CMA-ES/c-cmaes/tree/4450d3deccf2aacb6aa955d8216cfc4461699c60))
instead of the default active CMA-ES. fcmaes-rust runs a Rust port of it
(`CmaesParams { hansen_reference: true, .. }`, Python
`fcmaes_rust.ACMA(..., hansen_reference=True)`); fast-cma-es compiles the
vendored C source behind the same keyword. The strategy uses positive
covariance updates, the reference smooth box transform, its random stream,
eigensolver, tie order and termination tests. The adaptation is distributed
under Apache License 2.0; see [NOTICE.cmaes](../../crates/fcmaes-core/NOTICE.cmaes).

This page records two things: how closely both libraries follow c-cmaes, and
a paired comparison of the two CMA-ES modes on the public IEA Wind Task 37
Case 4 layout problem.

## Agreement with c-cmaes

| Comparison | Runs | Generations | Result |
| --- | ---: | ---: | --- |
| Rust port against unmodified c-cmaes, both through a small driver | 249 | 120,163 | every generation, evaluation count and stop code identical |
| fast-cma-es (vendored c-cmaes) against fcmaes-rust, Python ask/tell | 111 | 24,143 | every asked population and stop code identical |
| Case 4 retries of the delivered benchmark, replayed after the review | 72 | — | winning vector, AEP and call count identical to the records |

The runs cover 2 to 162 dimensions; sphere, ellipsoid, Rosenbrock,
Rastrigin, plateaus with ties, an optimum outside the box and non-finite
values; no box, a box in raw units and a normalized box; default and set
population, parent count and `update_gap`; and the stop codes 0, 2, 3, 4, 5
and 6. Code 1 needs `stop_fitness`, which the drivers do not set. The replay
covers all 48 Rust and 16 C++ reference retries and 8 active retries.

### The one setting that differs

c-cmaes skips a due eigendecomposition while its eigendecompositions have
taken more than 20% of the process CPU time
(`maxTimeFractionForEigendecompostion 0.2`). That makes a seeded run depend
on how fast the machine is at that moment. In the delivered port, eight
seeds run twice in a row in one process gave eight different results on
cheap ellipsoid and Rosenbrock functions at 5, 10, 40 and 100 dimensions. Both
libraries therefore refresh the basis on the generation rule alone, which is
c-cmaes with the fraction set to 1. All rows above use that setting.

The gate never fired on Case 4: at about 1.8 ms per call the
eigendecompositions stay far below 20%, which is why all reported Case 4
numbers are unchanged. It does matter on cheap objectives in high dimension:

| Sphere, 60,000 calls, median of 3 seeds | 100 dimensions | 200 dimensions |
| --- | ---: | ---: |
| with the CPU-time gate (delivered port) | 0.18 s | 1.36 s |
| generation rule, automatic `update_gap` | 1.06 s | 8.50 s |
| generation rule, `update_gap` 10 | 0.34 s | 3.26 s |
| generation rule, `update_gap` 20 | 0.24 s | 2.11 s |

All settings reach about 1e-15. A larger `update_gap` recovers most of the
time and keeps runs repeatable.

### Rerun

```sh
git clone https://github.com/CMA-ES/c-cmaes && git -C c-cmaes checkout 4450d3d
cc -O2 -ffp-contract=off -I c-cmaes/src benchmarks/hansen-reference/c_driver.c \
   c-cmaes/src/cmaes.c c-cmaes/src/boundary_transformation.c -lm -o c_driver
cargo build --release --locked -p fcmaes-core --example hansen_reference_trace
python3 benchmarks/hansen-reference/compare_upstream.py ./c_driver \
   target/release/examples/hansen_reference_trace
# with fcmaes and fcmaes-rust installed in one environment:
python3 benchmarks/hansen-reference/compare_libraries.py
```

## IEA Wind Task 37 Case 4

The [example](../../examples/wind_farm/README.md) places 81 turbines in the
five Borssele lease polygons with at least 396 m between turbines (162
normalized coordinates). The scorer uses the published wind rose,
conditional wind-speed probabilities, Gaussian wake and power curve. Every
retry keeps the published feasible start (2,851.095 GWh/year) as its
incumbent and starts CMA-ES there with normalized sigma 0.025.

Protocol: six seed groups, each run with both modes through three entry
points (fcmaes-rust `ACMA`, fast-cma-es `ACMA_C`, fast-cma-es `Cmaes`). A
group is eight pinned, single-threaded retries in separate processes; its
score is the best feasible AEP of the eight. Each retry may use 4,960 calls:
160 whole generations of 31 for active CMA-ES, 261 of 19 for the reference
(4,959 calls). Group time spans the solve and excludes worker start and the
winner check. The delivery ran on Linux x86-64 with GCC 14 and Python 3.12
on eight logical CPUs.

| Entry point | Active median GWh/year | Reference median GWh/year | Median paired gain | Reference wins | Median group s, active / reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| fcmaes-rust `ACMA` | 2,883.200 | 2,895.754 | +12.554 | 6/6 | 8.76 / 11.33 |
| fast-cma-es `ACMA_C` | 2,881.356 | 2,895.754 | +14.832 | 6/6 | 8.78 / 11.47 |
| fast-cma-es `Cmaes` | 2,880.706 | 2,895.754 | +14.887 | 6/6 | 9.00 / 10.85 |

The three reference rows are the same 48 retries: winning vectors, AEP and
call counts agree across the entry points. The active rows differ because
the three active implementations differ. The best reference group reached
2,896.581 GWh/year. All 36 group winners passed the full untruncated wake
calculation and the lease and spacing audit, and the supplement's published
Python model reproduces the six best layouts per mode
([certification.json](results/certification.json)); the start and the best
reference layout were rechecked with it during the review. The native C++
example with seed 37 reaches 2,875.815 GWh/year with active CMA-ES and
2,890.231 with the reference (rerun identically during the review).

The reference spends more time outside the objective: a median of 235 µs per
call against 74 µs for active CMA-ES in fcmaes-rust at 162 dimensions. That
is one problem. An earlier,
unpublished comparison on a 171-variable structural truss favored active
CMA-ES even at matched population; which mode to use stays problem-specific.

### Files

- [results/teams.jsonl](results/teams.jsonl): all 36 groups with every retry
  (seed, best vector, AEP, calls, timing) and the winner validation.
- [results/summary.json](results/summary.json) and
  [results/team-scores.csv](results/team-scores.csv): derived by
  [summary.py](summary.py) from `teams.jsonl`.
- [results/certification.json](results/certification.json): the six best
  layouts per mode scored with the published Python model.
- [results/native-active.json](results/native-active.json) and
  [results/native-reference.json](results/native-reference.json): the native
  C++ example, seed 37.
- [results/manifest.json](results/manifest.json): revisions, patch hashes
  and test counts of the delivery.
- [benchmark.py](benchmark.py): the group runner (Linux, eight free CPUs,
  `WIND_EXAMPLE_DIR` pointing to `examples/wind_farm`).
