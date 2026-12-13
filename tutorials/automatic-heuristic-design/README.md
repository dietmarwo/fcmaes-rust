# Can BiteOpt improve an AI-designed routing heuristic?

A dispatcher plans delivery routes every morning. The fleet is fixed and yesterday's routes are still usable. A routing solver decides which van visits each customer. This tutorial tunes **how that solver searches**, once and offline, with native Rust optimizers. The frozen policy needs no language model or optimizer at dispatch time.

The answer for the bundled Quick run is "not yet". An AI-written expression with BiteOpt-tuned weights won on the selection days. On six new days it cost 0.140% less than the original solver from a warm start and 0.297% more from a cold start, or 0.079% more on average. The tutorial shows how to run the experiment so that such a result can be trusted.

| Term | Meaning |
|---|---|
| Removal rule | Chooses the customers that the solver takes out of the routes and reinserts. A policy is a rule with fixed parameters. |
| Prior | Yesterday's plan, repriced on today's distances |
| Cold, warm start | The solver starts from scratch, or from the prior |
| Fallback | A rule's request was rejected and the engine removed the first eligible customers instead |
| Track | One search method with its own evaluation budget |

## 1. Run one candidate

You need Rust 1.88 or later. This directory is a separate Cargo workspace. It uses the checkout's `fcmaes-core` and `fcmaes-surrogate` crates and a small, MIT-licensed snapshot of [vrp-craft](https://github.com/dietmarwo/vrp-craft/tree/be55b6b35d1c0ba2e4bf06043146f5a1d4a43e92). Routing inputs and archived expressions are included. Cargo fetches the other dependencies on the first build.

```bash
cd tutorials/automatic-heuristic-design
cargo run --release --locked --example one_candidate
```

The example solves the same eight training trials with four policies at 30 search iterations. Read `examples/one_candidate.rs` alongside the output. The score is the mean plan cost as a percentage of the prior. Lower is better.

| Output label | Policy | Training score ↓ | Fallbacks / calls | Missed plans |
|---|---|---:|---:|---:|
| `reference` | Original AILS-II | 54.142811 | 0/0 (built-in removal) | 0 |
| `original DDD` | Original demand-driven rule (DDD) | 54.037625 | 106/240 | 0 |
| `occupied DDD` | DDD charging occupied shells | 54.119464 | 0/240 | 0 |
| `wider DDD` | Same accounting, step 16 | 54.137004 | 0/240 | 0 |

Original DDD fell back on 106 of 240 calls. The routes are still legal, so the score alone hides the failed selector. Charging the work limit for occupied shells removed all 106 fallbacks. **It also made the average training score slightly worse.** Always keep an unmodified control.

## 2. Tune five numbers

```bash
cargo run --release --locked --example tune_ddd -- biteopt
```

The example scores the occupied-shell control, then BiteOpt proposes 15 vectors. Each sets a radius step, decay, demand weight, noise weight and distance offset. The 16 evaluations of eight trials cost 128 routing solves.

| Policy | Training score ↓ | Separate selection score ↓ |
|---|---:|---:|
| Occupied-shell default | 54.119464 | **53.492293** |
| Best training vector | **54.050511** | 53.496733 |

Compare the rows **within each column**, because training and selection days have different priors. The best training vector lost its advantage on the selection days. The full runner therefore sends several finalists to selection.

Replace `biteopt` with `random`, `de`, `cma` or `gp`. The small examples use Rayon's default thread pool, which `RAYON_NUM_THREADS=8` caps. The full runner takes an explicit thread count.

## 3. Run all eight tracks and replay the result

```bash
cargo run --release --locked -- run --profile smoke --threads 4 --seed 42 --out results/first
cargo run --release --locked -- verify --threads 1 --out results/first
```

`run` needs a new or empty output directory. `verify` rechecks an existing directory without repeating the optimization. To replay the bundled Quick results, use this command.

```bash
cargo run --release --locked -- verify --threads 4 --out results/quick-42
```

To repeat the Quick optimization itself, choose a fresh directory.

```bash
cargo run --release --locked -- run --profile quick --threads 8 --seed 42 --out results/local
```

| Profile | Evaluations per track | Iterations per solve | Train / selection / test trials per evaluation | Training solves across eight tracks |
|---|---:|---:|---:|---:|
| Smoke | 8 | 5 | 2 / 2 / 2 | 128 |
| Quick | 16 | 30 | 8 / 8 / 12 | 1,024 |
| Study | 32 | 120 | 72 / 120 / 24 | 18,432 |

Each track's evaluations include its starting control. Selection and test solves come on top. Five tracks search the DDD parameters with random search, BiteOpt, DE, CMA-ES and a Gaussian process. The others replay archived AI-written expressions, tune one such expression with BiteOpt and run MAP-Elites. Every training evaluation sees the same days, start types and routing seeds.

## 4. Read the experiment like a researcher

| Question | Walkthrough | Main code |
|---|---|---|
| What did the authors automate and what did we change? | [From the paper to Rust](docs/paper-to-rust.md) | `vendor/ails-rust/`, `tests/reference.rs` |
| Which customers should a perturbation remove? | [Designing a removal rule](docs/heuristic-design.md) | `src/model.rs`, `src/objective.rs` |
| How do I tune, diversify and freeze a policy? | [Optimizing the optimizer](docs/optimization.md) | `examples/tune_ddd.rs`, `src/optimization.rs`, `src/portfolio.rs` |
| How well does the choice transfer? | [Measured comparison and replay guide](docs/comparison.md) | `src/experiment.rs`, `results/quick-42/` |

The [field-service tutorial](../field-service-routing/README.md) encodes assignments and visit priorities directly, so its vector grows with the problem. Here the vector stays at five numbers whether the fleet has four vehicles or 32. That is the attraction of configuring a domain solver.

## 5. Substitute a real delivery history

1. **Data.** Read `instances/README.md`. Adapt `src/data.rs` to supply a day, exact fleet, routing seed, start type and a feasible prior in current external customer IDs. Reprice the prior on today's distance matrix before use. The example uses rounded symmetric Euclidean distances.
2. **Splits.** Keep related days from one region and time series in the same split. Freeze the outer search, routing seeds and business loss before evaluating the last split. For a day without a feasible prior, predeclare another denominator and use it for every policy.
3. **Constraints.** Start with `validation::check_plan`. Add fixtures for each additional constraint and implement it in the routing engine too. The example assumes a single depot and homogeneous capacity. It makes no promise about time windows or driver shifts.
4. **Deployment.** Take the policy from `frozen.json`. Look up `selected_single`, or call `portfolio::choose` with information available before the search. Compare with keeping the current plan. For a strict deadline, measure the time until the checker accepts a plan. A fixed iteration count cannot guarantee it.

Run the regression suite, the format check and Clippy from the tutorial workspace.

```bash
cargo test --release --workspace --locked
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```
