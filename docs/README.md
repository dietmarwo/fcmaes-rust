# fcmaes-rust documentation

This directory documents the standalone Rust implementation. Generated API
documentation comes from the Rust sources; these guides focus on architecture,
configuration, workflows, and runnable examples.

Read the guides as a navigable
[mdBook site](https://dietmarwo.github.io/fcmaes-rust/), or browse the same
canonical Markdown files in the repository. Exact public signatures, runnable
API examples, and primary algorithm references are in the
[`fcmaes-core` API reference](https://docs.rs/fcmaes-core).

## Documentation map

| Document | Read this for |
|---|---|
| [AI problem-solving context](../ai-context.md) | Selecting algorithms, parameters, budgets, encodings, and validation for a new user problem |
| [Security policy](../SECURITY.md) | Supported releases and private reporting for security or silent optimization-integrity failures |
| [Foundations](../foundations/README.md) | Seven compact lessons, standard academic suites, Lennard-Jones scaling with a required gradient reference, analytic fronts, and audited indicators |
| [Related repositories](repositories.md) | The 22 connected optimizer, job, experiment-design, simulator, astrodynamics, domain and application repositories, what each does and how they depend on each other |
| [Getting started](getting-started.md) | Building, testing, generating rustdoc, and running a first optimizer |
| [Choosing an optimizer](choosing-an-optimizer.md) | Deciding whether fcmaes-rust, a structured solver, gradients, a surrogate, or another search representation fits the problem |
| [The optimizer boundary](optimizer-boundary.md) | Why local, Bayesian, gradient, and structured solvers remain external, with corrected DE/NM/BO experiments |
| [The algorithm portfolio](algorithm-portfolio.md) | Which gradient-free algorithms are in `fcmaes-core`, which were benchmarked and left out, and the evidence |
| [Architecture](architecture.md) | Workspace layout, execution paths, concurrency, and scope |
| [Optimizers](optimizers.md) | Pure-Rust optimizer APIs, defaults, one-shot operation, and ask/tell operation |
| [Retry](retry.md) | Basic, coordinated, and multi-objective retry |
| [Experiment runner](experiment-runner.md) | `fcmaes-run`: reproducible native optimization jobs with budgets, CPU-slot admission, cancellation, recovery and comparison |
| [Shared job API](job-api.md) | `optimization-run`: one versioned job envelope and runner for fcmaes, LP-IP-craft and SQP-craft workers, with a shared CPU budget, checked results and recovery, from optimization-jobs; `optimization-mcp` gives agents the same jobs over MCP |
| [Application models](job-api/models.md) | Registering your own models, with parameters and hashed data inputs, in an fcmaes job worker |
| [Surrogate profile](job-api/surrogate.md) | Experimental `fcmaes.surrogate/1`: exact-GP optimization of expensive deterministic simulations (1–32 variables, at most 256 evaluations); [comparison with other BO libraries](../benchmarks/surrogate-comparison/README.md) |
| [Optional Python bindings](python-bindings.md) | Direct PyO3 extension surface and GIL considerations |
| [Examples](examples.md) | Every native binary, data input, GTOP problem, monitor, and benchmark |
| [Combinatorial encodings](combinatorial-encodings.md) | Turning fixed real vectors into integers, categories, subsets, permutations, partitions, and repaired schedules |
| [Buckingham–Pi](buckingham-pi.md) | Numerical dimensional analysis, holdout scoring, BiteOpt retry, and MODE |
| [Application tutorials](../tutorials/README.md) | Twenty-three native optimization applications, including simulation, astrodynamics, circuit analysis, structural topology, policy search, ML hyperparameter tuning, embedded LPs, and custom-backend verification |
| [Development](development.md) | Formatting, linting, tests, coverage, rustdoc, and extension points |

## Implemented Rust surface

- Bounded fitness handling, normalization, scalar and population evaluation,
  evaluation counting, and PCG-based random generation.
- Differential Evolution, jSO, active CMA-ES, CR-FM-NES, PGPE, Dual
  Annealing, BiteOpt, MODE, CVT-MAP-Elites, and the Diversifier.
- Independent retry, coordinated advanced retry, and weighted
  multi-objective retry.
- An exact two-objective Pareto archive with incremental hypervolume,
  `ParetoArchive2D` ([guide](../crates/fcmaes-core/PARETO_ARCHIVE.md)).
- Native GTOP and Mazda objectives plus application drivers for factory design,
  stock trading, material flow, flexible job-shop/harvesting, multi-UAV task
  assignment, Buckingham–Pi analysis, spherical t-design, transfer scheduling,
  damped control, F-8, and Lotka-Volterra.
- Tested real-vector decoders for integers, categories, Booleans, random-key
  permutations, fixed-cardinality subsets, partitions, and ordered times.
- Twenty-three standalone native application tutorials, including a PGPE/CR-FM-NES
  neural policy-search showcase, staged pykep-core GTOC1 optimization,
  validated thevenin transient gate-driver optimization,
  validation-aware SmartCore hyperparameter optimization, and robust
  room-ventilation optimization with a purpose-built D2Q9/D2Q5 backend,
  held-out releases, MODE, and MAP-Elites.
- A standalone foundations workspace with classic, ZDT, DTLZ, and
  Lennard-Jones suites,
  explicit CEC/WFG/BBOB evidence gates, and exact or typed Monte Carlo quality
  indicators.
- An optional PyO3 extension distributed through the `fcmaes_rust` Python
  facade.

## Fast path

From the repository root:

```bash
cargo test --workspace
cargo build --release --workspace
cargo doc --workspace --no-deps
```

To build the guide and tutorial site locally after installing mdBook 0.5.4:

```bash
python scripts/build_book.py
python scripts/check_book_links.py
```

The assembled source and output are written below `target/`.

Run a small native GTOP workload:

```bash
cargo run --release -p fcmaes-examples --bin gtop-examples -- \
  --problem cassini1 --retries 16 --evaluations 5000 --workers 16 --seed 1
```

Run the hard Messenger Full workload with live progress:

```bash
cargo run --release -p fcmaes-examples --bin gtop-advexamples -- \
  --problem messenger-full --retries 50000 --evaluations 1500 \
  --workers 16 --seed 1 --value-limit 12 \
  --max-eval-fac 50 --check-interval 100 --progress-interval 10
```
