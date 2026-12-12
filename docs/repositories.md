# Recent GitHub repositories of dietmarwo

**22 public repositories · Reviewed 12 December 2026**

Start with the problem you can describe. If you have a travel matrix, demands
and a fleet, [vrp-craft](#vrp-craft) can build routes directly. If you have
linear constraints, [LP-IP-craft](#lp-ip-craft) can solve the model. If the
only way to score a design is to run a simulation, start with
[fast-cma-es](#fast-cma-es) or [fcmaes-rust](#fcmaes-rust).

## Where to start

| What you want to do | Start here |
|---|---|
| Minimize a Python function, run parallel retries or explore a Pareto front | [fast-cma-es](#fast-cma-es) |
| Run a native Rust objective, compare optimizers or search for diverse solutions | [fcmaes-rust](#fcmaes-rust) |
| Solve a linear program (LP) or mixed-integer linear program (MIP) from Python or Rust | [LP-IP-craft](#lp-ip-craft) |
| Embed the HiGHS simplex algorithm in Rust or re-solve after a bound change | [highs-rust](#highs-rust) |
| Solve a smooth constrained problem with derivatives | [SQP-craft](#sqp-craft) |
| Choose the next expensive experiment | [fcmaes-rust surrogates](#fcmaes-rust) for deterministic continuous inputs, [BO-craft](#bo-craft) for noise, mixed inputs or multiple objectives |
| Run a job from a shell or agent, or compare many runs | [optimization-jobs](#optimization-jobs) for execution, [experiment-craft](#experiment-craft) for campaigns |
| Replan deliveries, pack a sheet or design a mobile sampler | [vrp-craft](#vrp-craft) · [budel-craft](#budel-craft) · [inlet-craft](#inlet-craft) |
| Simulate reactions or air flow | [CRN-craft](#crn-craft) · [CFD-craft](#cfd-craft) |
| Design a trajectory or build a transfer table | [pykep-core-rust](#pykep-core-rust) · [pykep-lambert](#pykep-lambert) |
| Tune a physical model or a dispatch policy | [Five domain evaluators](#domain-evaluators) |
| Let an agent propose a design and an optimizer tune its parameters | [autoresearch-trading](#autoresearch-trading) · [autoresearch-circuit](#autoresearch-circuit) |

### By reader

For a guided introduction, follow the [Python](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/learning-paths.md#python-user),
[Rust](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/learning-paths.md#rust-user) or [agent builder](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/learning-paths.md#agent-builder)
learning path. For a specific model, see [Choosing an optimizer](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/choosing-an-optimizer.md)
and the [shared solver guide](https://github.com/dietmarwo/optimization-jobs/blob/main/ai-context.md).
The [repository map](#how-they-connect) shows which projects use each other.

## Optimization libraries

### fast-cma-es

**[fast-cma-es on GitHub](https://github.com/dietmarwo/fast-cma-es) · Python package `fcmaes` · [Tutorials](https://dietmarwo.github.io/fast-cma-es/tutorials/)**

Use this Python library when a candidate can be scored by calling a Python
function. It combines Python and C++ optimizers with multiprocessing, so
independent retries can evaluate a Python objective on several cores. Start
with differential evolution, BiteOpt or CMA-ES for a single cost, MODE for
trade-offs, or quality-diversity search for a collection of distinct designs.

Both autoresearch projects use `fcmaes` to fit parameters. The vrp-craft
experiments use its BiteOpt implementation to tune removal rules offline.

### fcmaes-rust

**[fcmaes-rust on GitHub](https://github.com/dietmarwo/fcmaes-rust) · Rust crate `fcmaes-core` · Python package `fcmaes-rust`**

Use this implementation when the expensive part of an evaluation runs in
Rust. The numerical core implements the algorithms directly in Rust and can
run independently of Python, C++ and the job runner. The [algorithm portfolio](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/algorithm-portfolio.md)
explains which methods earned a place in the library. The
[Python bindings](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/python-bindings.md) also let a caller request candidate
points, evaluate them elsewhere and return their scores.

For a costly deterministic simulation with few evaluations, try the optional
[Gaussian-process surrogate in the job worker](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/job-api/surrogate.md). For a larger
problem, the [high-dimensional examples](https://github.com/dietmarwo/fcmaes-rust/blob/main/examples/high_dimensional/README.md)
compare methods on dispatch, trajectory design, radiation treatment planning
and robot control. The [application models](https://github.com/dietmarwo/fcmaes-rust/blob/main/docs/job-api/models.md) show how to
run registered objectives through optimization-jobs.

### LP-IP-craft

**[LP-IP-craft on GitHub](https://github.com/dietmarwo/LP-IP-craft) · Python package `lp-ip-craft` · [API](https://github.com/dietmarwo/LP-IP-craft/blob/main/docs/api.md)**

Use LP-IP-craft when costs and constraints are linear and some decisions may
be integer or binary. It provides its own Rust solver, Python bindings and a
separate worker for durable jobs. The [application tutorials](https://github.com/dietmarwo/LP-IP-craft/blob/main/tutorials/README.md)
include battery dispatch, rostering, facility location, cutting stock and
ESA SpOC 4 matching. They check solutions against independent references.

Version 0.35.0 also exposes `lp_ip_craft.rcpsp.solve` for resource-constrained
project scheduling. When a solve stops early, inspect the feasible solution,
bound, gap and termination reason separately. The optional, development-only
`lp-ip-craft-highs` crate connects [highs-rust](#highs-rust) for LP comparisons
and experimental MIP work. The native solver runs independently of that adapter.

### highs-rust

**[highs-rust on GitHub](https://github.com/dietmarwo/highs-rust) · Rust crate `highs-rust` · [Embedding guide](https://github.com/dietmarwo/highs-rust/blob/main/docs/implementation-context.md)**

Choose this port when you need the behavior of the HiGHS simplex solver
inside a Rust program. It follows upstream HiGHS 1.16.1 and compares the
ported code against the pinned C++ implementation. The tests cover individual
simplex pivots, numerical results and file output on the reference platform.

A useful first example is [changing a bound and reusing the basis](https://github.com/dietmarwo/highs-rust/blob/main/crates/highs-rust/examples/solve_lp.rs).
From the highs-rust checkout, run

```sh
cargo run --release -p highs-rust --example solve_lp
```

For the 0.1.0 port, set `threads = 1` and `solver = "simplex"`. It reads LP and
MPS files and supports primal and dual simplex. Serial MIP search requires
`rust_serial_mip` and can follow a different search tree from C++ HiGHS.
Check the [remaining work](https://github.com/dietmarwo/highs-rust/blob/main/docs/completion-plan.md)
before relying on other algorithms. For a Python modeling interface or an
existing job worker, start with [LP-IP-craft](#lp-ip-craft).

### SQP-craft

**[SQP-craft on GitHub](https://github.com/dietmarwo/SQP-craft) · Python package `sqp-craft` · [Structured SQP](https://github.com/dietmarwo/SQP-craft/blob/main/docs/structured-sqp.md)**

Use sequential quadratic programming (SQP) to refine a design when you can supply
smooth objectives, constraints and derivatives. Examples include calibration,
low-thrust trajectories and AC power dispatch. The default dense mode handles
up to 256 variables. Experimental structured modes exploit small overlapping
groups of variables through sparse quadratic subproblems.

For a fit with several plausible minima, CRN-craft’s optional fitting tools
can use fcmaes-rust to locate promising parameter values and SQP-craft to
refine them. SQP-craft also has its own optimization-jobs worker.

## Applications

### vrp-craft

**[vrp-craft on GitHub](https://github.com/dietmarwo/vrp-craft) · Rust crate and command `ails-rust` · [Dispatch benchmark](https://github.com/dietmarwo/vrp-craft/blob/main/benchmarks/operational/README.md)**

Use vrp-craft to solve the capacitated vehicle routing problem (CVRP) with one
depot, identical vehicle capacities, symmetric travel costs and one trip per
vehicle. Every customer must be visited once. Time windows, split deliveries
and mixed fleets fall outside this model.

The Rust port combines AILS-II with the AILS-AHD seed rule and three evolved
removal rules, PFD, DDD and EN. Each rule chooses stops to remove so the
search can try better insertions. The independent checker recomputes distance,
capacity use, customer coverage and fleet size. Try the bundled example from
the vrp-craft checkout.

```sh
cargo build --release --locked
model=vendor/ails-java/data/E-n22-k4.vrp
target/release/ails-rust solve "$model" --exact-routes 4 --selector en \
  --seed 41 --iterations 30 > routes.txt
target/release/ails-rust check "$model" routes.txt --exact-routes 4
```

For recurring dispatch, use `--previous routes.txt` with a fleet option.
Stable customer IDs let the solver keep the order of returning customers,
drop departed stops and try to insert new ones. It can fall back to a fresh
construction if repair fails. Choose `--max-routes K` if some vehicles may stay idle and
`--exact-routes K` if all must run. You can set a wall-clock budget with `--time-ms`.
If the search times out without a plan, feasibility remains undecided.

The [Java comparison](https://github.com/dietmarwo/vrp-craft/blob/main/docs/complete-log.md)
matched final objective values on 110 public instances at a fixed seed and
equal iteration budgets. In a separate [one-second dispatch study](https://github.com/dietmarwo/vrp-craft/blob/main/evidence/operational/analysis/results.md)
on 12 ordinary synthetic days, the designed selector averaged 4.07% lower
cost than the tested Gurobi model cold and 3.60% lower with prior routes.
The [parameter-tuned selector](https://github.com/dietmarwo/vrp-craft/blob/main/evolution/tuning/README.md)
tied it. Those results support the routing approach on that workload and
leave the value of changing the selector code open.

### budel-craft

**[budel-craft on GitHub](https://github.com/dietmarwo/budel-craft) · Irregular sheet nesting**

Pack polygons into a rectangular sheet. With optional pieces the solver
maximizes scoring area. With mandatory pieces it seeks a complete layout.
The Rust geometry engine exports placement JSON for a separate checker.
The optional `fcmaes` feature adds policy tuning and an experimental
neighborhood search. A trusted command job can run the solver from
optimization-jobs.

### inlet-craft

**[inlet-craft on GitHub](https://github.com/dietmarwo/inlet-craft) · Mobile aerosol sampling**

Design an inlet, sampling line and sensor for a moving platform. Compare
particle losses, mass bias and response distance across riding speeds and
crosswinds. The project includes copies of `fcmaes-core` for scalar and
Pareto search and `optimization-job-api` for its worker. Its bicycle example
reports where correlations apply. Independent comparisons and on-bike
validation remain open.

## Jobs and experiments

### optimization-jobs

**[optimization-jobs on GitHub](https://github.com/dietmarwo/optimization-jobs) · [Ecosystem guide](https://dietmarwo.github.io/optimization-jobs/)**

Run a solver job that survives a client disconnect. The `optimization-run`
command manages inputs, CPU budgets, execution, cancellation, recovery and
result artifacts. The `optimization-mcp` server exposes registered workers
through the Model Context Protocol (MCP). An agent can use `get_guide` to
choose a solver and `describe_worker` to inspect its input schema and runnable
examples before submitting a job.

The server supports durable tasks and, on compatible clients, discoverable
workflows and a read-only viewer for MODE and MAP-Elites results. Trusted
command jobs and explicit placement on registered SSH nodes use the command
line. Check the revision pinned by each worker when using newer features.

### experiment-craft

**[experiment-craft on GitHub](https://github.com/dietmarwo/experiment-craft) · Campaigns, comparisons and reports**

Use this Python package when a result depends on several runs. It defines
parameter sweeps, dependent checks, trial budgets and comparison rules,
then calls optimization-jobs to execute the work. A local browser dashboard
shows progress and supports pause and continuation. For a solver comparison,
keep the test cases, seeds, time limits and acceptance checks fixed across
methods.

### BO-craft

**[BO-craft on GitHub](https://github.com/dietmarwo/BO-craft) · Experimental Bayesian optimization**

Use BO-craft to propose the next trial from earlier observations. It supports
noisy outcomes, integer and categorical choices, conditional parameters,
black-box constraints and multiple objectives. Available backends include
BoTorch, Optuna and an optional Vizier adapter. Install it from source.

A recommendation can refer to an observed result or to a model prediction.
Check which one you have before reporting a best value.

## Research loops

These projects separate two decisions. An outer search proposes a discrete
structure, such as a circuit topology. An inner optimizer tunes the numerical
parameters of each proposal under a fixed evaluation budget. Compare structures
after tuning and reserve independent cases for the final test.

### autoresearch-trading

**[autoresearch-trading on GitHub](https://github.com/dietmarwo/autoresearch-trading) · Strategy design**

A language model proposes indicators, entry and exit rules and position
sizing. BiteOpt from the Python `fcmaes` package tunes their parameters
against compiled backtests. Rolling evaluation windows steer the next
proposal, so a final assessment needs a separate period the loop has
never seen.

### autoresearch-circuit

**[autoresearch-circuit on GitHub](https://github.com/dietmarwo/autoresearch-circuit) · Stochastic circuit design**

Compare random, evolutionary and agent-proposed gene-regulatory topologies.
For each topology, `fcmaes` tunes kinetic parameters and GillesPy2 simulates
the circuit. Additional tests vary the random seed, perturb parameters and
remove or weaken individual components. The fcmaes-rust
[oscillator topology tutorial](https://github.com/dietmarwo/fcmaes-rust/blob/main/tutorials/oscillator-topology-search/README.md)
extends this approach in Rust.

## Simulators

### CRN-craft

**[CRN-craft on GitHub](https://github.com/dietmarwo/CRN-craft) · [Chemical reaction network documentation](https://dietmarwo.github.io/CRN-craft/)**

Simulate reaction networks in Rust or from Python. Choose exact stochastic
simulation for individual paths, finite state projection for probability
distributions, or approximate leaps when the accuracy trade-off is acceptable.
Rule-based models can introduce and remove species during a run. Tutorials
cover parameter fitting, mitochondrial takeover times and single-cell RNA
distributions. The population-epidemiology evaluator uses the `crn-craft`
crate.

### CFD-craft

**[CFD-craft on GitHub](https://github.com/dietmarwo/CFD-craft) · [Flow and dispersion documentation](https://dietmarwo.github.io/CFD-craft/)**

Model incompressible flow and passive dispersion with the Rust solver, or
use the optional OpenFOAM backend for comparison. City examples import
building footprints, sample concentrations along a route and infer street
emissions from sensor rides. The project reports numerical checks and
experimental validation separately. The street-canyon model still needs
physical validation.

Both simulators have optional workers built on the fcmaes-rust job worker.
Use them to compare designs under a common budget and retain the simulation
evidence alongside the optimizer’s result.

## Astrodynamics

### pykep-core-rust

**[pykep-core-rust on GitHub](https://github.com/dietmarwo/pykep-core-rust) · Rust crate `pykep-core` · Python package `pykep-rust` · [Documentation](https://dietmarwo.github.io/pykep-core-rust/)**

Use this port of ESA’s PyKEP 3 numerical core for Lambert transfers, orbit
propagation, ephemerides, flybys and low-thrust legs. The trajectory gym
provides problems for comparing optimizers. The fcmaes-rust
[GTOC1 tutorial](https://github.com/dietmarwo/fcmaes-rust/blob/main/tutorials/gtoc1/README.md) optimizes a trajectory for a
given planet order. The [route search](https://github.com/dietmarwo/fcmaes-rust/blob/main/tutorials/gtoc1-route-search/README.md)
also searches over the order itself.

### pykep-lambert

**[pykep-lambert on GitHub](https://github.com/dietmarwo/pykep-lambert) · Parallel transfer tables**

Start here when evaluating many departure and arrival pairs takes most of
the computation time. The SpOC 4 example builds a transfer table with a
Numba port of Izzo’s Lambert solver and compares it with PyKEP and the `pykep-rust` wheel.
A separate Rust example uses both `pykep-core` and `fcmaes-core`.

## Domain evaluators

These five projects supply an objective for a search. Each has a Rust engine,
Python bindings and a versioned JSON command line. In Python,
`Prepared.score_matrix` evaluates a batch of parameter vectors in one native
call. The model cards document the equations, units and supported inputs.

| Repository | What you can vary or evaluate |
|---|---|
| [thermo-craft](https://github.com/dietmarwo/thermo-craft) | Steam Rankine cycles with or without two open feedwater heaters, using IAPWS-IF97 regions 1, 2 and 4 |
| [hydro-craft](https://github.com/dietmarwo/hydro-craft) | Parameters of a synthetic HBV-style daily catchment and a single-reservoir release rule |
| [robotics-control-craft](https://github.com/dietmarwo/robotics-control-craft) | Force schedules and sampled proportional–derivative controllers for a mass–spring–damper system |
| [rail-craft](https://github.com/dietmarwo/rail-craft) | Dispatch priorities on fixed-route corridors with blocking, clearance times and entry closures |
| [population-epidemiology](https://github.com/dietmarwo/population-epidemiology) | Fixed-population SIR probabilities, neutral Moran drift and two-state rate calendars |

The Python examples use SciPy and `fcmaes`. The
[hydro-craft command-job tutorial](https://github.com/dietmarwo/hydro-craft/blob/main/docs/command-jobs.md)
takes one model through evaluation, optimization and a checked campaign.
Thermo-craft uses the same driver.

## How they connect

A project can use another library directly, call a worker, or exchange data in an experiment.

| Task | Workflow |
|---|---|
| Fit reaction rates | Simulate in CRN-craft, explore with fcmaes-rust, then refine a smooth fit with SQP-craft. Validate stochastic results on fresh seeds. |
| Compare routes over consecutive days | Use vrp-craft to solve and check the routes. Compare them with an independently formulated LP-IP-craft model on the same distances, fleet rule and deadline. |
| Choose the next expensive trial | Let BO-craft propose inputs, experiment-craft record the decision and optimization-jobs run the registered worker. |

The table distinguishes dependencies of the numerical libraries from
optional workers, examples and offline experiments.

| Project | What it uses |
|---|---|
| LP-IP-craft | highs-rust through a development adapter |
| vrp-craft | Python fcmaes for offline tuning. The Rust route solver runs independently. |
| fcmaes-rust, LP-IP-craft and SQP-craft | The optimization-jobs API in their separate workers |
| experiment-craft | optimization-jobs for execution and optionally BO-craft for proposals |
| budel-craft and inlet-craft | An optional fcmaes-rust tuner in budel-craft and a bundled Rust core in inlet-craft |
| CRN-craft and CFD-craft | Optional workers based on fcmaes-rust. CRN-craft also supports local fitting with SQP-craft. |
| The two autoresearch projects and the five domain evaluators | Python fcmaes for parameter search or examples |
| population-epidemiology | The crn-craft simulation crate |
| pykep-lambert | pykep-core and fcmaes-core in its Rust example |
| pykep-core-rust and fcmaes-rust | The trajectory gym benchmarks the optimizer. The GTOC1 tutorials use the trajectory library. |

## Scope

This selection excludes forks and older projects.
For fcmaes-java, drq_fast_mars and other projects, see the
[full repository list](https://github.com/dietmarwo?tab=repositories).
