# Choosing an optimizer

`fcmaes-rust` is designed for bounded black-box optimization. It is a strong
choice for many difficult simulation and engineering problems, but it is not
the right default for every function that happens to be written in Rust.

The governing rule is simple:

> Match the optimizer to the mathematical structure of the complete problem,
> including constraints, failures, noise, and the result you need.

Gradient-free population methods make few assumptions and pay for that
generality with evaluations. A solver that can exploit valid linear, convex,
combinatorial, or derivative structure will usually be more efficient and may
provide guarantees that a black-box optimizer cannot.

This page first decides whether to use `fcmaes-rust`. If the answer is yes, use
the [optimizer guide](optimizers.md) to select an algorithm inside the library.

## Decision sequence

### 1. Can a structured solver represent the problem?

Use the strongest structure that remains valid for the complete formulation:

- For linear and mixed-integer linear models, use a modelling layer such as
  [`good_lp`](https://docs.rs/good_lp/latest/good_lp/) with a suitable backend,
  or use SCIP or HiGHS directly.
- For convex conic problems, consider
  [`clarabel`](https://docs.rs/clarabel/latest/clarabel/).
- For convex quadratic programs, including many control subproblems, consider
  [`osqp`](https://docs.rs/osqp/latest/osqp/).
- For shortest paths, flows, matching, assignment, and standard routing
  variants, start with the corresponding specialized algorithm or solver.

Such solvers can exploit model structure, establish bounds, and, depending on
the problem and backend, certify optimality or infeasibility. A black-box
optimizer only reports the best candidate it found.

The sibling projects [LP-IP-craft](https://github.com/dietmarwo/LP-IP-craft)
(LP and MIP, `lp-ip.solve/1`) and [SQP-craft](https://github.com/dietmarwo/SQP-craft)
(smooth constrained problems with analytic derivatives, `sqp.solve/1`) run as
workers of the same [shared job API](job-api.md) as fcmaes, so one runner or
MCP server can route a problem to any of the three.

One nonlinear or simulated term does not necessarily invalidate the structured
model. It may be better to isolate that term in an outer loop, use a
linearization, or solve a structured subproblem for every outer candidate.
See [Hybrid and decomposed workflows](#hybrid-and-decomposed-workflows).

Backend details matter. Some Rust modelling crates can select either native
Rust solvers or C/C++-backed solvers through features. Check the selected
backend's capabilities, build requirements, and license rather than inferring
them from the modelling crate.

### 2. Are reliable end-to-end gradients available?

If all decisions are continuous and derivatives are economical and meaningful,
start with a gradient-based method. [`argmin`](https://docs.rs/argmin/latest/argmin/)
provides methods including L-BFGS, trust-region, nonlinear conjugate-gradient,
and Gauss-Newton algorithms, together with observers and checkpointing.
Analytical derivatives, automatic differentiation, and simulator sensitivities
are all worth considering.

The word *end-to-end* is important. A derivative of the simulator state is not
automatically a useful derivative of an objective that also contains:

- integer or categorical decoding;
- contact, switching, clipping, or changing event sequences;
- solver failure or rejection of infeasible candidates;
- a maximum, quantile, rank, or failure count over scenarios; or
- noise large enough to obscure local directional information.

Events alone do not invalidate gradients. Diffsol supports forward and adjoint
sensitivities, so smooth parameter fitting is naturally paired with a
gradient-based optimizer. The
[Diffsol discussion](../tutorials/README.md#23-diffsol-why-gradients-are-the-better-default)
explains the boundary. A gradient-free outer layer becomes attractive when
discrete policies, resets, robust aggregation, or failures break the complete
derivative path.

### 3. Is it a canonical combinatorial problem?

Use a domain solver when the problem is fundamentally a standard TSP, vehicle
routing, assignment, scheduling, path, or flow problem. Specialized algorithms
usually outperform a generic real-vector encoding and may provide useful
bounds.

`fcmaes-rust` becomes relevant when that combinatorial core is coupled to
simulation, nonlinear costs, continuous settings, unusual constraints, or
several objectives that the domain solver cannot express. The
[multi-UAV task-assignment](examples.md#multi-uav-task-assignment) and
[flexible job-shop](examples.md#binaries) examples illustrate such mixed
formulations.

### 4. How many evaluations are actually affordable?

Use the total campaign budget, not only the cost of one evaluation. Include
retries, replications, validation, failed simulations, and every worker.

Check *why* an evaluation is expensive before choosing an algorithm:

1. Time the simulator alone.
2. Time it again through the objective wrapper.
3. Measure process launches, file or container round-trips, input parsing, and
   state initialization separately.

These surrounding costs can dominate the physics. Removing them may change the
affordable budget by more than the algorithm choice—and may change which
algorithm is appropriate once evaluations become cheap and parallel.

Non-reentrant global state is a common blocker. It prevents in-process parallel
evaluation and forces slower process-level fan-out. The Python
[`fast-cma-es` Water tutorial](https://github.com/dietmarwo/fast-cma-es/blob/master/tutorials/Water.adoc)
works through that repair on a groundwater model whose shared state initially
prevented parallel objective evaluation.

| Evaluation regime | Usually benchmark first |
| --- | --- |
| Very scarce, expensive evaluations | Bayesian or surrogate-based optimization |
| Moderate budget | A surrogate method and a gradient-free population method |
| High-throughput, parallel evaluations | `fcmaes-rust` retry, MODE, or MAP-Elites |

[`egobox`](https://docs.rs/egobox-ego/latest/egobox_ego/) is a relevant Rust
candidate in the scarce-evaluation regime. Its current EGO implementation
supports constraints, basic mixed-variable spaces, failed evaluations as
hidden constraints, restarts, and batched q-EI evaluation. For deterministic
continuous boxes with 1–32 variables and at most 256 evaluations, this
repository's experimental [`fcmaes.surrogate/1`](job-api/surrogate.md) job
profile is another candidate. In its
[equal-budget comparison](../benchmarks/surrogate-comparison/README.md) it had
the lowest median final regret of the tested GP libraries on four of five
small problems (egobox led on Branin), while BiteOpt beat every GP method on
the separable, many-modal Styblinski–Tang-10.

There is no universal numerical cutoff. Dimension, smoothness, noise, the
number of constraints, batch size, and surrogate choice can shift the
crossover by orders of magnitude. A few hundred evaluations may already be a
large budget for an expensive low-dimensional model and far too small for a
noisy 50-dimensional search.

When both approaches are plausible, compare them under the same wall time and
compute resources. The corrected
[optimizer-boundary experiment](optimizer-boundary.md) shows why equal calls
can be misleading: EGO paid roughly 3–4 seconds of modelling overhead while
DE's measured overhead was about 0.1 milliseconds. BO helped on one small CFD
budget but did not remain ahead as the budget grew.

The [GTOP optimizer comparison](../benchmarks/optimizer-comparison/comparison.md)
demonstrates the high-budget retry regime, not a universal ranking. Under the
common 240,000-evaluation budget, no tested method reached the Tandem target.
In a separate coordinated DE-to-CMA campaign, `fcmaes-rust` reached it in
85 of 100 experiments using about 230.7 million actual evaluations on average.
The alternative BIPOP-CMA-ES stress test reached 0 of 1,000 targets after about
9.47 billion actual evaluations. Those unequal-budget results are evidence for
the value of application-specific adaptive coordination on Tandem, not a
general proof that one optimizer dominates another.

#### Controlled CMA-ES implementation diagnostic

The
[active CMA-ES implementation diagnostic](../benchmarks/cmaes-implementation/README.md)
asks a narrow same-family question. It gives `fcmaes-core` and `cmaes` 0.2.2
the same reflected objective, initial distribution, offspring population,
wall deadline, and three parallel architectures.

The complete 20-pair campaign found no universal quality winner:

- `cmaes` had the serial-throughput advantage on cheap and high-dimensional
  cases.
- `fcmaes-core` had higher median aggregate throughput in the equal
  16-instance multistart arm.
- `cmaes` stopped protectively in 61.5% of publication rows. Deadline use and
  restart policy therefore matter alongside raw active throughput.

Sphere, Ellipsoid, and the other easy analytic cases are diagnostic controls;
they do not show that CMA-ES is the right solver for those problems. At 100 µs
injected cost, the aggregate serial-throughput ratio was already 0.983. For
costlier real objectives, compare time-to-target and success on the application
instead of choosing a library from this microbenchmark.

#### Parallel retry at equal wall time

The
[GTOP equal-wall retry experiment](../benchmarks/gtop-cmaes-retry/README.md)
asks a more practical fixed-machine question: after the same four-second wait,
what solution quality does one serial CMA-ES restart lane deliver, compared
with 16 lanes coordinated by `fcmaes_core::retry`?

The experiment reports best-objective mean and standard deviation. Measured
wall time audits the match, while optimizer starts, evaluations, CPU time, and
active cores expose the extra work. A secondary equal-work pilot checks
scheduler scaling but is not part of the optimizer-quality result.

Across 100 pairs on seven GTOP cases, retry improved the mean objective on
every case and won 86–96 pairs. It improved the standard deviation on only
five cases; SAGAS and Tandem retained larger retry spreads, and six cases had
zero target successes in both arms.

The retry arm completed about 15 times as many independent starts. Under iid
restarts with no information sharing, that alone predicts a win probability of
about 15/16, or 94%. The observed win count therefore confirms the scheduling
mechanism; the mean and standard deviation describe the resulting quality
distribution.

The result shows how parallel retry can buy more opportunities without making
the user wait longer. It does not remove the need for an appropriate optimizer,
coordination strategy, or budget.

### 5. What result must the optimizer return?

- For one selected design, use scalar optimization. Keep genuine feasibility
  conditions separate from preferences where the API permits it.
- For competing objectives, use MODE or weighted multi-objective retry to
  approximate a Pareto set.
- For a repertoire indexed by meaningful behavior descriptors, use
  CVT-MAP-Elites and optionally the Diversifier.

Do not collapse distinct engineering goals into a weighted sum merely because
the scalar API is convenient. Weights encode a decision. If that decision has
not been made, expose the trade-off first.

Other Rust frameworks may fit different priorities. For example,
[`optirustic`](https://docs.rs/optirustic/latest/optirustic/) provides
dedicated NSGA-II and NSGA-III implementations, while
[`radiate`](https://docs.rs/radiate/latest/radiate/) provides a broader genetic
algorithm framework with multi-objective selection, generic genotypes, and
novelty search. Compare the actual execution, persistence, and parallelism
requirements rather than algorithm names alone.

### 6. Is the candidate naturally a bounded real vector?

`fcmaes-rust` optimizes fixed-length `f64` vectors within finite bounds.
Continuous values are direct. Small integer and categorical decisions can
often be decoded by rounding or indexed lookup; random keys can represent
permutations and partitions. The
[combinatorial encoding cookbook](combinatorial-encodings.md) collects tested
integer, categorical, subset, permutation, partition, ordering, and repair
patterns.

If the candidate is inherently a variable-length program, graph, expression
tree, neural topology, or other structure, forcing it into a real vector can
destroy useful locality and make most candidates invalid. Prefer a
genotype-aware evolutionary framework or a domain-specific search.

Dimension also changes the viable algorithm and budget. Full-covariance
CMA-ES work grows roughly quadratically with dimension, and every population
method needs enough evaluations to learn across all coordinates.

**For high-dimensional problems, from about a hundred variables, try
CR-FM-NES and CMA-ES with `hansen_reference=true` first** (Rust
`CmaesParams::hansen_reference`, Python `hansen_reference=True`). The
[high-dimensional benchmark](../benchmarks/high-dimensional/README.md)
compared seven settings on eight applications with 120 to 6,392 variables
and 256 to 4,960 evaluations per retry, in three best-of-eight teams each:

- **CR-FM-NES** had the best median on both CEC 2011 dispatch cases. Its
  optimizer time per candidate was 6 to 20 µs up to 418 variables, against
  68 to 3,857 µs for the two CMA-ES modes, which matters when the objective
  is cheap.
- **The reference mode** (`hansen_reference=true`) had the best median on
  the 418-variable CORT radiotherapy case, a loss of 0.072 against 0.215 for
  active CMA-ES. It also beat active CMA-ES in all three teams on MOPTA08
  and on the ten-unit dispatch. The
  [wind-farm example](../examples/wind_farm/README.md) is a second case where
  it helps.

Keep a third baseline, because neither wins everywhere. DE led the
default-population settings on the two Earth–Mars transfers, where active
CMA-ES beat the reference mode in every team. BiteOpt with its population
capped (`popsize=64`) had the best median of all seven settings on MOPTA08,
both transfers and MuJoCo Ant; its automatic population of 9 + 3d is too
large for such budgets. Dimension alone does not pick the CMA-ES mode, and
three teams are screening precision: compare the candidates on your own
problem.

PGPE is a further candidate when a full covariance is unattractive. The
[neural-controller tutorial](../tutorials/neural-controller-policy-search/)
compares it with CR-FM-NES on a 118-parameter fixed-topology policy with
randomized rollouts. For extremely large differentiable models, gradients and
problem-specific parameterizations are usually the more important advantage.

### 7. Is hard real-time or `no_std` execution required?

`fcmaes-rust` does not currently promise hard real-time bounds or `no_std`
support. A population search is also usually the wrong shape for an online
control loop with a millisecond deadline.

For smooth constrained embedded optimization,
[`optimization-engine`](https://docs.rs/optimization_engine/latest/optimization_engine/)
is one candidate. Its Rust interface accepts a cost, gradient, and constraints;
its PANOC optimizer supports a maximum-duration setting intended for real-time
applications. Whether any solver meets a deadline is a system-level property:
measure worst-case latency, memory, target support, and infeasible cases on the
deployment hardware. “Embedded” does not by itself imply microcontroller,
`no_std`, or a guaranteed control frequency.

Offline optimization can still use `fcmaes-rust` to tune controller parameters
or explore designs before a smaller online controller is deployed.

### 8. When is `fcmaes-rust` a strong candidate?

It is a good fit when most of the following are true:

- the objective is bounded but nonsmooth, discontinuous, multimodal, noisy, or
  mixed-variable;
- gradients are unavailable or unreliable for the complete objective;
- no exact or specialized formulation captures the important behavior;
- evaluations are cheap enough, or parallel enough, for population search and
  retries;
- independent evaluations can be executed concurrently without nested thread
  oversubscription; and
- the required result is one robust design, a Pareto set, or a meaningful
  quality-diversity archive.

The twenty-three [application tutorials](../tutorials/README.md) cover different
reasons for reaching this point: stochastic discrete events, mechanical
discontinuities, intrinsic simulation noise, changing access windows,
mixed-integer controls and solver failures, censored inverse inference,
variable geometry with numerical constraints, and validation-aware
hyperparameter tuning, plus high-dimensional fixed-topology policy search.

## Constraints, noise, and validation can change the choice

Algorithm selection is inseparable from the evaluation protocol:

- If almost all candidates are infeasible, improve the parameterization,
  repair candidates, or use a solver that represents the constraints directly.
- For stochastic objectives, use common random numbers while ranking candidates
  when appropriate, then validate finalists on disjoint seeds.
- For learned models or calibrated simulators, keep a holdout set outside the
  optimizer. More search can otherwise produce a better validation-set exploit
  rather than a better solution.
- Treat simulation failures consistently and report their frequency. An
  arbitrary huge scalar can distort both optimization and comparisons.
- Let one layer own parallelism. Do not combine unrestricted simulator threads
  with unrestricted optimizer workers.

These are not cleanup details. They can determine whether gradients are useful,
whether a surrogate is data-efficient, and whether the reported optimum
generalizes.

## Hybrid and decomposed workflows

The strongest solution often combines methods:

- **Structured solver inside, black-box optimizer outside.** Solve an exact
  routing, flow, or allocation subproblem for every outer design.
- **Global exploration followed by local refinement.** Use parallel retries to
  find promising basins, then refine with CMA-ES or, where locally valid,
  gradients.
- **Gradient-free acquisition optimization.** A surrogate method can use a
  bounded global optimizer for its cheap, multimodal acquisition function.
- **Relaxation before search.** Use a linear or continuous relaxation to obtain
  a bound, starting point, or diagnostic before optimizing the full model.
- **Offline search, online control.** Optimize architecture and policy
  parameters offline; deploy a deterministic real-time controller online.

The DE-to-CMA sequence in coordinated retry is an example of staged
derivative-free exploration and refinement. CMA-ES is not a gradient-based
local solver, so this should not be confused with a classical global-to-local
gradient hybrid. A paired DE→Nelder–Mead experiment also found that improving a
shorter DE prefix did not reliably beat continuing DE for the same resource
rounds; see [The optimizer boundary](optimizer-boundary.md).

jSO, an adaptive DE with a population that shrinks over the budget, is an
alternative first stage for the same sequence. In round 2 of the
[candidate-optimizer benchmark](../benchmarks/candidate-optimizers/DECISION.md)
(ten problems, 400,000 evaluations per repetition in runs of at most
100,000), jSO→CMA had a mean rank of 3.7 against 3.9 for DE→CMA, a
difference within the noise of 20 repetitions. It was significantly better on
GTOC1 and Tandem and significantly worse on Cassini1, Sagas and Messenger
full; jSO alone lost six of the ten problems. Keep DE→CMA as the default and
try jSO→CMA as a second baseline, for example when DE→CMA stalls.
[The algorithm portfolio](algorithm-portfolio.md) has the evidence for jSO
and for every other algorithm in core.

## Symptoms that the choice or formulation is wrong

| Symptom | Likely interpretation |
| --- | --- |
| Every seed converges to the same point in a few hundred evaluations | The problem may be easy or locally smooth; reduce retries and benchmark a local method. |
| Nearly every candidate is infeasible | The encoding or constraint treatment needs work, or a structured solver is more suitable. |
| More retries help but longer individual runs do not | The landscape likely has multiple basins; favor restart diversity or coordinated retry. |
| Results vary across seeds and do not improve with budget | Noise may dominate ranking; improve replication and validation before tuning the optimizer. |
| Best candidates consistently lie on a bound | Revisit the bounds and physical model before changing algorithms. |
| Throughput falls as workers increase | Look for nested thread pools, shared locks, memory bandwidth, or process-start overhead. |
| Improvements disappear on holdout data or seeds | The search is overfitting the evaluation protocol. |
| Encoding the candidate is harder than defining its fitness | A fixed real vector may be the wrong representation. |

## Fair comparison checklist

Before adopting an optimizer, compare at least two plausible choices and record:

1. identical objective, bounds, constraints, failure handling, and decoding;
2. an equal budget in the resource that actually binds — objective
   evaluations when the objective dominates and workers are unavailable, or
   wall time at a stated worker count when evaluations run in parallel — with
   the choice recorded, and including initialization and restarts;
3. actual worker availability and which layer owns parallelism;
4. independent root seeds and, for noisy problems, the same named scenario
   sets;
5. wall time, actual evaluations, final quality, and their distributions;
6. success rate against a predeclared target when one exists; and
7. holdout or higher-fidelity validation of selected solutions.

Report mean and standard deviation across independent experiments, but retain
quantiles or the raw results when distributions are skewed. A single best run
is not an algorithm comparison.

### Reading published comparisons

Optimization results are usually reported against objective-evaluation counts
rather than wall time, because evaluation counts are hardware-independent and
reproducible. That is a reasonable convention, but it carries no parallelism
factor: a method that needs fewer evaluations can still finish later than one
that fills every available worker. When your deployment evaluates in parallel,
treat per-evaluation rankings as informative about the sequential case, and
re-measure at equal wall time before adopting them.

Several Python [`fast-cma-es` tutorials](https://github.com/dietmarwo/fast-cma-es/tree/master/tutorials)
re-examine published surrogate comparisons on their original problems:

- [RobotRover](https://github.com/dietmarwo/fast-cma-es/blob/master/tutorials/RobotRover.adoc)
  re-runs two benchmarks created to evaluate an ensemble Bayesian optimizer.
- [FluidDynamics](https://github.com/dietmarwo/fast-cma-es/blob/master/tutorials/FluidDynamics.adoc)
  uses the Docker-based ESP and PitzDaily CFD problems alongside the MVRSM
  surrogate solver.
- [Hospital](https://github.com/dietmarwo/fast-cma-es/blob/master/tutorials/Hospital.adoc)
  argues that surrogate methods should be compared with parallel rather than
  sequential baselines.

These are results from the earlier Python library, not from this project.

## Quick reference

| Problem shape | Start with |
| --- | --- |
| Linear or mixed-integer linear | `good_lp` with a suitable backend, SCIP, or HiGHS |
| Convex conic | `clarabel` |
| Convex quadratic | `osqp` |
| Smooth with reliable gradients | `argmin` or simulator sensitivities |
| Scarce expensive evaluations | Bayesian/surrogate optimization such as `egobox` |
| Canonical routing, assignment, path, or flow | A specialized or exact solver |
| Hard real-time smooth constrained control | A purpose-built solver such as `optimization-engine` |
| Variable-length programs, graphs, or topologies | A genotype-aware evolutionary framework |
| Nonsmooth, noisy, multimodal, bounded scalar objective | `fcmaes-rust` scalar optimizer plus retry |
| The same with about a hundred variables or more | `fcmaes-rust` CR-FM-NES and CMA-ES with `hansen_reference=true`; BiteOpt with `popsize=64` as a third baseline |
| Pareto set from bounded black-box objectives | `fcmaes-rust` MODE or weighted retry |
| Behaviorally diverse repertoire | `fcmaes-rust` CVT-MAP-Elites and Diversifier |

Third-party capabilities linked above were checked against their public
documentation on 2026-07-24. Recheck versions, features, transitive native
dependencies, licenses, and target support before committing a project to a
specific crate or backend.
