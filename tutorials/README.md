# Optimizing native Rust applications with fcmaes-rust

The [validated-numerics pilot](validated-numerics/) combines a pinned Julia
verifier with [bounded Rust–Julia proof-parameter search](validated-numerics/SEARCH.md).
Its [all-arm audit](validated-numerics/AUDIT.md) independently certifies every
final proposal and retains unsuccessful observations.
Its Rust search workspace is nested under the pilot; it is separate from the
Cargo application tutorials counted in the inventory below.

## 1. Introduction

These tutorials show how to put a native Rust simulation or model-fitting
pipeline directly inside an `fcmaes-rust` objective. There is no Python
callback or serialization boundary in the expensive path: a candidate is
decoded and scored in Rust, and independent candidates are distributed across
native worker threads.

The twenty-three applications deliberately cover different reasons for choosing
gradient-free optimization:

For a smaller on-ramp, use [`foundations/`](../foundations/): it contains
standard academic suites, measured analytic fronts, and seven lessons. The
boundary is intentional: `foundations/` answers “how do I start?”,
[`examples/`](../examples/) answers “what does a realistic objective look
like?”, and this directory answers “how do I run a defensible application
campaign end to end?”. Foundations does not change the application count.

| Tutorial | Simulator | Problem property | Implemented formulations | QD decision |
|---|---|---|---|---|
| [Production line](nexosim-production-line/) | NeXosim | stochastic discrete events and mixed controls | MODE + MAP-Elites | accepted |
| [Trebuchet](rapier-trebuchet/) | Rapier | contact, release and joint-limit discontinuities | BiteOpt retry + MODE + MAP-Elites | accepted |
| [Biochemical oscillator](rebop-oscillator/) | ReBop | intrinsically noisy stochastic reaction paths | BiteOpt retry + MODE + MAP-Elites | accepted |
| [Oscillator topology search](oscillator-topology-search/) | ReBop runtime SSA + signed grammar | variable-dimension nested search, noisy motif evidence, and an agent proposer | deterministic parallel BiteOpt retry + random/evolutionary/Gemma outer controls | not part of the matched three-arm publication |
| [Satellite constellation](brahe-constellation/) | Brahe | access-window appearance/disappearance and worst-gap aggregation | BiteOpt retry + constrained MODE + MAP-Elites | accepted |
| [Voltage control](rustpower-voltage-control/) | RustPower | mixed-integer controls, contingencies and power-flow failures | constrained MODE + MAP-Elites | MODE primary, QD secondary |
| [Atmospheric source localization](dispersion-source-localization/) | ISC-3-derived native model | inverse inference, censoring, model mismatch, and non-identifiability | BiteOpt advanced retry + MODE + MAP-Elites | accepted |
| [Room ventilation](cfd-room-ventilation/) | Custom D2Q9/D2Q5 Rust backend | variable geometry, numerical constraints, worst-case releases, and resolution sensitivity | BiteOpt retry + MODE + MAP-Elites | accepted |
| [ML hyperparameter optimization](ml-hyperparameter-tuning/) | SmartCore decision trees | mixed variables, nested stochastic fitting, validation overfitting, and probability quality | BiteOpt retry + constrained MODE + MAP-Elites | rejected: coverage and diversity pass, niche retention fails |
| [Neural controller policy search](neural-controller-policy-search/) | Native stochastic cart-pole model | 118-dimensional fixed-topology policy, randomized rollouts, and validation variance | PGPE + CR-FM-NES + active CMA-ES/BiteOpt comparison | omitted: one robust controller is the deliverable |
| [GTOC1 “Save the Earth”](gtoc1/) | pykep-core astrodynamics | 87 variables, narrow equality constraints, two multi-revolution Lambert arcs, and low thrust | coordinated DE–CMA-ES + seeded CMA-ES/BiteOpt retry | omitted: one maximum-impact trajectory is the deliverable |
| [Split-brain GTOC1 route search](gtoc1-route-search/) | pykep-core astrodynamics + provider-independent agent boundary | variable-length body orders, unequal optimization costs, duplicate control, and proposal-feedback bias | random/evolutionary/Gemma outer search + equal-budget DE–CMA-ES impulsive MGA | omitted: the diverse MGA-qualified portfolio is the deliverable; assisted Gemma uses prior baseline evidence |
| [Circuit design](sindr-circuit-design/) | sindr AC modified-nodal analysis | log-scaled components, interpolated Bode features, competing filter goals, and E12 discreteness | CMA/DE/Bite retry + constrained MODE + MAP-Elites | accepted: a robust frequency/gain catalogue is the deliverable |
| [Transient gate driver](thevenin-gate-driver/) | thevenin transient modified-nodal analysis | interpolated edge measurements, ringing, current/settling constraints, and independent simulator validation | constrained MODE | omitted: one continuous engineering trade-off front is the deliverable |
| [Optical lens design](optical-lens-design/) | Pure-Rust sequential geometric ray tracer | multimodal bending, hard ray-loss boundaries, and a published prescription gate | CMA/DE/Bite retry + constrained MODE | omitted: a quality/size/material trade-off front is the deliverable |
| [Quadruped gait](rapier-quadruped-gait/) | Rapier 3D | contacts, falls, actual motor work, and terrain overfitting | BiteOpt retry + MAP-Elites | accepted: behavior diversity is the primary deliverable |
| [Phased-array codebook](phased-array-codebook/) | Pure-Rust direct/FFT array-factor model | hardware-quantized controls, worst-case failures, and machine-consumed register codes | CMA/DE/Bite retry + constrained MODE + MAP-Elites | accepted: peak/HPBW clears the corrected 12×10 archive gate |
| [Bilevel energy hub](energy-hub-bilevel/) | Pure-Rust `microlp` dispatch inside each outer candidate | ratio objective, catalogue tiers, inclusion switches, named scenarios, and unequal LP work | CMA/DE/Bite retry + constrained MODE + descriptor-gated MAP-Elites + annual BiteOpt | accepted: corrected 12×10 pilot grid clears the frozen gates; full-archive retention is reported separately |
| [Field-service routing](field-service-routing/) | Pure-Rust route decoder and forward pass | assignment/permutation plateaus, skill compatibility, task-set disruptions, and emergent fleet size | CMA/DE/Bite retry + constrained MODE + descriptor-gated MAP-Elites | rejected: native-grid coverage is 5.83% and all-holdout feasibility retention is zero |
| [Automatic heuristic design](automatic-heuristic-design/) | Native vrp-craft fixed-fleet routing | noisy discrete search inside each objective evaluation | BiteOpt, DE, CMA-ES, GP, code replay and hybrid tuning | exploratory MAP-Elites portfolio tested on new days |
| [Water-network scheduling](water-network-scheduling/) | `epanet-rs` stepwise hydraulics | quantized pump levels, tank-state memory, safety-override plateaus, hydraulic failures, and DDA/PDA separation | CMA/DE/Bite retry + constrained MODE + descriptor-gated MAP-Elites | rejected: coverage reaches 38%, but unseen-demand same-niche retention is only 5.34% |
| [Truss topology and sizing](truss-sizing/) | Native linear-elastic 2-D truss FEM | exact-k topology, catalogue sections, mechanisms, conditioning, settlement, and removal reanalysis | CMA/DE/Bite retry + constrained MODE + descriptor-gated QD | rejected: both emergent pairs miss the frozen minimum per-arm coverage gate |
| [Network coverage](network-coverage/) | Native graph/group kernel + `microlp` tiny oracle | 4,000 binary variables, certified ordinary-edge covers, implicit group pairs, and specialist-baseline comparison | certified matching/primal-dual + DE retry + MODE + marginal greedy | omitted: a Pareto front is the deliverable; marginal greedy dominates finite MODE |

Each directory is a standalone Cargo workspace. This keeps large,
simulator-specific dependency sets out of the main `fcmaes-rust` workspace.
Most use the same local core:

```toml
fcmaes-core = { path = "../../crates/fcmaes-core" }
```

Ten tutorials—the two circuit studies, phased-array codebook, energy hub,
field service, water network, truss sizing, network coverage, oscillator
topology search, and GTOC1 route search—instead pin the published
`fcmaes-core = "=0.1.3"` so their recorded pairings
with the simulator crates are exact; each manifest includes the local path as
a commented development override. Oscillator topology search also carries a
documented narrow ReBop 0.9.7 runtime-expression compatibility patch.

Run commands from the repository root, for example:

```bash
cd tutorials/rapier-trebuchet
cargo run --release -- --help
```

### What you will learn

Across the series you will learn how to:

- wrap an expensive, nonsmooth Rust simulation as an optimizer objective;
- preserve mixed continuous, integer and categorical decisions;
- choose scalar retry, MODE or MAP-Elites from the result the application
  needs;
- use common random numbers and disjoint validation for noisy objectives;
- assign one owner to the CPU worker budget; and
- export native results for reproducible Python/Matplotlib analysis without
  putting Python in the hot evaluation path.

Prerequisites are a current stable Rust toolchain and a platform linker. Each
tutorial pins its standalone dependency graph in `Cargo.lock`. Figure
regeneration additionally needs Python 3.11 or newer:

```bash
cd tutorials/python
python -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python render_all.py --check
```

The quick commands are functional checks; the recorded publication commands
use 16 or 24 workers and range from seconds to several minutes per seed on the
documented Ryzen 9 9950X.

The examples follow four recurring rules:

1. Choose the required result first: one design, a Pareto front, or a
   behavior-diverse archive. Express genuinely distinct engineering goals as
   MODE objectives instead of hiding every preference in one penalty sum.
2. Report constraints explicitly, including simulation failure, whenever the
   formulation supports them.
3. Fix stochastic seed sets during optimization and validate against disjoint
   seeds afterward.
4. Give one layer ownership of parallelism. Benchmark simulator-internal
   parallelism against fcmaes candidate parallelism instead of enabling both
   pools blindly.

MODE and MAP-Elites answer different questions:

- MODE approximates a Pareto front: which feasible designs are nondominated
  over several competing objectives?
- MAP-Elites builds a repertoire: what is the best feasible design found in
  each user-defined behavior niche?

MAP-Elites is useful only when its descriptors express diversity that a user
would actually choose between. It is not a generic replacement for MODE, and
objective values should not be relabeled as descriptors without a reason.

Two tutorials measure different descriptor failures:

- RustPower's first descriptor pair consisted of decision variables. It
  reached 4% coverage, compared with 68% for emergent behavior coordinates at
  the same budget.
- The ML tutorial shows that “emergent” is not enough. Its first pair had rank
  correlation +0.9997 and was effectively one axis twice. On the same 271
  feasible range-study candidates and 20×20 grid, that pair occupied 16 cells;
  the replacement occupied 91.

Descriptors must be jointly reachable and individually reproducible. See the
[CVT-MAP-Elites and Diversifier guide](../docs/optimizers.md#cvt-map-elites-and-diversifier)
for the batch APIs, the [result schema](RESULT_SCHEMA.md), and the
[descriptor-pilot](DESCRIPTOR_PILOT.md) and
[robustness](ROBUSTNESS.md) protocols. The
[Python plotting package](python/) creates reproducible figures. To run
fcmaes optimizations as durable, budgeted jobs rather than in-process calls,
see the [native job API tutorial](job-api/README.md); for small-budget
optimization of expensive deterministic simulations, see the experimental
[surrogate tutorial](surrogate/README.md).

The recorded timings are reproducibility checks from one machine, not
cross-library performance claims. Every detailed tutorial explains its model,
budgets, output files, limitations and validation strategy.

![A candidate is decoded and evaluated in an isolated native Rust simulator before scalar retry, MODE, or MAP-Elites consumes its outputs](images/native-pipeline.svg)

### Short glossary

- **Nondominated / Pareto point:** no retained feasible design is at least as
  good in every objective and strictly better in one.
- **Descriptor:** a measurable behavior or architecture coordinate used to
  organize a QD repertoire, not another name for the optimized objective.
- **Niche:** one archive cell or CVT region; it stores the best quality found
  for that descriptor region.
- **Coverage:** occupied niches divided by archive capacity.
- **QD score:** the sum of reciprocal positive minimized qualities used by the
  current archive implementation; higher is better only for the same
  descriptor bounds and archive geometry.

### Troubleshooting

- An empty or sparse QD archive usually means feasibility is too rare,
  descriptor bounds are wrong, or invalid simulations were correctly rejected.
  Inspect the invalid and clipping counts before increasing the budget. If the
  descriptors are themselves decision variables, no budget will help: the
  archive can only reach the part of that input space which is also feasible.
  See the RustPower tutorial for the measured before/after.
- If performance worsens as workers increase, check for a nested simulator
  thread pool. NeXosim and Brahe make the two ownership choices explicit.
- If stochastic elites move between niches on validation, increase replication
  count and show both training and holdout maps; do not hide the migration. If
  migration stays high at every grid resolution, the descriptor itself is the
  high-variance part. The ML tutorial measures this directly: its
  threshold-derived precision axis moves a median 1.74 cells between tuning and
  selection while its distributional sharpness axis moves 0.23, so retention
  fails at 20x20 and still fails at 4x4.
- Run `cargo test` and `cargo clippy --all-targets -- -D warnings` inside a
  standalone tutorial directory. The root workspace deliberately excludes
  these simulator-heavy crates.
- Run `python tutorials/python/check_docs.py` from the public repository root
  after moving result or image files.

## 2. NeXosim: production-line digital twin

[NeXosim](https://github.com/asynchronics/nexosim) is a component-oriented
discrete-event simulation framework. The tutorial models

```text
source → machine A → finite buffer → machine B → inspection
                                            ↘ rework or shipping
```

Orders, processing times, failures, repairs and quality outcomes are
stochastic. MODE chooses buffer capacity, machine speeds, maintenance
thresholds, rework routing, dispatch priority and staffing. It minimizes
negative throughput, lead time, work in progress, and energy/staffing cost.
Integer capacity and staffing decisions coexist with continuous policies.

MAP-Elites is implemented as the complementary operating-catalog view.
Achieved throughput and mean WIP form the two-dimensional behavior map;
lead time, cost and failure/overflow penalties determine within-niche quality.
Every retained policy is re-evaluated on disjoint stochastic seeds. Three
100,096-evaluation runs reached 30.583% mean coverage; only 38.908% of elites
remained in the same holdout niche, an important warning against hiding
simulation uncertainty.

This tutorial is primarily about parallel architecture. It compares:

- many serial NeXosim replications evaluated concurrently by fcmaes; and
- serial candidate evaluation where one NeXosim bench owns the thread pool.

Both modes use identical candidates, replications and total worker counts, so
the comparison does not hide nested oversubscription. For this small,
replication-heavy bench, outer fcmaes parallelism was much faster; a larger
model with more simultaneous component work can reverse that outcome.

```bash
cd tutorials/nexosim-production-line
cargo run --release -- \
  --strategy both --workers 16 \
  --evaluations 512 --popsize 32 \
  --replications 4 --horizon 240 --seed 42
```

See the [complete NeXosim tutorial](nexosim-production-line/README.md) for the
event model, common-random-number setup, benchmark interpretation and tests.

![Production-line event flow and the two mutually exclusive owners of parallelism](nexosim-production-line/images/architecture.svg)

## 3. Rapier: discontinuous mechanical design

[Rapier](https://github.com/dimforge/rapier) supplies the rigid-body dynamics
for a two-dimensional trebuchet/robotic thrower. fcmaes chooses arm and sling
lengths, masses, initial and release angles, damping and pivot friction.

The projectile is attached through a rope joint and released when the arm
crosses the selected angle. Contact, joint limits and removal of the joint make
small parameter changes capable of producing qualitatively different
trajectories. Those discontinuities are exactly where finite-difference
gradients become unreliable.

The tutorial presents both:

- BiteOpt parallel retry for a scalar target-error/resource score; and
- MODE for the Pareto trade-off among landing error, available energy and peak
  pivot load.

MAP-Elites is implemented because mechanically different throws can be useful
even when they have similar scalar scores. Trajectory apex and release time
are behavior descriptors; target error, energy and peak load determine quality
inside each niche. Invalid releases are rejected. Across three
200,192-evaluation runs the archive reached 40.583% mean coverage with a
0.022% descriptor-clipping rate.

Rapier's internal parallel feature is disabled. Each physics evaluation is
deterministic and serial, while fcmaes distributes evaluations across workers.
The selected design can be replayed in a self-contained browser animation.

```bash
cd tutorials/rapier-trebuchet
cargo run --release -- \
  --mode all --workers 24 --target 35 \
  --evaluations 20000 --retries 24 \
  --mo-evaluations 200000 --popsize 256 \
  --qd-evaluations 200000 --qd-capacity 400 \
  --qd-chunk-size 256 --seed 42
```

See the [complete Rapier tutorial](rapier-trebuchet/README.md) for the physical
model, serious-run results, Pareto extremes and replay output.

![Scalar, MODE, and MAP-Elites evaluate isolated Rapier worlds through one fcmaes worker pool](rapier-trebuchet/images/architecture.svg)

## 4. ReBop: robust stochastic oscillator design

[ReBop](https://github.com/Armavica/rebop) simulates well-mixed stochastic
chemical reaction networks. This tutorial optimizes the logarithms of all 15
kinetic rates in the Vilar oscillator using its compiled macro DSL.

Every candidate is evaluated on the same named stochastic seed set. This
common-random-number design reduces comparison noise without pretending the
objective is deterministic. A disjoint holdout seed set is used only after
optimization, so the report exposes designs that overfit the training paths.

The scalar BiteOpt formulation combines period error, spectral impurity,
amplitude, autocorrelation, molecule count and failure rate. MODE separately
minimizes oscillation error, molecular resource use and stochastic fragility.
This is a native Rust example of robust optimization under intrinsic
simulation noise.

Mean oscillation period and amplitude are the implemented phenotype
descriptors, while spectral purity, molecule cost, fragility and failed-run
fraction determine cell quality. The archive answers “which robust circuit is
best for every reachable period/amplitude combination?” MODE remains present
for the three explicit objective trade-offs. Three 20,096-evaluation QD runs
reached 97.833% mean training coverage; every elite was then checked with
disjoint holdout seeds, and only 37.843% stayed in the same niche.

```bash
cd tutorials/rebop-oscillator
cargo run --release -- \
  --mode both --workers 24 --target-period 20 \
  --replications 4 --validation-replications 8 \
  --evaluations 2000 --retries 24 \
  --mo-evaluations 20000 --popsize 256 --seed 42
```

See the [complete ReBop tutorial](rebop-oscillator/README.md) for seed control,
signal metrics, training/holdout results and reaction-rate bounds.

![Common training paths, period-amplitude repertoire search, and disjoint stochastic validation](rebop-oscillator/images/architecture.svg)

## 5. ReBop runtime networks: split-brain oscillator topology search

The [oscillator-topology-search tutorial](oscillator-topology-search/) moves
the design decision from fixed Vilar rates to a signed three-gene topology.
An outer grammar proposes nine activation/inhibition/absence slots; BiteOpt
tunes a variable 10–18-dimensional kinetic vector for every accepted
topology. Independent deterministic BiteOpt retries can use all requested
worker cores without making the evolutionary or agent proposal history stale.
Native ReBop Gillespie paths share training random streams and use disjoint
validation streams.

The matched seed-42 publication gives random, eight-elite evolutionary, and a
local Gemma 4 31B Q8 plus v4-menu policy 200 accepted topologies each. Every
topology gets 16 × 12,000 inner objective calls. Their best holdout scores are
respectively 0.613988, 0.483957, and 0.471418; medians are 2.950889, 2.636004,
and 0.957210. The unseen-candidate menu eliminates duplicate and transport
failures. Its unlabeled repressilator vector was offered 17 times and selected
at proposal 188; the reference label itself remained held out. The result is a
one-seed case study of the complete menu–model policy, not a general model
ranking; a menu-matched non-model selector remains an open ablation.

![Discrete topology proposals are separated from fixed-budget stochastic evidence](oscillator-topology-search/images/architecture.svg)

```bash
cd tutorials/oscillator-topology-search
cargo run --release --locked -- \
  --mode report --preset publication --accepted-candidates 200 \
  --inner-retries 16 --workers 16 --evaluations 12000 \
  --seed 42 --output results/publication
```

See the [complete split-brain oscillator tutorial](oscillator-topology-search/README.md)
for the runtime model, compatibility notice, score contract, agent boundary,
publication evidence and limitations.

## 6. Brahe: constellation access optimization

[Brahe](https://github.com/duncaneddy/brahe) provides orbit propagation,
ground-station data and access-window calculations. The tutorial chooses the
shared altitude and inclination plus independent RAAN and mean anomaly for four
satellites.

For six ground stations it propagates 24 hours, finds and merges access
windows, rejects short passes, then evaluates worst communication gap, total
contact duration and launch-complexity proxies. An access window appearing or
disappearing changes the objective discontinuously; the maximum-gap operation
adds another nonsmooth layer.

BiteOpt retry handles a scalar design score. Constrained MODE exposes the
gap/contact/cost trade-off while enforcing a minimum number of accepted passes
per station. The tutorial also compares fcmaes-owned outer parallelism with
Brahe-owned access parallelism without allowing both pools to expand together.
Finalists can optionally be checked with Brahe's higher-fidelity numerical
propagator.

The QD pilot passed: altitude and circular RAAN spread distinguish
architecturally meaningful constellations without duplicating MODE objectives.
Candidates missing the per-station pass constraint are rejected. Three
4,096-evaluation runs reached 99.167% mean coverage of a 400-cell archive.
Constrained MODE remains the direct view when the question is the three-way
gap/contact/launch-cost trade-off.

```bash
cd tutorials/brahe-constellation
cargo run --release -- \
  --mode all --workers 24 --parallel outer \
  --evaluations 500 --retries 24 \
  --mo-evaluations 8192 --popsize 256 \
  --qd-evaluations 4096 --qd-capacity 400 \
  --qd-chunk-size 128 --seed 42 \
  --numerical-validation
```

See the [complete Brahe tutorial](brahe-constellation/README.md) for station
selection, access rules, thread-pool ownership and validation limitations.

![Four-satellite propagation, access aggregation, MODE and the accepted architecture archive](brahe-constellation/images/architecture.svg)

## 7. RustPower: robust mixed-integer voltage control

[RustPower](https://github.com/chengts95/rustpower) performs steady-state AC
power-flow analysis. The tutorial uses its embedded IEEE-39 case and pure-Rust
RSparse solver path over six deterministic load, renewable, battery and N−1
line-outage scenarios.

The 20 controls include generator voltage setpoints, integer transformer taps,
categorical capacitor and battery locations, capacitor steps, battery capacity
and renewable curtailment. Constrained MODE minimizes mean line loss, voltage
deviation, lifecycle cost and worst security stress.

Voltage breaches, thermal overload and non-convergence are separate
constraints. A failed Newton solve is not replaced with an arbitrary enormous
objective value: its failed fraction and clipped residual form a calibrated
constraint violation. This preserves objective scales and makes feasibility
auditable.

Constrained MODE is the primary formulation because losses, voltage quality,
investment, and security are competing goals with hard feasibility limits.
MODE was retained when the QD study was corrected; it was not replaced.

The QD evidence records a descriptor redesign:

- The first attempt used continuous battery MW and capacitor MVAr. After
  100,097 evaluations it occupied only 16/400 niches, while battery capacity
  remained within 269.9–274.2 MW. Both axes were decision variables, so the
  archive mostly re-plotted its search box.
- The corrected attempt used weighted-mean bus voltage and security-utilization
  spread across six solved scenarios. At the same budget, mean coverage over
  three seeds rose from 4.0% to 68.0%, with no descriptor clipping.

The corrected archive is a useful operating-strategy repertoire. Asset siting
and sizing remain nearly unique on this network; the redesign confirms that
fact rather than hiding it.

```bash
cd tutorials/rustpower-voltage-control
cargo run --release -- \
  --mode optimize --workers 24 \
  --evaluations 8192 --popsize 128 --seed 42
```

See the [complete RustPower tutorial](rustpower-voltage-control/README.md) for
scenario definitions, rating calibration, licensing/build caveats and the
recorded Pareto result.

![Six-scenario voltage-control evaluation, constrained MODE, and the recorded MAP-Elites archive](rustpower-voltage-control/images/architecture.svg)

## 8. Atmospheric dispersion: robust source localization

The [dispersion tutorial](dispersion-source-localization/) is an inverse
problem rather than another forward engineering design. A native Rust
Gaussian-plume model infers the positions, emission rates, and release heights
of two sources together with wind and spread corrections from censored
receptor observations.

Its numerical equations are adapted from the MIT-licensed
[`really-simple-dispersion-wasm`](https://github.com/joshuanunn/really-simple-dispersion-wasm),
but the browser and WebAssembly layers are not used. Concentration is evaluated
only at the receptors required by the objective. The model is derived from the
superseded ISC-3 model and is explicitly educational, not suitable for
regulatory or safety decisions.

The deterministic synthetic dataset has separate sensors and weather for
training and validation. Observation-specific spread perturbations, relative
noise, background concentration, and a detection limit prevent the inverse
problem from being an exact replay of its own forward model.

BiteOpt coordinated advanced retry searches for one robust estimate. MODE
retains the trade-off among mean reconstruction error, tail/detection error,
and total emission. MAP-Elites remains complementary: emission-weighted source
centroid coordinates organize a map of alternative hypotheses, while the
robust reconstruction score chooses the elite inside each cell. Archive
coverage is not interpreted as a confidence region.

Recorded 24-worker runs reduced the mean hidden-source position error from
860.4 m for the initial baseline to 15.2 m for scalar retry and 11.7 m for the
selected MODE point. Three 200,192-evaluation QD runs filled all 400 centroid
niches; the quality gradient across that deliberately complete map, not
coverage by itself, is the useful result.

```bash
cd tutorials/dispersion-source-localization
cargo run --release -- \
  --mode all --workers 24 \
  --evaluations 5000 --retries 24 --depth 6 --max-eval-fac 6 \
  --mo-evaluations 200000 --popsize 256 \
  --qd-evaluations 200000 --qd-capacity 400 \
  --qd-chunk-size 256 --seed 42
```

See the
[complete atmospheric dispersion tutorial](dispersion-source-localization/README.md)
for the decision vector, model attribution, held-out results, serious-run
budgets, QD interpretation, and limitations.

![Receptor observations feed a native inverse model, three complementary optimization formulations, and disjoint holdout validation](dispersion-source-localization/images/architecture.svg)

## 9. Room ventilation: optimization with a purpose-built backend

The [room-ventilation tutorial](cfd-room-ventilation/) demonstrates a case
where the objective needs a small simulation kernel tailored to optimization.
Every candidate changes two wall vents and an internal baffle. A custom native
Rust backend rebuilds that geometry, solves D2Q9 lattice-Boltzmann flow, and
reuses the flow field for three D2Q5 pollutant releases.

The custom implementation keeps solver state isolated and deterministic while
fcmaes evaluates candidates in parallel. It also makes the backend part of the
tutorial model rather than an independently validated engineering package.
The tutorial therefore pairs optimization results with a straight-channel
property check, three-grid sensitivity, three optimizer seeds, and three
held-out pollutant releases.

MODE preserves exposure, receptor concentration, fan-proxy, and final-mass
trade-offs. MAP-Elites organizes feasible alternatives by fresh-air flow and
occupied-zone low-velocity fraction. Across seeds 42–44, MODE obtained
training quality `1.122344 ± 0.004929` and held-out quality
`1.492211 ± 0.004592`; MAP-Elites filled `76.00% ± 1.56%` of 400 niches.
The coarse-grid MODE representative slightly violates the flux constraint, so
the result is explicitly described as resolution sensitivity rather than grid
convergence.

```bash
cd tutorials/cfd-room-ventilation
cargo run --release --bin cfd-room-ventilation -- \
  --mode all --workers 16 \
  --mo-evaluations 2048 --popsize 128 \
  --qd-evaluations 2048 --qd-capacity 100 --qd-chunk-size 128 \
  --seed 42 --output results/smoke
```

See the [complete room-ventilation tutorial](cfd-room-ventilation/README.md)
for robust source sets, equal-budget publication commands, backend scope,
verification evidence, and deterministic figure regeneration.

![Baseline and optimized velocity and pollutant fields from the custom Rust backend](cfd-room-ventilation/images/flow-fields.svg)

## 10. ML hyperparameter optimization: validation-aware search

The [hyperparameter-tuning tutorial](ml-hyperparameter-tuning/) turns a
SmartCore decision tree into a deterministic, bagged probability forest and
optimizes eight mixed hyperparameters. The entire expensive path—bootstrap
sampling, feature subspaces, fitting, probability prediction, and metric
calculation—runs in Rust. Python is used only to render recorded artifacts.

This tutorial focuses on experimental discipline as much as optimizer speed.
It uses fixed stratified tuning folds with common model seeds, a disjoint
selection set for top-candidate re-ranking, and an independently seeded final
test set that is not evaluated until a hash-bound study plan is frozen.
Reported budgets count both candidate evaluations and underlying model fits.

Three formulations answer different questions:

- BiteOpt retry minimizes constrained cross-validated log-loss and returns one
  selected configuration;
- constrained MODE exposes probability quality, ranking quality, serialized
  model size, and a structural prediction-work proxy; and
- MAP-Elites explores alternatives by precision at threshold 0.5 and
  predicted-probability sharpness.

The descriptor pair is itself a recorded lesson, and a different one from the
RustPower case. Both of the originally proposed axes — predicted-positive rate
and the log false-positive/false-negative ratio — are emergent model behavior,
so neither repeats the decision-variable mistake. They still failed:

- with the threshold fixed at 0.5, the axes are a monotone function of each
  other (rank correlation +0.999715 over 271 feasible candidates); and
- the reachable region is a narrow ribbon inside a two-dimensional grid.

The raw range-study candidates and deterministic summary are checked in. Two
emergent descriptors can still be the same axis twice; verify that a pair is
*jointly reachable* before spending a campaign on it.

The checked-in quick run is a functional smoke study, not publication
evidence. It exercises the complete protocol, baselines, budget sweep,
prediction-latency benchmark, finalization guard, and deterministic figures.

The three-seed publication QD study was **rejected**:

- coverage (49.0%) and configuration diversity (196) pass their registered
  thresholds;
- niche retention (6.8%) fails the 50% requirement because precision does not
  reproduce between fixed-fold tuning and the disjoint selection set.

The saved elites were revalidated after a validation-only aggregation defect
was corrected, so both sides now describe single-forest behavior. Training
archives and optimizer budgets are unchanged, and every manifest records that
scope.

```bash
cd tutorials/ml-hyperparameter-tuning
cargo run --release -- \
  --preset smoke --mode all --workers 4 --seed 42 \
  --output results/quick
```

See the
[complete ML hyperparameter-optimization tutorial](ml-hyperparameter-tuning/README.md)
for the parameter decoder, probability-forest adapter, objective protocol,
fair-comparison rules, commands, results, and limitations.

![A validation-aware optimization protocol separates tuning, selection, and final reporting](ml-hyperparameter-tuning/images/architecture.svg)

## 11. PGPE and CR-FM-NES: fixed-topology policy search

The [neural-controller tutorial](neural-controller-policy-search/) gives PGPE
and CR-FM-NES a direct-policy-search showcase. A native Rust cart-pole model
randomizes plant parameters, initial conditions, sensor perturbations and
disturbances. The optimized `5 → 16 → 1` neural policy has 118 continuous
weights and receives no gradients.

The experiment contrasts fixed common training scenarios with deterministically
rotating common scenarios, then evaluates every final policy on disjoint
plants. Active CMA-ES and BiteOpt use the same bounds, population size,
candidate and rollout budgets, scenario schedules, and validation protocol as
comparison points. Five roots and exactly 20,480 candidates per run show PGPE
leading under this recorded budget: rotating-scenario PGPE reached a
`0.620 ± 0.376` validation score and `68.3% ± 39.9%` holdout success. The
selected controller then achieved `97.8%` success on a one-time frozen
1,024-scenario final test.

Candidate-level parallelism reduced PGPE wall time from `2.051 s` at one
worker to `0.155 s` at 24 workers for the identical run. The simulator remains
serial and isolated inside each objective call, so fcmaes owns the worker
budget.

```bash
cd tutorials/neural-controller-policy-search
cargo run --release -- \
  --experiment single --algo all \
  --evaluations 2048 --popsize 64 --workers 16 \
  --train-scenarios 2 --validation-scenarios 32 \
  --horizon 200 --seeds 1 --output results/smoke
```

This tutorial deliberately omits MODE and MAP-Elites. Its question is which
optimizer can find one robust policy for a fixed architecture and scalar
control criterion. A Pareto formulation would be justified if control effort,
robustness and settling time were independent deliverables; QD would be
justified if users needed a repertoire indexed by meaningful controller
behaviors. Neither is needed to demonstrate the intended PGPE/CR-FM-NES use
case.

![Validation score and holdout success for fixed and rotating training scenarios](neural-controller-policy-search/images/publication/quality.svg)

See the [complete neural-controller policy-search tutorial](neural-controller-policy-search/README.md)
for the model, objective, fixed-versus-rotating noise protocol, baselines,
frozen test, scaling experiment, raw results and limitations.

## 12. GTOC1 “Save the Earth”: multi-fidelity trajectory optimization

The [GTOC1 tutorial](gtoc1/) combines `pykep-core` and `fcmaes-core` to
reproduce the EVEEEJSJA asteroid-impact trajectory disclosed by JPL. Its
87-variable objective contains encounter dates, endpoint geometry, final mass,
and 24 spherical Sims-Flanagan controls. Seven selected Lambert arcs—two of
them multi-revolution—and unpowered flyby constraints complete the mission.

This example focuses on continuation across model fidelity and optimizer
scale. Its campaign record explains how an earlier 12-segment model was
repaired with coordinated DE–CMA-ES, refined with incumbent-seeded CMA-ES,
doubled to 24 segments, and finally repaired at the highest available
VSOP2013 coefficient precision. The current executable intentionally ships
only the final 24-segment, `1e-9` model and labels this history accordingly.

The chapter now places that fixed-order experiment inside the complete GTOC1
search: propose planet orders, rank them with a cheap Lambert/flyby model, and
promote selected candidates into costly low-thrust validation. It also maps
the `autoresearch-circuit` split-brain architecture onto this task: an AI agent
selects discrete route structures while `fcmaes-core` optimizes their
continuous timings under equal budgets.

The stored continuous-thrust solution scores `1,843,300.529365` inside the
Rust model, about 6,699 points below JPL's reported `1,850,000`, with a
`1.58e-11` normalized low-thrust mismatch (`1.50e-10` when repropagated with
DOP853) and a daily-sampled minimum solar distance of `0.671522 AU`. An earlier
Sims–Flanagan approximation scored `1,850,730.667522`, but finite-thrust
propagation exposed a `3.23e-2` endpoint mismatch, so it is kept only as a
warning. The chapter is explicit that this is not a new official competition
result: pykep-core supplies VSOP2013 Earth-Moon-barycentre states rather than
the required DE405-equivalent Earth-centre ephemeris. The active Venus
periapsis margin is only 0.225 m, and pykep-core rejects VSOP2013 thresholds
below `1e-9`, so the model cannot establish that margin's robustness.

![The GTOC1 split-brain architecture separates AI planet-order proposals, continuous timing optimization, cheap scoring, and costly low-thrust validation](gtoc1/images/split-brain.svg)

```bash
cd tutorials/gtoc1
cargo run --release -- --algorithm inspect
cargo test
```

See the [complete GTOC1 tutorial](gtoc1/README.md) for the competition
background, multi-fidelity and split-brain architectures, mission
transcription, objective construction, staged search, parallel retry commands,
measured wall times, feasibility checks, and scoring limitation.

### 12.1 Split-brain planet-order search

The [route-search companion](gtoc1-route-search/) now asks a narrower and more
scalable question: which unique body orders deserve a separate low-thrust
study? A proposer supplies only the order. Deterministic Rust owns grammar,
pair-derived Lambert directions, duplicate and diversity control, equal-budget
DE–CMA-ES timing optimization, powered-flyby accounting, the impulsive MGA
score, crash-safe archives, and all result claims.

The reviewed seed-42 evidence contains 100-route blind random, evolutionary,
and local Gemma 4 31B arms:

- Cold Gemma selects 90 fourteen-encounter routes, occupies 63 niches, and
  reaches a 19.676 M best-20 sum versus 22.140 M for evolutionary search. It
  consumes 178.7 worker-hours.
- A separately named prior-informed follow-up uses length-stratified menus and
  ranked fallbacks. It occupies 81 niches and reaches a 26.964 M best-20 sum.
  The incremental run uses 71.2 worker-hours; including the random and
  evolutionary archives required as prior evidence raises the complete chain
  to 231.7 worker-hours.

This supports the protocol repair. It is not an independent fourth arm or a
general model-capability result.

![The route proposer is separated from deterministic Rust grammar, optimization, physics, archive, and evidence](gtoc1-route-search/images/architecture.svg)

![Cold Gemma's long-route collapse is replaced by an assisted concentration in the 7–9 encounter band](gtoc1-route-search/images/mga-length-mix.svg)

## 13. sindr: smooth features and manufacturable circuit catalogues

The [circuit-design tutorial](sindr-circuit-design/) puts `sindr` AC analysis
inside three native optimization formulations. It first demonstrates why a
sampled Bode-curve arg-max creates a staircase objective and replaces it with
log-frequency peak and crossing interpolation. Parallel retry then compares
CMA-ES, DE, and BiteOpt on the same requested budget.

The second module uses constrained MODE to retain cutoff/ripple/capacitance
trade-offs for a fourth-order low-pass. The third rounds continuous archive
coordinates to explicit E12 tables and uses common ±5% tolerance draws to
build a reproducible frequency/gain catalogue. A range study freezes the
descriptor box before MAP-Elites runs; out-of-range responses are counted and
rejected rather than hidden in boundary niches.

![Native decode, sindr AC solve, smooth feature extraction, and three fcmaes result types](sindr-circuit-design/images/architecture.svg)

```bash
cd tutorials/sindr-circuit-design
cargo run --release -- --preset smoke --mode all --workers 2 --no-output
```

See the [complete circuit-design tutorial](sindr-circuit-design/README.md) for
the netlists, feature tests, objectives, E12 encoding, recorded evidence,
deterministic visualizations, and the deliberately limited alpha-simulator
scope.

## 14. thevenin: validated transient gate-driver trade-offs

The [gate-driver tutorial](thevenin-gate-driver/) keeps the optimization hot
path pure Rust while adding the transient controls deliberately absent from the
companion `sindr` tutorial. MODE trades 10–90% rise time against gate
overshoot while enforcing peak-current and 2% settling constraints.

The tutorial uses a single checked-in SPICE template for optimization and
validation. Before publication, a boundary-inclusive 7×7 design grid is
replayed independently through libngspice, all five metric-error limits must
pass, and the 50 ps maximum timestep is checked against a 25 ps refinement.

![Pure-Rust optimization plus a publication-only ngspice validation branch](thevenin-gate-driver/images/architecture.svg)

```bash
cd tutorials/thevenin-gate-driver
cargo run --release -- --mode all --preset smoke --workers 2 --no-output
```

See the [complete transient tutorial](thevenin-gate-driver/README.md) for the
circuit model, objectives, measurement interpolation, MODE front, scaling
study, ngspice harness, validation limits, dependency notice, and exact
publication commands.

## 15. Pure-Rust optics: validated multimodal lens design

The [optical-design tutorial](optical-lens-design/) implements the compact
closed-form core of sequential geometric optics—sphere intersections, vector
Snell refraction, Sellmeier dispersion, and paraxial first-order
calculations—in Rust. A disclosed Optiland Cooke prescription and a pupil-grid
study must pass before CMA-ES, DE, BiteOpt, or constrained MODE results are
admitted.

![A serial auditable ray trace feeds scalar retry or constrained MODE](optical-lens-design/images/architecture.svg)

```bash
cd tutorials/optical-lens-design
cargo run --release -- --preset smoke --mode all --workers 4 --no-output
```

See the [complete optical tutorial](optical-lens-design/README.md) for the
prescription, validation limits, spot diagrams, and spot/length/glass front.

## 16. Rapier quadruped: contact-derived gait repertoires

The [quadruped tutorial](rapier-quadruped-gait/) makes MAP-Elites the primary
answer. A 25-variable CPG drives eight ideal motors in a deterministic
9-body Rapier model. Duty factor comes from narrow-phase foot contacts,
mechanical work comes from motor impulse and measured relative speed, and
every elite is replayed on five terrain seeds excluded from training.

![A CPG controls Rapier before MAP-Elites or BiteOpt consumes the measured rollout](rapier-quadruped-gait/images/architecture.svg)

```bash
cd tutorials/rapier-quadruped-gait
cargo run --release -- --preset smoke --mode all --workers 4 --no-output
```

See the [complete gait tutorial](rapier-quadruped-gait/README.md) for the range
study, contact strips, equal-budget scalar baseline, and held-out robustness.

## 17. Quantized phased arrays: robust beams and register codebooks

The [phased-array tutorial](phased-array-codebook/) implements direct-sum and
native-node FFT array-factor kernels, then optimizes 6-bit phase and 5-bit
attenuator registers. The physical objective is a staircase, and every
candidate is replayed over 49 named training cases including all single
failures and 24 distinct dual failures.

Equal-budget CMA-ES, DE, and BiteOpt synthesize one robust 20° beam.
Constrained MODE exposes gain, PSLL, active-element count, and degradation
trade-offs. A pre-registered descriptor pilot prevents the MAP-Elites story
from being chosen after seeing the archive: peak direction and HPBW reach
40.83% coverage on the archive's actual 12×10 grid and retain 95.07% of
comparable niches on representative holdout, so QD is accepted. The retained
codebook exports exact register codes and records all held-out niche
migrations.

![Quantized controls, named failures, and three distinct result formulations](phased-array-codebook/images/architecture.svg)

```bash
cd tutorials/phased-array-codebook
cargo run --release --locked -- \
  --preset smoke --mode all --workers 2 --seed 42 --no-output
```

See the [complete phased-array tutorial](phased-array-codebook/README.md) for
the kernel contract, metric validation, robustness scenarios, descriptor
gate, measured results, non-uniform geometry arm, artifacts, and limitations.

## 18. Bilevel energy hub: a global outer problem around a convex inner LP

The [energy-hub tutorial](energy-hub-bilevel/) makes the optimizer boundary
explicit. For fixed capacities, `microlp` solves electricity and storage
dispatch to proven optimality; there is no reason to apply a global optimizer
to that LP. The outer problem adds grid-catalogue steps, inclusion switches,
and LCOE, then evaluates every candidate over five named scenarios.

The first figure measures the convex continuous total-cost baseline before
showing where the delivered objective crosses discrete pieces. Equal-budget
CMA-ES, DE, and BiteOpt report outer calls, inner LP solves, pivots, and wall
time. Constrained MODE exposes capital/emissions/curtailment trade-offs. The
pre-registered battery-use/import descriptor clears its gates on the exact
12×10 `fcmaes-core` archive grid, so the measured MAP-Elites arm runs; its
lower full-archive holdout retention remains explicit. A focused chronological
arm sizes hydrogen at six-hour resolution and validates the selected design
over all 8,760 hours.

![A global outer search repeatedly invokes a serial proven-optimal dispatch LP](energy-hub-bilevel/images/architecture.svg)

```bash
cd tutorials/energy-hub-bilevel
cargo run --release --locked -- \
  --preset smoke --mode all --workers 2 --seed 42 --no-output
```

See the [complete energy-hub tutorial](energy-hub-bilevel/README.md) for the LP
formulation, invariants, solver gate, landscape evidence, descriptor verdict,
annual H₂ extension, artifacts, and limitations.

## 19. Field-service routing: random-key assignments and permutations

The [field-service tutorial](field-service-routing/) maps two continuous key
blocks to compatible vehicle assignments and a deterministic priority order.
Its fixed 52-task superset lets cancellation, urgent insertion, and vehicle
unavailability share one 104-coordinate optimizer vector.

Tests prove exact-once active-task service, skill compatibility, flat
equal-width assignment bins, deterministic ties, two single-coordinate
plateau bounds, and serial/parallel batch equivalence. A separately written
in-repository scorer agrees exactly on 1,000 supplied random routes.

The publication protocol compares equal-budget CMA-ES, DE, and BiteOpt retry,
then runs a soft-window constrained MODE front. An explicit seed baseline makes
the scalar result auditable: BiteOpt improves robust cost from 1108.7515 to
1100.6531, while CMA-ES and DE retain the seed. Its registered MAP-Elites axes
are rejected: only 5.83% of the archive-native descriptor cells were reached
and no sampled plan remained hard-feasible over every structurally different
holdout. The QD implementation remains replay-tested, but its publication
manifest is a schema-compliant skip.

![Continuous keys produce exact-once routes before robust optimization consumes their metrics](field-service-routing/images/architecture.svg)

```bash
cd tutorials/field-service-routing
cargo run --release --locked -- \
  --mode all --preset publication --workers 4 --seed 42 \
  --output results/publication
```

See the [complete field-service tutorial](field-service-routing/README.md) for
the frozen cost specification, route maps, measured solver-choice discussion,
and descriptor-gate evidence.

## 20. Water networks: robust schedules around stateful hydraulics

The [water-network tutorial](water-network-scheduling/) puts a stepwise
`epanet-rs` extended-period simulation inside independent fcmaes candidates.
Its 28 normalized coordinates decode to two quantized pump schedules, coupled
tank thresholds, a pressure-reducing-valve setpoint, and a pump-priority rule.
Tank safety overrides have one tested precedence function; feet/cfs solver
state crosses one explicit SI boundary.

The implementation does not pretend that unsupported EPANET sections exist.
Energy is integrated from flow, head and a documented synthetic efficiency
curve; excess pressure is labelled a proxy rather than leakage physics. Six
DDA training scenarios share a robust objective, while PDA outage results are
reported diagnostically and cannot enter that aggregate.

The publication protocol passes conservation, analytical one-pipe, offline
power-oracle, accumulation-replay and positive safety-override gates. BiteOpt
retains the best scalar plan at 67.169 cost units. The corrected descriptor
pilot rejects MAP-Elites: the primary pair reaches only 38% coverage and just
5.34% of comparable plans remain in the same fine-grid niche under the unseen
demand profile. The QD manifest records a skip rather than publishing a
misleading catalogue. Constrained MODE retains 83 nondominated schedules. A
legal tank-free benchmark measures candidate-owned parallelism at about six
times internal EPS throughput on the publication machine.

![The tutorial makes controls, hydraulic state, economics, and parallel ownership explicit](water-network-scheduling/images/architecture.svg)

```bash
cd tutorials/water-network-scheduling
cargo run --release --locked -- \
  --mode all --preset publication --workers 4 --seed 42 \
  --output results/publication
```

See the [complete water-network tutorial](water-network-scheduling/README.md)
for the synthetic network, M1 backend audit, DDA/PDA contract, validation
limits, resolution study, measured optimization results and replay artifacts.

## 21. Truss topology and sizing: mechanisms are not large stresses

The [truss-sizing tutorial](truss-sizing/) puts a native linear-elastic 2-D
truss FEM inside a 171-coordinate mixed-variable objective. An exact-k decoder
selects 8–40 members from a 75-member ground structure, assigns one of twelve
CHS catalogue sections, and moves ten nodes without moving supports or load
points.

Connectivity and spectral reciprocal conditioning gate every load solve.
Disconnected or singular candidates retain typed constraint failures and no
fabricated stress or displacement. A hand-derived three-bar equilibrium
oracle, an independent virtual-work displacement, and a rigid support-
settlement invariant validate the implementation before optimization.

The equal-budget publication comparison reduces the explicit triangulated seed
from 4,190.377 kg to a feasible 1,789.319 kg with differential evolution.
Constrained MODE exposes intact mass/displacement trade-offs, but every
retained point loses a load path under at least one member removal. The
pre-registered depth/survival and utilization-spread/survival descriptors also
miss the coverage gate, so QD is recorded as a schema-compliant skip rather
than a misleading structural repertoire.

![Exact mixed decoding feeds a typed FEM contract before scalar and multi-objective search](truss-sizing/images/architecture.svg)

```bash
cd tutorials/truss-sizing
cargo run --release --locked -- \
  --mode all --preset publication --workers 0 --seed 42 \
  --output results/publication
```

See the [complete truss-sizing tutorial](truss-sizing/README.md) for the
equations, catalogue provenance, validation oracles, full-precision artifacts,
measured optimizer comparison, descriptor verdict, and engineering limits.

## 22. Network coverage: certificates before generic search

The [network-coverage tutorial](network-coverage/) uses a 4,000-variable
two-bin representation for weighted outreach or monitor placement. Ordinary
edges are stored directly; overlapping group relations use an exactly
equivalent weighted-pair count without materializing group cliques.

Its validation layer deliberately comes before fcmaes: maximal matching and
weighted primal-dual constructions publish separate lower bounds and verified
factor-two covers, while exact tiny `microlp` programs agree with brute force.
The throughput gate selects publication scale before optimizer quality is
known. DE retains but does not improve the certified classic-cover seeds.

For the extended cost/coverage problem, integer-aware MODE is compared with
every prefix of marginal-gain-per-cost greedy. The specialist frontier
dominates all finite MODE-generated points on the frozen monotone-submodular
model. Seed-origin labels prevent known greedy points from being reported as
optimizer discoveries. This negative result defines the useful boundary:
prefer the specialist here; use the continuous-box representation when
non-submodular simulations or coupled controls remove that structure.

## 23. Diffsol: why gradients are the better default

[Diffsol](https://github.com/martinjrobins/diffsol) is an MIT-licensed Rust
ODE/DAE solver with explicit and implicit integration, event/root detection,
resets, interpolation and dense output, quadrature, checkpointing, and forward
and adjoint sensitivity analysis. Equations can be supplied through Rust
traits/closures or the DiffSL DSL.

We deliberately do **not** add another fcmaes tutorial for Diffsol's standard
smooth parameter-fitting problems. Diffsol can calculate the gradients that
those problems need, so a gradient-based optimizer is the natural first
choice. The Diffsol book demonstrates this directly:

- [predator–prey parameter fitting](https://martinjrobins.github.io/diffsol/primer/population_dynamics_fitting.html)
  obtains gradients with forward sensitivities and uses L-BFGS;
- [spring–mass parameter fitting](https://martinjrobins.github.io/diffsol/primer/spring_mass_fitting.html)
  obtains gradients with an adjoint backward pass and uses L-BFGS;
- [weather prediction with a neural ODE](https://martinjrobins.github.io/diffsol/primer/weather_neural_ode.html)
  uses adjoint gradients and AdamW.

Using fcmaes for those smooth fits would discard valuable derivative
information and usually spend many more simulation evaluations. The right
lesson is not “apply gradient-free optimization to every Rust simulator”; it
is “match the optimizer to the mathematical structure of the problem.”

Diffsol could still support a worthwhile fcmaes application when the outer
decision problem is no longer smooth or purely continuous. Candidate topics
include:

- a fed-batch reactor with discrete feed-policy stages;
- pharmacological dosing with integer dose counts and event-triggered timing;
- hybrid control with resets and mode switches;
- energy-system operation under discrete commitment decisions;
- robust controller tuning that minimizes a worst case over uncertain plant
  models.

Events alone do not automatically rule out sensitivities. An fcmaes tutorial
would be justified when resets, discrete policies, solver failures, robust
maxima or other discontinuities make the end-to-end gradient unavailable or
misleading. Until such a formulation adds something distinct from the
repository's existing dynamic-control examples, the Diffsol book's
sensitivity-aware gradient workflows are the better tutorial.

MAP-Elites would change that conclusion only when diversity is itself the
deliverable—for example, an archive indexed by oscillation period and energy
use or by qualitatively different event-triggered policies. Smooth
parameter estimation with one best fit is still a gradient-based problem, even
when the simulator happens to be written in Rust.

![Diffsol optimizer selection based on sensitivity validity and the result the user needs](images/diffsol-selection.svg)

## 24. Automatic heuristic design for routing

A dispatcher needs new routes every day. Which parts of the search algorithm
are worth tuning once, offline? The [automatic heuristic design tutorial](automatic-heuristic-design/README.md)
treats a batch of fixed-fleet routing solves as one objective evaluation.
It compares native BiteOpt, DE, CMA-ES, a Gaussian process and random search
with archived AI-generated expressions, tunes the coefficients of one
expression and tests a MAP-Elites portfolio on fresh days. In the bundled
Quick run no tuned policy beat the original solver on new days, so the
tutorial keeps the baseline and shows how to reach that decision.

```bash
cd tutorials/automatic-heuristic-design
cargo run --locked --release -- run --profile smoke --threads 4 --out results/first
cargo run --locked --release -- verify --threads 4 --out results/first
```

## Additional structured workshops through Python

The [truss bounds workshop](truss-bounds/README.md) and [Thomson global/local workshop](thomson-refinement/README.md) complement the 23 standalone native application workspaces. They belong to the twenty-chapter structured series run by the [optimization-jobs driver](https://github.com/dietmarwo/optimization-jobs/blob/main/tutorials/structured/README.md), use the Python bindings of fcmaes-rust, LP-IP-craft and SQP-craft, and need LP-IP-craft and SQP-craft checkouts next to this repository. They are not Cargo tutorial workspaces. Python callback performance follows the existing library-selection guidance.

## CRN and CFD simulator applications

The [eight simulator lessons](https://github.com/dietmarwo/optimization-jobs/blob/main/tutorials/simulators/README.md) use native Python optimizers and existing command/scalar worker routes. [CRN C3](https://github.com/dietmarwo/CRN-craft/blob/main/tutorials/optimization/C3-oscillators.md) adds shared-scoring MODE/MAP-Elites searches, generator checks against the topology tutorial's local ReBop compatibility backend, and held-out grid-niche drift. These are separate simulator-owned lessons, not additional standalone Cargo tutorial workspaces.
