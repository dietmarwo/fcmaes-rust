# Changelog

All notable changes to this project are documented here. The project follows
[Semantic Versioning](https://semver.org/) during its pre-1.0 development
phase, with breaking changes called out explicitly.

## [Unreleased]

### Changed

- The optimization-jobs pin moves from `ded566f` to `f671922` (the head of
  optimization-jobs #53, after release 0.6.0), by way of `e9a1aae` (#96), in
  every manifest and lockfile: the workspace and the four tutorials with a job worker. The job
  crates become 0.6.0, and the lockfiles gain `base64`, `hmac` and `subtle`
  for the runner's upload state; no other package changes. On MCP
  2026-07-28 the `optimization-mcp` built here serves three skills, output
  schemas for three tools and `view_result`, its sixteenth general tool, and
  has an experimental file upload that is off by default. The worker SDK, the
  job envelope, the worker protocol and the result contract are unchanged.
  At `f671922` the guide behind `get_guide` names the releases of 11 and
  14 December 2026, this crate's 0.6.0 among them.
  `ai-context.md` and `docs/job-api/models.md` name the new revision.

## [0.6.0] - 2026-12-14

CMA-ES gains `hansen_reference`, a Rust port of Nikolaus Hansen's c-cmaes
that matches the original generation for generation. The Python package
supports CPython 3.14. New material: eight high-dimensional application
examples, the IEA Wind Task 37 example and the automatic heuristic design
tutorial. No entry below changes the result of a seeded run of 0.5.0. Two
changes can affect Rust code that compiled against 0.5.0: `CmaesParams` has
the new public field `hansen_reference`, so a struct literal without
`..Default::default()` must add it, and `CmaesParams::default()` holds
sentinels in `popsize` and `max_evaluations`. The licence expression of
both packages becomes `MIT AND Apache-2.0`.

### Added

- [Automatic heuristic design](tutorials/automatic-heuristic-design/README.md)
  uses native Rust optimizers to tune a fixed-fleet routing solver, replay
  archived AI designs and evaluate a MAP-Elites portfolio on separate days.

- Eight [high-dimensional application examples](examples/high_dimensional/README.md)
  (120 to 6,392 variables: CEC 2011 dispatch, MOPTA08, Earth–Mars transfers,
  CORT TG119, MuJoCo Ant and Humanoid) compare Rust BiteOpt, DE, CR-FM-NES
  and both CMA-ES modes with matched seeded retries through the Python
  ask/tell API. The dispatch cases need no downloads and are tested in CI
  against the CEC 2011 MATLAB functions. Results of three teams per setting:
  [benchmarks/high-dimensional](benchmarks/high-dimensional/README.md).
  [Choosing an optimizer](docs/choosing-an-optimizer.md) now recommends
  CR-FM-NES and CMA-ES with `hansen_reference=true` as the first candidates
  from about a hundred variables, with BiteOpt at `popsize=64` as a third
  baseline.
- CMA-ES accepts `hansen_reference: true` in Rust (`CmaesParams`) and
  `hansen_reference=True` in Python (`optimize_acma`, `ACMA`); the default
  `false` keeps active CMA-ES. The reference is a Rust port of Nikolaus
  Hansen's c-cmaes (revision `4450d3d`, Apache License 2.0, see
  `crates/fcmaes-core/NOTICE.cmaes`): positive covariance update, smooth box
  transform, its random stream, eigensolver, tie order and termination tests.
  Omitted, the population is `4 + floor(3 ln dim)` and the damping horizon
  `900 (dim + 3)^2` evaluations; an explicit `max_evaluations` caps the run
  without changing the damping. The basis is refreshed on the reference's
  generation rule only: c-cmaes also skips a due refresh while its
  eigendecompositions exceed 20% of the CPU time, which made equal seeds
  diverge on cheap objectives. With that gate off, seeded runs repeat and
  match unmodified c-cmaes generation for generation (249 configurations,
  [benchmarks/hansen-reference](benchmarks/hansen-reference/README.md)).
  `stop` uses the active codes (2 for NoEffect, 6 for the condition limit).
- `replay_digest bite-long` (example of `fcmaes-core`): 672 seeded direct
  and deep BiteOpt runs, long enough for SpherOpt and Nelder–Mead to stall
  and restart, with one digest line per run for comparing two checkouts.
- The IEA Wind Task 37 Case 4 example (`examples/wind_farm`): 81 turbines
  on the public Borssele lease, Python ask/tell, eight independent retries.
  Paired results of both modes and the raw retries are in
  `benchmarks/hansen-reference`.
- Wheels of `fcmaes-rust` for CPython 3.14 on Linux x86-64, Windows x64 and
  macOS (Intel and Apple Silicon). `requires-python` becomes `>=3.11,<3.15`;
  until now `pip` on Python 3.14 found no installable release.

### Changed

- The Python binding builds on PyO3 0.30 and rust-numpy 0.30 (from 0.23),
  which support Python 3.14. The source follows the renamed PyO3 API
  (`Python::attach`, `Python::detach`, `cast`); the Python API is unchanged.
- BiteOpt with an objective (`optimize`, `optimize_until`, `optimize_bite`,
  deep mode, the Python one-shot binding): the two secondary optimizers,
  SpherOpt and sequential Nelder–Mead, write into reused buffers instead of
  allocating per step, and SpherOpt keeps its rank weights per exponent and
  cycle length (at most 24 vectors). Seeded runs make the same calls and
  return the same results (1,152 runs replayed against `00110a32`). At
  dimension 6 a run allocates a fifth as often; SpherOpt alone is 1.26–1.59×
  and Nelder–Mead alone 1.07–1.83× faster, the whole optimizer 1.04–1.07× on
  a cheap objective. `ask`/`tell` does not use these optimizers. Delivered
  patch, an investigation of the upstream MiniBiteOpt companion on Aleksey
  Vaneev's test suites (not adopted) and the review:
  [benchmarks/biteopt-companions](benchmarks/biteopt-companions/README.md).
- `CmaesParams::default()` sets `popsize` to `CmaesParams::DEFAULT_POPULATION`
  and `max_evaluations` to `CmaesParams::DEFAULT_EVALUATIONS`. These sentinels
  select the default of the chosen strategy; active CMA-ES still resolves them
  to 31 and 100,000, so its runs are unchanged. Code that reads these two
  fields from `Default` now sees the sentinels. In Python, `optimize_acma` and
  `ACMA` default `popsize` and `max_evaluations` to `None` with the same
  meaning.
- `fcmaes-core` and the `fcmaes-rust` wheel declare `MIT AND Apache-2.0`
  because of the reference port.
- The optimization-jobs pin moves from `2bfa8e4` to `ded566f` (optimization-jobs main after #50) in every manifest and lockfile: the workspace and the four tutorials with a job worker; only the optimization-jobs entries change. Between the two revisions only the guide behind `get_guide` changed: it names fcmaes-core 0.5, lp-ip-craft 0.33 and sqp-craft 0.21. The job crates are still 0.5.0; the worker SDK, the job envelope, the worker protocol and the result contract are unchanged.
- `docs/repositories.md` names the releases of 27 November 2026 (fast-cma-es 2.3.0, fcmaes-rust 0.5.0, LP-IP-craft 0.33.0, SQP-craft 0.21.0) and the new pin; `ai-context.md` says 0.5.0 is published.
- `docs/repositories.md` is rewritten as a task-oriented overview of 22 repositories (reviewed 12 December 2026): it adds highs-rust and vrp-craft, opens with a "Where to start" table by task, and replaces the numbered sections and the embedded relationship diagram with tables of workflows and dependencies under "How they connect". The README, the documentation map and the learning paths say 22 repositories.
- `foundations/Cargo.lock` moves `serde_json` from 1.0.151 to 1.0.157, which clears RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659 in the dependency audit of the foundations suites. No other package changes.

## [0.5.0] - 2026-11-27

### Remaining optimizers

The second campaign of 27 November 2026 (19 tracks, 380 trials); review
and measurements in
[benchmarks/optimizer-kernels/REVIEW-remaining-optimizers.md](benchmarks/optimizer-kernels/REVIEW-remaining-optimizers.md).
Seeded runs of jSO, CR-FM-NES, PGPE, Dual Annealing, ArchiveDE, retry,
coordinated retry, weighted retry and the Diversifier make the same calls
and return the same results as before the change (1,758 runs replayed).

- **Fixed:** CR-FM-NES with an odd population panicked in `ask` with an
  index out of bounds. Odd values are now rounded up to keep both halves
  of the mirrored sample.
- **Changed:** a retry with one worker runs on the calling thread instead
  of a private one-thread pool. Rayon work started inside the retry
  closure, such as `parallel_batch` with `workers <= 0`, therefore runs on
  the caller's pool (the global pool from a plain thread) and no longer on
  one thread. Pass an explicit inner worker count to keep it serial. The
  delivery measured 1.6 to 1.7 times on retries of 2,048 cheap calls and
  no change on longer ones.
- **Changed:** weighted retry computes the default squared scalarization
  with a product and a square root. About one value in 800 differs from
  `powf` in the last bit, so a seeded weighted retry can in principle
  leave its earlier trajectory; none of 48 replayed runs did. Weighted
  retries of cheap objectives ran 1.7 to 2.6 times faster in the
  delivery's runs.
- CR-FM-NES and PGPE expose `optimize_batch_capped_until` for exact
  evaluation caps. The final partial population can improve the returned
  result without updating the search distribution. On a budget of whole
  populations the capped loop asks for the points of the ordinary one.
- `diversify_batch_capped` applies a final partial batch to the archive
  within an exact call cap. `advanced_retry_until` accepts a cooperative
  stop predicate for coordinated retries.
- `moretry_with_accounting` counts post-run evaluations separately.
  `moretry_observed` accepts the objective vector already observed at the
  returned point; a vector of the wrong width or with a non-finite value
  is rejected like a reevaluated one.
- jSO borrows pending rows during serial optimization and moves surviving
  rows when shrinking its population. ArchiveDE moves selected parent rows.
- CR-FM-NES moves its unsorted population into the snapshot and uses row
  references while ranking. PGPE prepares score terms once per mirrored
  pair. Dual Annealing reuses its decoded trial buffer.
- The Diversifier reuses decoded rows from the emitter's flat ask buffer
  across generations and restarts.
- Surrogate/2 avoids scoring an acquisition pool twice for fitted LogEI
  (1.26 to 1.36 times faster in the delivery's runs).

Faster kernels in BiteOpt, DE, MODE, MAP-Elites and active CMA-ES; the
front tools (`BordaIndex`, `GridIndex`, `ArchiveDe`, `ParetoArchiveND`) and
`Cmaes::ask_flat`; a fix for the best value DE reports. No public item of
0.4.0 changed its signature. Seeded runs give the results of 0.4.0 except
in three places, each described below: active CMA-ES with the automatic
`update_gap` at dimension 64 to about 160 (and `tell_x` from dimension 64),
serial and delayed DE on objectives that return non-finite values, and the
best value DE reports.

### Added

- `Cmaes::ask_flat` exposes a borrowed decoded candidate batch in Rust. Python
  `ACMA.ask()` builds its owned NumPy array directly from that contiguous batch.

- Exact Borda and grid box indexes (`BordaIndex`, `GridIndex`),
  archive-gated differential evolution (`ArchiveDe`) and a
  duplicate-preserving N-dimensional Pareto archive (`ParetoArchiveND`) in
  `fcmaes-core`, ported from Aleksey Vaneev's C++ (`NOTICE.fronts`). Python
  exposes these, the incremental `ParetoArchive2D` and `igd(front, reference)`.
  Ties keep row order, so the indexes return the same IDs in the same order
  as fast-cma-es's C++ versions, and `ArchiveDE` with the same seed performs
  the same run. See the [Rust and Python examples](crates/fcmaes-core/FRONT_TOOLS.md).

### Changed

- Faster kernels in BiteOpt, DE, MODE and MAP-Elites with the same seeded
  runs (#83; 25 of 80 screened changes). BiteOpt inserts into its sorted
  population with one slice rotation and reuses candidate rows across
  batches. DE moves accepted rows instead of copying them, and delayed DE
  keeps its ordered window in a ring. MODE ranks one- and two-objective
  populations exactly without the pairwise comparison and reuses its
  survivor buffers. MAP-Elites repairs its fitness order from the changed
  niches, indexes grids arithmetically, shares CVT geometry between archive
  clones and searches 2D CVT archives of 256 or more niches with an exact
  tree. Measured on the pinned probe, single thread: BiteOpt 1.3 to 1.5 times
  faster at dimension 32 and 96; MODE 1.7 times at population 32 and 4.4 to
  5.9 times at 256; MAP-Elites 4.8 times on a 4,096-cell grid and 4.1 times
  on a 1,024-center CVT archive; DE ask/tell 1.1 times. In 1,186 seeded runs
  of BiteOpt, MODE and MAP-Elites every evaluated point and result equals
  that of 0.4.0. See the
  [review](benchmarks/optimizer-kernels/REVIEW.md).
- Active CMA-ES at dimension 64 or higher with the automatic `update_gap`
  reuses the eigenbasis of the preceding generation once (#83; 6 of 30
  screened changes). It also initializes the identity covariance directly
  and moves sampled batches into the update. On 100-dimensional sphere and
  ellipsoid the serial throughput rose 1.75 to 1.8 times. To a target of 1e-8
  at dimension 64 to 128 the number of evaluations stayed within 2% and the
  wall time fell 1.6 to 1.8 times. Seeded runs change in that range (up to
  about dimension 160 with the default population; from 180 the refresh was
  already sparse and nothing changes). Below dimension 64, and with an
  explicit gap, `optimize`, `ask` and `tell` give the runs of 0.4.0.
  `tell_x` at dimension 64 or higher computes the standard coordinates from
  the stored basis and scales, with a checked fallback to the inverse; its
  seeded runs change there with any gap.
- Serial and delayed DE treat a NaN or infinite objective value as a failed
  trial, as `De::tell` already did: it is not stored in the population.
  Before, both stored it as 1e99, which a slot without a result accepted, and
  the serial driver then spent a temporal-locality evaluation on it. Seeded
  runs of `De::optimize` and `De::optimize_delayed` on objectives that return
  non-finite values differ from 0.4.0. On finite objectives the evaluated
  points are unchanged.

- The existing incremental 2D hypervolume archive uses short sorted pages.
  The batch 2D hypervolume and Pareto filters share skyline logic, and GD and
  IGD share exact nearest-neighbor search selected by dimension and input size.

- optimization-jobs pin `2bfa8e4` (the merge of the optimization-jobs 0.5.0
  release; the job crates are 0.5.0) in every manifest and lockfile,
  including the four tutorials with a job worker; the lockfiles change only
  in the two optimization-jobs entries. The guide behind `get_guide` names
  this repository's 0.4.0 release, fcmaes 2.2.0 and CFD-craft's
  wind-direction model; the worker SDK, the job envelope, the worker
  protocol and the result contract are unchanged. The GTOC1 route search
  requires `optimization-job-api` 0.5. `docs/repositories.md` records
  optimization-jobs 0.5.0.

## [0.4.0] - 2026-11-20

New in `fcmaes-core`: jSO, the CR-FM-NES → BiteOpt sequence and the CMA-ES
option `repair_z`; in the job worker the `fcmaes.retry/1` kinds `jso` and
`crfmnes_bite`, `repair_z` for `cmaes`, a stop within the population in
progress, and the experimental profile `fcmaes.surrogate/2`. Seeded runs
of the existing optimizers give the results of 0.3.0, except where an entry
under Fixed says otherwise.

### Fixed

- DE reports the best finite value it observed, in every driver. When an
  improvement replaced the slot that already held the population best, the
  new value was compared with itself and the reported best stayed behind:
  a constant objective of 7 reported `f64::MAX` and never met a stop target
  of 8, and one Cassini1 run reported 15.67816042 after its callback had
  seen 15.67816013. In the review's 432 seeded runs on finite objectives
  the reported best improved in 24 and never got worse.

- `fcmaes.retry/1` jobs with jSO, CMA-ES (also with `ipop`/`bipop`
  restarts), CR-FM-NES or PGPE kept evaluating the rest of the population
  in progress after a cancel or the wall deadline: with one thread up to
  `population-1` further evaluations started after the stop (jSO: its whole
  generation, 262 at dimension 15), with several threads up to
  `population-threads`. With a plain model sleeping 0.25 s per evaluation,
  CMA-ES on one thread returned 2.8 s after a 5 s deadline, jSO 61 s. The
  worker's objective now evaluates nothing once the job has stopped: the
  candidates of an asked population or batch that have not started are
  skipped (not counted as evaluations), evaluations in flight finish, and
  the best evaluated point is returned as before. A plain model now
  overshoots the deadline by at most its longest single evaluation. Runs
  that are not stopped are unchanged bit for bit.
- Active CMA-ES: when a step norm of the worst samples was zero or not
  finite, the negative (active) covariance update divided by it and put NaN
  into the covariance; every stop test then compared NaN and the run ended
  after that generation as a small-step stop (code 2). In 0.3.0 this needs
  a point told with `tell_x` that equals the mean among the worst samples;
  with `repair_z: true` (see Added) it happens whenever a sample is moved
  onto the bound at the mean, whose `z` is then zero: one variable on
  [0, 1] started at the lower bound stopped after 31 evaluations. Such a generation now
  makes no negative update, and the run continues. Results with finite
  nonzero norms are unchanged bit for bit; the same guard applies to
  `tell`, `tell_x` and `optimize`.
- `Cmaes::tell_x` after an `ask` updated from the asked samples instead of
  the supplied points, because the flag that selects the supplied points
  was set after the update had run. It is now set first.
- The ask/tell `tell` of DE (`De::tell`), active CMA-ES (`Cmaes::tell`,
  `Cmaes::tell_x`), CR-FM-NES (`Crfmnes::tell_pop`) and PGPE
  (`Pgpe::tell_pop`) did not check the batch length. Depending on the
  optimizer, a short batch was accepted as a partial update or panicked with
  an index error, a long one panicked with an index error (PGPE silently
  ignored the extra values), and a `tell` without a pending `ask` was applied
  to a stale or empty batch. All of these are now rejected without changing the
  optimizer: `tell`/`tell_pop` panic with a clear message, and the new
  `De::try_tell`, `Cmaes::try_tell`, `Cmaes::try_tell_x`,
  `Crfmnes::try_tell_pop` and `Pgpe::try_tell_pop` return the error, as MODE
  and jSO already did. `tell_x` also rejects points that are not one
  `dim`-wide point per value; it still needs no pending `ask`. In Python,
  `tell` of `DE`, `ACMA`, `CRFMNES` and `PGPE` and `ACMA.tell_x` raise
  `ValueError`, as the type stub documented, instead of accepting the batch
  or raising `PanicException`. A second `ask` before `tell` still replaces
  the pending batch. Correct ask/tell sequences evaluate the same points and
  give the same results as before.
- `optimize_da` keeps to `max_evaluations`, as documented. Its local search
  evaluated the finite-difference gradient (`2 * dim + 1` calls) and the first
  line-search step without a budget check, and could start a second local
  search after the first had spent the budget; with 39 variables and a budget
  of 100 a run made 159 calls. A gradient or line search that no longer fits
  now ends the run with the best point evaluated, and `DaResult::evaluations`
  is the true call count. Every point evaluated within the budget is the same
  as before, so runs that stayed within it are unchanged.
- `describe`'s `cancellation` entry for `fcmaes.retry/1` and the job
  tutorial state the stop behavior of 0.3.0: active retries stop between
  evaluations, batches or generations. Both still said that retries stop
  only between retries.
- The X3 (truss bounds) and X4 (Thomson refinement) tutorial records gain the four report fields of sqp-craft 0.20.0 (`elastic_mode`, `initial_curvature_scale`, `qp_solver`, `step_limited_iterations`), which optimization-jobs' structured-tutorial check now installs. A local run of both presets matched every recorded value within 1e-6; no recorded value changes.

### Changed

- Breaking for direct users of fcmaes-core: `CmaesParams` gains the public
  field `repair_z`, so struct literals must set it (or end with
  `..CmaesParams::default()`). The ask/tell `tell` of `De`, `Cmaes`,
  `Crfmnes` (`tell_pop`) and `Pgpe` (`tell_pop`) and `Cmaes::tell_x` panic
  on a batch of the wrong length or without a pending `ask` (`tell_x`
  excepted), where they used to accept it; the new `try_` variants return
  the error. In Python the same calls raise `ValueError` (see Fixed).
- The separately locked benchmarks, foundations and tutorials record the
  workspace crates at 0.4.0, and foundations requires `fcmaes-core` =0.4.0.
  The tutorials that use `fcmaes-core` =0.1.3 from crates.io keep it.
- optimization-jobs pin `41d5f00` (main after the 0.4.1 release; the job
  crates are still 0.4.1) in every manifest and lockfile, including the four
  tutorials with a job worker. It adds an optional progress file to command
  jobs (`jobs progress`), which experiment-craft uses to prune adaptive
  trials, and guide entries; the job envelope, the worker protocol and the
  result contract are unchanged.
- `docs/repositories.md` covers 20 repositories: BO-craft (Bayesian
  optimization proposals for experiment-craft campaigns) as entry 7, with a
  "Where to start" row, and inlet-craft (aerosol inlet and sampling-line
  design) as entry 20 under Applications. The later entries are renumbered,
  so their anchors change (for example `#9-crn-craft` is now
  `#10-crn-craft`). Both are in the relationship diagram
  (`docs/images/repositories.dot`, SVG regenerated with Graphviz 2.43.0);
  the README, the documentation map and the learning paths count 20.
- `docs/repositories.md` names the versions on PyPI, crates.io and the
  repositories' tags on 20 November 2026 and the two releases prepared that
  day: fast-cma-es 2.2.0 (was 2.1.0), `fcmaes-core` 0.4.0 (was 0.2.1),
  LP-IP-craft 0.30.0 (was 0.29.0), SQP-craft 0.20.0 (was 0.17.0),
  optimization-jobs 0.4.1 and its pinned `41d5f00` (was 0.4.0), CRN-craft
  0.8.0 (was 0.5.0), CFD-craft 0.2.0 with its city-block and mobile
  features (was 0.1.0, "research prototype" kept) and pykep-core-rust 0.1.6
  (was 0.1.5). The other entries were current.

### Added

- `gtop-advexamples --jso-cma`: coordinated retry runs jSO→CMA instead of
  DE→CMA in every retry (default off).
- Coordinated-retry benchmark of jSO→CMA against DE→CMA
  (`benchmarks/coordinated-jso-cma`, protocol declared before the runs): on
  the eight GTOP problems, 300 retries and 20 seeds per arm, jSO→CMA is
  significantly better on no problem and significantly worse on Sagas and
  Messenger full. Coordinated retry keeps DE→CMA; the algorithm portfolio
  records the table.
- `CmaesParams::repair_z` (default `false`) selects how active CMA-ES
  updates from a sample that it moved into the bounds: `false` uses the `z`
  of the unmoved sample, the update of 0.3.0, whose results the default
  reproduces bit for bit (checked on coordinated retry for Cassini1 and
  Messenger, single worker); `true` uses the `z` of the evaluated point, so
  the evolution paths and the covariance follow the same points as the
  mean. It matters only when samples reach the bounds. In 2,400 matched
  pairs on 12 application objectives at about 63,000 evaluations per run,
  `false` won more often for standalone bounded CMA-ES (222 wins against
  149, 13 ties), as the second stage of DE→CMA (217/62) and jSO→CMA
  (205/75), at exactly equal work (166/49) and in coordinated DE→CMA retry
  (74/43); at a quarter of that budget coordinated retry had leaned toward
  `true` (72/58). On a 171-variable truss jSO→CMA reaches a median of 394.5
  with `false` against 420.4 at four million evaluations. `true` is clearly
  better where samples
  keep being clipped and the step size grows: the 118-variable neural
  controller of `tutorials/neural-controller-policy-search` reaches a
  median loss of 0.137 against 1.13. Try `true` when runs stop early with
  `stop_tol_upx`, when optima lie on or outside the bounds, or when samples
  are clipped throughout the run. The code is marked `REPAIR-Z` in
  `crates/fcmaes-core/src/cmaes.rs`. Python: keyword `repair_z=False` of
  `optimize_acma` and `ACMA`. Examples: `--repair-z` sets it to `true` for
  every CMA-ES that `gtop-examples` and `gtop-advexamples` build (the
  CMA-ES stage of DE→CMA and jSO→CMA, basic and advanced retry), and for
  the CMA-ES stage of `benchmark-gtop` and of `benchmark-biteopt-gtop`
  with `--algo de_cma` or `jso_cma`; `--no-repair-z` states the default.
- `fcmaes.retry/1` accepts `optimizer.parameters.repair_z` (boolean,
  default `false`) for `optimizer.kind: "cmaes"`, with and without
  `restarts`: `CmaesParams::repair_z` of every CMA-ES run of the retry. The
  other kinds reject it, in the worker and in the payload schema of
  `describe`, which lists it with its default. The resolved payload carries
  it only when `true`, so payloads without it resolve, and hash, as
  before. `retry::EsSettings` gains the field `repair_z`
  (`EsSettings::cmaes` sets it to `false`).
- jSO in `fcmaes-core` (`Jso`, `JsoParams`, `JsoResult`; Brest, Maučec and
  Bošković, CEC 2017): adaptive differential evolution with linear
  population size reduction, with `optimize`, `optimize_until`,
  `optimize_parallel` and ask/tell. Its evaluation budget is a hard limit. It
  is the implementation benchmarked in `benchmarks/candidate-optimizers`; a
  test there checks that both evaluate the same points bit for bit. Python:
  `optimize_jso` and the ask/tell class `JSO`.
- `fcmaes.retry/1` accepts `optimizer.kind: "jso"`: jSO retries with a hard
  limit (`evaluation_limit_mode: hard`; a retry spends exactly
  `evaluations_per_retry` unless stopped), the published initial population
  `round(25 · ln(D) · √D)` (at least 4) as the default `population`, and each
  generation evaluated on `inner_threads` threads with results that do not
  depend on their number. jSO rejects `guess`, `sigma`, `batch`, `restarts`,
  `max_population` and the PGPE learning rates, in the worker and in the
  payload schema of `describe`; it stops between generations on a cancel or
  deadline. Results add `details.stop_code` and `details.generations`. The
  profile stays `fcmaes.retry/1`: payloads of the other kinds validate and
  run as before. jSO is meant as a first stage before CMA-ES and lost most
  benchmark cells alone; the worker has no jSO→CMA sequence. The job
  tutorial runs `rosenbrock-jso.json`.
- jSO→CMA sequence in the examples: `jso_cma_run` and `run_jso_cma` in
  `examples/src/runner.rs`, with the budget split, step sizes and seeds of
  `de_cma_run`, and `--algo jso_cma` in `benchmark-biteopt-gtop`.
- `fcmaes.retry/1` accepts `optimizer.kind: "crfmnes_bite"`: the
  CR-FM-NES → DeepBiteOpt sequence with a hard limit (each retry spends
  exactly `evaluations_per_retry` unless stopped) and `inner_threads=1`.
  New parameters `crfmnes_share` (default 0.3) and `bite_depth` (default 4)
  apply to it alone; `population` defaults to 500, `sigma` is in the
  normalized box like that of the other kinds and is drawn per retry when
  absent, and a `guess` starts CR-FM-NES. A cancel or deadline stops it
  between evaluations. The worker and the payload schema of `describe`
  reject the other kinds' parameters for it, and `crfmnes_share` and
  `bite_depth` for every other kind. Payloads of the other kinds validate
  and run as before. The job tutorial runs `cassini1-crfmnes-bite.json`.
- `fcmaes_core::crfmnes_bite_until`: the CR-FM-NES → BiteOpt sequence on
  explicit bounds, guess, seed and budget, with a stop predicate checked
  before every evaluation. `crfmnes_bite` calls it with its `RetryContext`.
- Opt-in CR-FM-NES → DeepBiteOpt sequence in `fcmaes-core` through
  `crfmnes_bite` and `CrfmnesBiteParams`. It retains the best evaluated
  point across both stages within one hard retry budget. CR-FM-NES runs in
  normalized coordinates, so `sigma` is a fraction of each variable's range.
  Select it in `benchmark-biteopt-gtop` with `--algo crfmnes_bite`; its
  `--crfmnes-bite-*` options require that algorithm.
- Candidate-optimizer benchmark (`benchmarks/candidate-optimizers`): L-SHADE,
  jSO, L-SRTDE, BIPOP-aCMA-ES, AMaLGaM-IDEA and the jSO→CMA and L-SRTDE→CMA
  sequences against the core optimizers on 13 real-world problems in two
  predeclared rounds. Only jSO, as a first stage before CMA-ES, is added to
  core ([decision](benchmarks/candidate-optimizers/DECISION.md),
  [the algorithm portfolio](docs/algorithm-portfolio.md)).
- Candidate-optimizer benchmark, round 3: a screening of CatCMA with Margin
  (mixed continuous, integer and categorical variables) through its reference
  implementation, on six mixed problems of the repository and three
  categorical problems from the literature. The outcome is *watch*: it is not
  implemented in core. A convergence test with budgets up to 200,000
  evaluations found it superior on none of three problems.
- The algorithm portfolio records an eight-worker deadline benchmark against
  Minion, libcmaes and NOMAD. No decision changes; ARRDE on structural sizing
  and the BIPOP settings of the job worker are open follow-ups
  ([the algorithm portfolio](docs/algorithm-portfolio.md)).
- The algorithm portfolio has a section on CMA-ES and the bounds: the two
  studies behind the default of `repair_z`, and a declared test of clip,
  repair and a bound transformation on four problems. The transformation is
  not merged; its records are on the branch
  `experiment/cmaes-bound-transform`. The page also records that an age
  limit for the jSO stage of jSO→CMA was examined and not adopted.
- Round 4 of the candidate benchmark tests ARRDE (Minion 2.0.1) against all
  core optimizers on the truss at one and four million evaluations. It is
  not accepted: it beats BiteOpt and does not beat jSO→CMA
  ([DECISION.md](benchmarks/candidate-optimizers/DECISION.md)).
- The algorithm portfolio lists GOMEA (LT-GOMEA, permutation GOMEA,
  RV-GOMEA) and other linkage-learning EAs as surveyed and not benchmarked,
  with the reasons and sources
  ([the algorithm portfolio](docs/algorithm-portfolio.md#surveyed-and-not-benchmarked)).
- Experimental, opt-in surrogate `/2`: `fcmaes_surrogate::advanced` and the job profile `fcmaes.surrogate/2` ([guide](docs/surrogate/ADVANCED.md)). Over `/1` it adds:
  - an archive of up to 10,000 observations, of which a GP trains on at most 240 (the incumbent, its neighbours and maximin coverage);
  - asynchronous callbacks with one background proposal;
  - factor reuse with numerical diagnostics;
  - region restarts;
  - approximate correlated Thompson sampling;
  - a Sobol candidate design;
  - a timing-based governor;
  - a budgeted BiteOpt handoff;
  - the formats `fcmaes.surrogate.events/2` and `fcmaes.surrogate.observations/2`, with `advanced::replay`.

  `/1` and its defaults are unchanged and remain the recommendation: `/2` did not pass the default-promotion gate. On 30 held-out seeds its LogEI policy loses precision on sphere (paired geometric loss ratio 3.5, 95% interval 2.1–6.0) and is not shown noninferior on Styblinski–Tang (1.06, 0.87–1.31). The raw panels and their recomputation are in [`docs/surrogate/advanced-evidence`](docs/surrogate/advanced-evidence/README.md). The worker lists `/2` for every scalar model, marked experimental.
- Surrogate `/2`: budget-aware BiteOpt handoff.
  - `handoff_fraction` sets the handoff point as a share of the budget.
  - `handoff_min_populations` (default 3, 0 = always) requires that many BiteOpt populations of 9 + 3d calls to remain. Otherwise the GP keeps the budget, and a `handoff_skipped` event and the result details record the plan. `replay` checks the plan.
  - A handoff that leaves BiteOpt less than its first population can only lose; this is what made the handoff arm of the 48-call panels poor.
  - The panel gains a BiteOpt-only arm, `handoff-25`/`-50`/`-75` arms, and `--budget`, `--variants`, `--problems` and `--seed-count` options.
  - A predeclared development panel (seeds 0–9, 160 and 480 calls) chose a 25% handoff. On held-out seeds 401–430 it beat the GP alone on sphere and Styblinski–Tang and tied on the oscillator, but was not shown better than BiteOpt alone on Styblinski–Tang, the declared target. The handoff stays opt-in ([measurements](docs/surrogate/advanced-evidence/handoff/README.md)).
  - Traces recorded before this change that contain a handoff replay with their recorded source.
- Review fixes to the delivered `/2`, before its first release:
  - Its LogEI policy now uses the original method's trust region. The side length only ever grew, and refinement always covered the whole box. This had cost a factor of 231 on sphere.
  - Observations are processed in ID order, so synchronous decisions no longer depend on which callback of a batch finished first.
  - A `parameters.concurrent` or `parameters.evaluation_threads` that differs from the top-level field is refused instead of overwritten.
  - The rejection messages give `/2`'s limits.
  - The bundled SciPy notice is reduced to SciPy's own BSD license, with the Joe–Kuo notice for the Sobol direction numbers added.
  - CI runs the `/2` tutorial and recomputes the recorded panel summaries.

## [0.3.0] - 2026-11-16

### Changed

- Breaking for direct users of fcmaes-core: `BiteResult` and `DeResult` gain a public `stopped` field, so struct literals must set it; the job worker's `es_retry_until` predicate must be `Sync`. Cancelled or timed-out retry jobs now report the work actually done and an unrechecked (`claimed`) best point instead of running to their evaluation budget. A retry that spent its whole budget before the stop keeps `evaluation_limit`.

- `docs/repositories.md`: SQP-craft's experimental structured mode (partitioned BFGS with sparse Clarabel QPs, from 0.18.0) in the "Where to start" table and its section.
- `docs/repositories.md`: CRN-craft 0.5.0 (paths and event columns as xarray arrays), and population-epidemiology's dependency on the `crn-craft` crate instead of a vendored core, also in the relationship diagram (`docs/images/repositories.dot`, SVG regenerated with Graphviz 2.43.0).
- Upgraded the GTOC1 and GTOC1 route-search tutorials from `pykep-core` 0.1.4 to 0.1.5. Their tests pass, and the stored GTOC1 solution evaluates to the same score, mismatch and DOP853 validation. Route search takes the pykep-core and fcmaes-core versions in its cache identity from constants that a new test checks against the `Cargo.toml` pins; fcmaes-core stays at the registry pin 0.1.3.

- The README points to [experiment-craft](https://github.com/dietmarwo/experiment-craft),
  which runs reproducible campaigns of `fcmaes-job-worker` jobs and rebuilds and
  tests this repository at a pinned revision.
- optimization-jobs pin `78970a2` (tag `v0.4.1`; the job crates are 0.4.1) in
  every manifest and lockfile, including the four tutorials with a job
  worker. That release documents every public item and updates the guide
  that `get_guide` serves; the CLI, the MCP tools, the job envelope, the
  worker protocol and the result contract are unchanged.
- optimization-jobs pin `12f9d57` (its 0.4.0 release plus documentation-only
  changes: doc comments on every public item, a simulator section in the
  guide that `get_guide` serves and corrections to the guide and job API
  docs, so the job crates are 0.4.0) in every manifest and lockfile, including the four tutorials with a
  job worker. The runner gains `node capabilities`, `jobs execution JOB_ID`
  (an execution record of how each job's worker process ended), opt-in trusted
  command jobs with verified binary file transfer, and explicitly placed jobs
  on SSH nodes with persisted dispatch and reconciliation, all through the
  CLI. Envelope, result contract, worker protocol and solver behavior are
  unchanged.
- `ai-context.md` records 0.2.1 as published on crates.io and PyPI
  (23 October 2026), after installing it from both registries.
- Clippy 1.88, the minimum supported Rust, is clean on the workspace too:
  the L-BFGS two-loop updates of Dual Annealing iterate with `zip`, and
  three format strings inline their arguments. Results and output are
  unchanged.

### Fixed

- Running retries of plain models now stop on cancel/deadline between evaluations for serial BiteOpt/DE and between batches/populations for their parallel and ES variants. Stopped tasks preserve exact evaluation counts and skip the best-point recheck, retaining claimed evidence. Simulation checkpoint cancellation and its work accounting remain supported.

- Documentation errors found in a review of the Markdown files:
  - `benchmarks/optimizer-comparison/prepare_external.sh` copied `examples/src/gtop.rs`, which no longer exists; it copies `crates/fcmaes-gtop/src/lib.rs`, and the benchmark README, `docs/development.md` and the external harness's doc comment name that file; the benchmark's `SHA256SUMS` lists the changed files' new checksums.
  - `ai-context.md` lists all fifteen MCP tools, and its surrogate summary, like `benchmarks/surrogate-comparison/README.md`, says which method leads at half budget on each problem (fcmaes on Branin, noiseless BoTorch and Optuna's GP sampler on the oscillator, Optuna's GP sampler on Hartmann-3).
  - `tutorials/README.md` quotes the stored GTOC1 solution's score, mismatch and margins from its recorded files.
  - `docs/python-bindings.md` lists the keys of the retry result dicts; `docs/repositories.md` lists the released CRN-craft crate version; `tutorials/truss-bounds/README.md` names the replay example at its path.
- Figures and text in the tutorials that disagreed, from a review of every figure in the book:
  - Truss sizing, sindr circuit design: one value on a linear axis hid the rest. The truss panel annotates the infeasible arm's +4e5 thousand kg penalty instead of drawing it to scale. The sindr replay errors (1e-4 % to 0.3 %) use a log axis.
  - Energy hub QD archive, CFD verification: the legends no longer cover data (row 9 of the archive, the baseline held-out line).
  - Workspace architecture diagram: the dependency note no longer covers the tutorials → fcmaes-core edge, and no box title overflows its box.
  - Energy-hub budget wall times, water-network parallel throughput (6.7×, not 6.1×) and ML-tuning worker scaling now match their recorded run files.
  - ML-tuning smoke MODE, NeXosim validation archive and dispersion convergence: the captions now say what those figures show.
- The banner `docs/images/fcmaes-rust.png` (README and documentation site) had a black patch right of the title. The patch is filled with the surrounding background; the rest of the image is unchanged.
- [Energy-hub bilevel sizing](tutorials/energy-hub-bilevel/README.md): the dispatch figure's caption no longer says that battery state interacts with the dispatch. The selected DE design has no battery, so that panel stays at zero; the caption now says so.
- Math on the documentation site rendered as raw TeX: mdBook had no MathJax and its Markdown parser removed backslashes (`\|` became `|`). `book/book.toml` enables MathJax, and `scripts/build_book.py` rewrites `$…$`, `$$…$$`, `\(…\)` and `\[…\]` in the staged sources only, outside code, so the canonical Markdown still renders on GitHub. This affects 10 pages (including X4, the validated-numerics theorem and search pages, Buckingham–Pi, oscillator topology search, optical lens design and GTOC1).
- [Thomson refinement](tutorials/thomson-refinement/README.md) (X4): the figures plot the energy gap on a log scale with the first-order status and actual pair work. The old linear bars hid the agreement of SQP and hybrid in smoke and the study hybrid's different local minimum (+4.7e−3). The figures are re-rendered from the unchanged recorded summaries. The page shows both figures and a table of the recorded results, and explains why curvature is classified at the hybrid point in study.
- Nine tutorials that build `fcmaes-core` from the checkout still recorded it
  as 0.1.4 in their lockfiles, so `cargo build --locked` failed there; they
  record 0.2.1 now, as do rapier-trebuchet and nexosim-production-line.

### Added

- Cooperative `optimize_until` / `optimize_batch_until` / `optimize_delayed_until` methods for BiteOpt, deep BiteOpt, DE and the ES population loops, plus `retry_until` to stop claiming new runs. Existing methods delegate with a predicate that never fires, preserving ordinary seeded results. BiteOpt/DE results expose `stopped`.
- Real CLI cancellation/deadline regression using the plain sleeping `stop_worker` example; updated runner regressions assert exact partial work instead of full nominal retry budgets.

- [Learning paths](docs/learning-paths.md) for Python users, Rust users and agent builders, linked from the repository overview and the book: five stages per track, each with a runnable checkpoint, ending in a capstone that continuous integration runs. `scripts/check_learning_paths.py` checks the page's links, anchors and default-branch URLs and rejects moved-page stubs; it reads this repository from the working tree and the other repositories from their default branches, on pull requests and weekly.

- `docs/repositories.md`: an overview of the 18 related repositories (optimizers, job layer, split-brain research loops, simulators, astrodynamics, domain evaluators and budel-craft), what each does and how they depend on each other, with a Graphviz diagram in `docs/images/repositories.svg` and its source. The README, the documentation map and the book link to it.

- A bounded `crn_reference` example (contributed by Astra) in the existing oscillator-topology-search workspace for the [CRN C3 companion](https://github.com/dietmarwo/CRN-craft/blob/main/tutorials/optimization/C3-oscillators.md), using the documented local ReBop compatibility backend; linked the simulator tutorial series. The request carries the initial state and unknown fields are rejected.
- Two Python workshops of the structured-tutorial series, with recorded smoke and study results: [truss bounds](tutorials/truss-bounds/README.md) (X3: plastic-design LP bounds with `safe_dual_bound`, continuous SQP sizing, catalogue rounding) and [Thomson refinement](tutorials/thomson-refinement/README.md) (X4: SQP multistart, BiteOpt and a global-then-local split, with a tangent-space curvature verdict). They reuse support code from LP-IP-craft and SQP-craft checkouts next to this one (or `STRUCTURED_SOURCES`). The truss tutorial gains `examples/structured_replay.rs`, which checks a catalogue design with the original FEM and constraint contract and refuses designs the decoder could not produce; the truss tutorial's own code and results are unchanged. Both workshops are in the book.

- An [all-arm certificate audit](tutorials/validated-numerics/AUDIT.md) for the
  bounded search: fresh verification/replay for every final candidate, retained
  failures and censored final-candidate timing, hash-bound strict acceptance,
  and a three-command campaign using the existing runtime. No verifier, core,
  shared API or published package changes.

- A [bounded proof-parameter search application](tutorials/validated-numerics/SEARCH.md)
  with a persistent Julia evaluation lane, reference/grid/random/local/CMA-ES/BiteOpt
  comparisons, a frozen protocol, complete evaluation accounting, cancellation
  and deadline cleanup, and search → verification → replay command campaigns.
  It reuses the reference verifier and preserves the existing certificates.

- A [validated-numerics reference verifier](tutorials/validated-numerics/) with a
  pinned Julia environment, scalar and Cahn–Hilliard certificates, independent
  replay, corruption regressions and existing command-job campaigns. It prepares
  proof-parameter search; no optimizer, core or SDK code changes.

- A [fluid dynamics prompt workshop](tutorials/cfd-room-ventilation/agentic/README.md) over the existing room-ventilation CLI, with fixed-budget MODE/MAP-Elites runs, held-out and grid/setup checks, artifact auditing and a CI pilot. No numerical code or dependency pin changes.

- The [prompt-driven surrogate tutorial](https://github.com/dietmarwo/optimization-jobs/tree/main/tutorials/agentic/surrogate) reuses the
  existing `fcmaes.surrogate/1` worker: Branin observation reuse and an
  oscillator calibration against a BiteOpt baseline, with checked examples and
  follow-ups. No numerical code or dependency pin changes.

- [Prompt-driven application tutorials](https://github.com/dietmarwo/optimization-jobs/tree/main/tutorials/agentic)
  reuse the native models through
  [optional tutorial workers](docs/job-api/application-tutorials.md).
  - `rapier-trebuchet`, `nexosim-production-line`, `energy-hub-bilevel` and
    `gtoc1-route-search` gain an off-by-default `job-worker` feature with an
    application worker binary, 11 registered models and parity tests; the
    default build is the original CLI.
  - `gtoc1-route-card` derives route bounds and a neutral schedule for a body
    order, and `evaluate_holdout_aggregate` scores a frozen energy design on
    the holdout scenarios with the training formulas.
  - CI runs clippy and the tests of these four tutorials with the feature too,
    and the guide is in the documentation book.

## [0.2.1] - 2026-10-23

A patch release of the published packages. `fcmaes-core` gains the Dual
Annealing fix and corrected budget documentation; the `fcmaes-rust` wheel
gains the binding fixes below. Results of valid calls are unchanged: lists
and tuples now give the same results as the equivalent NumPy arrays. The
calls that change are those that 0.2.0 rejected or that panicked.

### Fixed

- Python binding (`fcmaes-rust`): array arguments accept lists, tuples and
  NumPy arrays of other dtypes, as the type stub has promised since its first
  release (`Sequence[float] | NDArray`, `Sequence[bool] | NDArray[np.bool_]`
  for `ints`). 0.2.0 accepted only exact-dtype NumPy arrays and raised
  `TypeError` for a list. Matrix arguments accept nested lists.
- Python binding: invalid bounds, guesses, sigmas and integer masks raise
  `ValueError` in `optimize_de`/`DE`, `optimize_acma`/`ACMA`,
  `optimize_crfmnes`/`CRFMNES`, `optimize_pgpe`/`PGPE` and `optimize_da`, as
  their docstrings state; 0.2.0 raised pyo3's `PanicException` for most of
  them (for example an `ints` mask shorter than the dimension, or unequal
  bounds). Empty bounds still select an unbounded search where the optimizer
  supports one.
- `fcmaes-core` Dual Annealing: an objective whose start values are all at or
  above `1e16` (a large penalty, `inf`, NaN) no longer panics on a bounded
  problem; the run reports `stop == -1` with the best point evaluated. The
  start-point attempts now count against `max_evaluations` (previously up to
  1,000 extra calls).
- Documentation of evaluation budgets: `max_evaluations` is a threshold that
  DE's serial `optimize` checks before each generation (up to
  `2 * popsize - 1` extra calls), and CMA-ES, CR-FM-NES and PGPE evaluate
  whole generations (up to `popsize - 1`); BiteOpt, Dual Annealing and
  `De::optimize_delayed` never exceed it. `evaluations` always reports the
  calls actually made. Rust field docs, Python docstrings, the type stub,
  `docs/python-bindings.md` and `ai-context.md` now say so.
- Python docstrings no longer claim that objective exceptions propagate: as in
  fcmaes, a raising callback is a failed evaluation (MAP-Elites: not archived),
  except in the `optimize` callbacks of the retry functions. The type stub
  gives `gtop_cassini1_minlp` its real return type, `tuple[float, float]`.

### Added

- Python binding: the first failed objective call of an optimization run (an
  exception, or a return value of the wrong type or shape) is logged once as a
  warning on the `fcmaes_rust` logger, with the traceback; later failures in
  the run are not logged, and deliberate non-finite values never are. 0.2.0
  swallowed these failures silently. A batch or vector objective that returns
  the wrong number of values is now a failed evaluation instead of being
  passed on.

### Changed

- optimization-jobs pin `37b30e4` (tag `v0.3.0`, the first crates.io release
  of `optimization-job-api` and `optimization-runner`): crate metadata, the
  shared guide that `get_guide` serves names the October 2026 registry
  releases, and the job crates are 0.3.0. Envelope, result contract and
  worker protocol are unchanged.

## [0.2.0] - 2026-10-22

What reaches the registries: the published crate `fcmaes-core` and the
Python wheel `fcmaes-rust` change through the entries marked `fcmaes-core`
(MODE fixes, `ParetoArchive2D`, `De::optimize_delayed`,
`BiteOpt::optimize_batch`, deterministic CVT archives, the `moretry`
scalarization). The job worker, the experiment runner, the shared job API,
`fcmaes-surrogate` and the tutorials are source-only (`publish = false`).

### Added

- Discovery for agents (review F01): the fcmaes job worker's `describe`
  lists a JSON Schema (draft 2020-12) of each profile's payload
  (`payload_schemas`), the warm-start snapshot format (`input_schemas`), each
  model's `parameters_schema` and runnable `examples`, so an MCP-only client
  can build and validate one job per profile from `describe` alone. The
  examples come from the registry: `describe` builds every model for a
  registered `Example` (`Registry::example`, with data inputs, parameters,
  bounds or a reference point) or a probe of small dimensions, so an
  application worker advertises its own models; `custom_worker` registers
  its curve fit's CSV. `profiles` now lists only the profiles the registered
  models support. The job and surrogate tutorials validate every example and
  tutorial payload with `jsonschema>=4.18` and run every example. Stock
  `describe` output is 38,858 bytes (the pinned runner reads at most 64 KiB).
- `fcmaes.retry/1` takes an optional `guess` (review F10): every retry starts
  its CMA-ES, CR-FM-NES or PGPE distribution there with the given `sigma`
  (IPOP/BIPOP restarts start at random points), BiteOpt builds its initial
  population around it, and DE samples around it with `sigma` (only with a
  guess). Jobs without a guess are unchanged.
- `Scalar::simulation` models run in `fcmaes.retry/1` and `fcmaes.evaluate/1`
  too (review F11), so one model can be compared under the surrogate and
  BiteOpt. fcmaes-core's optimizers sanitize non-finite values and rank them
  worst, so a failed evaluation counts as `+inf` in a retry and is counted
  (`failed_evaluations`, `failures`); a cancel stops the simulation at its
  checkpoints and leaves the retry's best point unchecked (`claimed`).
  Evaluate reports a failed point as claim `none` with `details.error` and
  takes `run_seed` to reproduce a retry's simulation seeds.
- `AGENTS.md` and a "Start here" task index at the top of `ai-context.md`,
  which also warns that the published `fcmaes-core` and `fcmaes-rust` 0.1.5
  lack the MODE fixes below and `ParetoArchive2D`: use a git dependency or a
  source build for MODE until the next release.
- `fcmaes-surrogate` (source-only, 0.1.0) and the experimental
  `fcmaes.surrogate/1` profile of the fcmaes job worker: exact-GP Bayesian
  optimization of expensive deterministic scalar box models (1–32
  variables, at most 256 new plus reused observations, synchronous batches
  of 1–8), including cancellable `Scalar::simulation` models with
  `SimContext`. Matérn-5/2 or RBF ARD kernels with MAP lengthscales fitted
  by bounded L-BFGS on the analytic gradient, LogEI or LCB, a TuRBO-1-style
  trust region for two of three proposals, a configurable nugget and
  Kriging-believer batches; one exact recheck of the best point gives
  `rechecked` evidence. Each task's trace and observations snapshot are
  declared artifacts of the shared job API, readable while the job runs,
  the trace in pages, and indexed with their SHA-256; a later job warm
  starts from the snapshot. `benchmarks/surrogate-comparison` compares it
  with BoTorch, egobox, scikit-optimize and Optuna. See
  `docs/job-api/surrogate.md` and `tutorials/surrogate/`.
- `fcmaes-core`: `ParetoArchive2D`, an exact archive of the non-dominated
  pairs of two minimized objectives with incremental hypervolume, derived
  from BiteOpt's `bitehv2.h` (`crates/fcmaes-core/PARETO_ARCHIVE.md`,
  example `pareto_mode`).
- `optimization-mcp`, the MCP server of the shared job API: the build of
  `optimization-runner` makes it next to `optimization-run`. An agent
  connected to a node with the fcmaes worker describes the worker, validates
  and submits jobs, waits for them, reads their claims and evidence and
  cancels them; with the MCP Tasks extension, a submitted job is a task that
  completes with its result. See `docs/job-api.md` and the tutorial.
- Application models for the fcmaes job worker. A `Registry` holds the
  models a worker solves; an application worker registers its own as Rust
  closures (scalar, multi-objective or quality-diversity) built by a factory
  from the problem's dimension, its `problem.parameters` and SHA-256-checked
  job `inputs`, and runs `Adapter::new(registry)`. The worker records every
  parameter value used in the resolved job and rejects parameters and inputs
  the model does not read. The built-in benchmarks are registered the same
  way; their jobs resolve and run exactly as before.
  `examples/custom_worker.rs` and `docs/job-api/models.md` show how; the
  tutorial runs the example worker on a data file.
- Parallel population evaluation in the fcmaes job worker: CMA-ES,
  CR-FM-NES, PGPE, MODE and MAP-Elites accept `inner_threads > 1` and
  evaluate each population on threads of the task's own, with results that
  do not depend on the number of threads. BiteOpt and DE accept it with
  `optimizer.parameters.batch`: BiteOpt evaluates batches of candidates and
  DE keeps `batch` candidates in flight, the delayed update of the Python
  fcmaes `de.minimize(workers=...)`, told in ask order so that results do not
  depend on timing. Without `batch` they run the serial algorithm, as in
  `fcmaes.job/0.1`, and require `inner_threads=1`, as does
  `fcmaes.evaluate/1`.
- `fcmaes-core`: `De::optimize_delayed(objective, workers)`, the delayed
  update with `workers` candidates in flight on the current Rayon pool, and
  `BiteOpt::optimize_batch(batch, eval_batch)`, the ask/tell loop in batches.
  Both keep the evaluation budget and give results that do not depend on
  thread scheduling.
- More algorithms behind the fcmaes job profiles: CR-FM-NES and PGPE retries
  in `fcmaes.retry/1`; IPOP and BIPOP restarts for CMA-ES within a retry's
  budget; CVT archives (any descriptor dimension, one tessellation per job)
  and CMA-ME or CMA-MAE emitter phases with exact budgets in
  `fcmaes.map-elites/1`.

- The shared job crates 0.1.1 bring together the fixes that the three
  repositories' copies had made separately after the 0.1.0 delivery.
  Changes taken from the SQP-craft review: a worker that writes an invalid
  journal record no longer leaves its job `running` and breaks `jobs list`
  (the attempt is sealed `failed` with `runner.journal_error`); staging uses
  a directory under the node root, so a `noexec` `TMPDIR` works; a signal
  during validation stops the validator; an append after a torn journal tail
  no longer destroys earlier records; finished jobs are not flagged after a
  reboot; `./model.json` is a valid input path; detached common jobs run in
  `optimization-job-ID.service`. The repair of a job whose launcher died
  while queued combines both reviews: it keeps the zero-work, complete
  accounting of this repository's fix, and detached attempts that their
  unit may still start stay unknown. Their runner regression tests
  (`scripts/job-api/test_review.py` with `fake_worker.py`, now in
  optimization-jobs) run in CI.

- The common fcmaes job worker covers CMA-ES, MODE and MAP-Elites.
  `fcmaes.retry/1` accepts `optimizer.kind: "cmaes"` (soft limit of at most
  `population-1` extra evaluations, normalized `sigma`, a seeded random
  start); BiteOpt and DE payloads and digests are unchanged. The new
  `fcmaes.mode/1` profile runs seeded MODE runs on registered ZDT1, DTLZ2
  and Binh–Korn models and reports each run's re-evaluated, feasible,
  non-dominated front with its exact hypervolume. The new
  `fcmaes.map-elites/1` profile runs seeded MAP-Elites runs on the sphere and
  Rastrigin linear-projection benchmarks and reports the re-evaluated elite
  archive with coverage and QD score. Both stop cooperatively between
  generations, have exact evaluation budgets, and give the same results as
  direct `fcmaes-core` runs from the same seeds. The shared result contract
  gains the `non_dominated_set` and `elite_archive` claims; runners built
  before them reject such journals. `fcmaes-job-worker` is now a library plus
  a thin binary. See `tutorials/job-api/README.md`.

- Added the shared optimization job API: `optimization-job-api` (versioned
  `optimization.job/0.1` envelope, worker SDK, checked journals, input
  hashing) and `optimization-runner` (`optimization-run`), shared with the
  LP-IP-craft and SQP-craft repositories. The runner admits jobs against one
  explicit CPU budget (`outer_workers * inner_threads <= cpu_slots`), stages
  hashed inputs and the worker binary, and recovers conservatively from lost
  processes. `fcmaes-job-worker` runs the fcmaes problems through the
  `fcmaes.retry/1` profile with the same retry seeds as the native worker.
  `fcmaes-run` keeps its interface as a thin facade.
  JSON numbers now round-trip exactly, which a repeated parse of tiny values
  previously broke. See `docs/job-api.md` and `tutorials/job-api/`.

- Added a native experiment runner: `fcmaes-run` (crate `fcmaes-runner`), the
  `fcmaes-native-worker` binary and the `fcmaes.job/0.1` contract, all
  source-only. Jobs declare a problem, optimizer, retry budget and wall time;
  BiteOpt honours a hard evaluation cap and DE a declared soft bound. Retries
  are seeded from their global ID, so results do not depend on worker count or
  wave size. Each completed retry is durably journaled. The CLI validates
  specs, runs idempotent jobs under a node-wide CPU-slot ledger, supports
  graceful and immediate cancellation, recovers from a lost launcher and
  compares `run.json` manifests. A systemd user-service backend for detached
  jobs is included but not yet host-accepted. See
  `docs/experiment-runner.md`.

- The GTOC1 route-search tutorial now delegates its durable JSONL, snapshot,
  checksummed-archive and subprocess helpers to `optimization-job-api`, and `tutorials/RESULT_SCHEMA.md` documents the
  runner's `run.json` profile. `scripts/runner` adds a real-binary
  integration suite (run in CI), a systemd host acceptance gate and a
  telemetry benchmark matrix.

### Changed

- `fcmaes-core` on crates.io and docs.rs: the homepage is the user guide
  (https://dietmarwo.github.io/fcmaes-rust/), the README (also the crate's
  rustdoc front page) links `PARETO_ARCHIVE.md` by absolute URL, which a
  relative link would break on docs.rs, and its API map lists
  `ParetoArchive2D`.
- Discovery: the repository README, the `fcmaes-core` crate README and the
  Python README start with links to the shared solver-selection guide and
  the ecosystem overview; `pyproject.toml` adds both as project URLs. The
  crates.io and PyPI pages show them from the next release. `RELEASING.md`
  covers discovery after a release.
- `fcmaes.evaluate/1` (review F08): scalar and quality-diversity outcomes
  say in `details.constraints` that the model declares no constraints and
  that penalties inside the objective are not checked, and `describe`
  documents their `feasible` claim as "within bounds and a usable value; no
  constraint check". `ai-context.md` adds the rule to keep raw objective and
  constraint values and to check feasibility separately, for example on a
  multi-objective model with declared constraints.
- `scalarize` (and so `moretry` and the Python `minimize_moretry`): a
  satisfied constraint no longer enters the weighted p-norm; only its
  violation `max(c, 0)` does, plus the weight of each violated constraint as
  before. A constraint value `c <= 0` used to add `(w*c)^p`, which penalized
  points deep inside the feasible region and made results depend on the
  constraint weights. Same change as fast-cma-es `moretry`.
- The shared job API moved to optimization-jobs `423cd87`: streaming
  artifact pages (one pass over the file, memory for the page alone).
- The shared job API moved to optimization-jobs `069d87c` (its review of
  agent discovery): `optimization-mcp` gains `put_input`, which stages an
  input file such as an application model's CSV or a surrogate snapshot,
  and `get_guide`, which returns the cross-repository AI entry point. `node
  doctor` reports the host's usable CPUs and memory, `workers add` accepts
  up to 1 MiB of `describe` output, and the shared harness checks every
  worker's payload schemas and runs its examples, also over MCP.
- optimization-jobs pin `43ef3ae` (third review of agent workflows, N1;
  the merge of optimization-jobs #10, which adds only the landing page and
  discovery docs to `8d19278`):
  the guide that `optimization-mcp` serves with `get_guide` has the
  corrected Pareto guidance (scalarization gives candidates), and the
  shared harness, which CI runs from the pinned checkout, checks that the
  payload schemas and the worker agree on `null` optional fields. The new
  workflow `shared-pin.yml` fails when optimization-jobs `main` has changed
  the shared crates, guide, job API docs or test scripts since the pinned
  revision (weekly, and on changes to Cargo files), so the pin no longer
  drifts. Landing-page and discovery files do not count.
- The README describes installation from source, including the git
  dependency on optimization-jobs that Cargo fetches at the pinned revision.
  `ai-context.md` points to the AI entry point of optimization-jobs, which
  chooses between the four solver repositories.

- The shared job API moved to
  [optimization-jobs](https://github.com/dietmarwo/optimization-jobs):
  `optimization-job-api` and `optimization-runner` (0.2.0, unchanged), the
  common guide, the plan, the JSON Schemas and the shared test scripts. This
  repository depends on the crates at a pinned git revision instead of
  carrying a byte-identical copy and its checksum manifest;
  `cargo build -p optimization-runner` still builds `optimization-run`.
  `docs/job-api.md` now points to the shared guide, and
  `scripts/job-api/shared_root.py` locates Cargo's checkout so that CI and
  the tutorial use its harness and schemas.
- `fcmaes-core`: the CVT construction of `Archive` no longer depends on the
  number of Rayon threads (Lloyd steps sum fixed chunks in order), and
  `Archive` implements `Clone` and `Debug`.
- The fcmaes job worker bounds the memory of population-based runs at
  validation: `fcmaes.retry/1` CMA-ES jobs accept at most 3,162 variables
  (CR-FM-NES and PGPE scale further), and `population × dimension` is at most
  10⁷ for CMA-ES, CR-FM-NES and PGPE. Every task runs inside its own thread
  pool, so no Rayon work reaches the global pool.
- `fcmaes.mode/1` results name how their hypervolume was computed:
  `method: "exact"` through four objectives, `method: "monte_carlo"` above
  four (application models), with the estimate's `samples`, `seed` and
  `standard_error`. Discovery, the tutorial and `ai-context.md` no longer
  call every MODE hypervolume exact.
- `tutorials/job-api/run.py` takes `--bin-dir` and honors `CARGO_TARGET_DIR`.
- The shared job API moved to optimization-jobs `6a42472`: workers declare
  artifacts, which agents read while a job runs (records in pages) and
  which the sealed result indexes with their SHA-256; the shared harness
  runs `fcmaes.surrogate/1`. The surrogate profile declares its trace and
  snapshot; describe and `details` name them as artifacts.
- The shared job API moved to optimization-jobs `eb1c9de` (cancellation that
  only escalates, objective-bound checks, MCP request limits, nested PID
  namespaces in its tests, CI that builds this worker against the shared
  checkout).

### Fixed

- `fcmaes-core` MODE (#1): three variation and selection bugs made MODE
  collapse to one extreme point or stall, and change its results:
  - the SBX expanding branch used `(2r)^(-1/(eta+1))` for `r > 0.5`, so
    children never left the parents' interval; it is `(2-2r)^(-1/(eta+1))`;
  - polynomial mutation's upward branch used `(1-norm)^(eta+1)` instead of
    `norm^(eta+1)`, so a variable that touched its lower bound never moved
    again;
  - `pareto_levels` counted sequential-elimination rounds instead of
    non-dominated fronts; it is standard non-dominated sorting now.

  With the defaults (population 64, 10 seeds, 300,000 evaluations) the NSGA
  update solves ZDT2 in 10 of 10 runs instead of 3, ZDT4 reaches a
  hypervolume of 1.000 instead of 0.125, and the DE update reaches 0.586
  instead of 0.000 on ZDT4. Constraint handling is feasibility first: a
  point counts as feasible only if it violates no constraint (the adaptive
  tolerance `eps` let slightly infeasible points displace every feasible
  one); the ranking of infeasible points is unchanged. fast-cma-es got the
  same fixes (its #31).

- `fcmaes.retry/1` and legacy `fcmaes.job/0.1` validation now also bound
  `population × dimension` (at most 10⁷) for BiteOpt and DE, which allocate
  their population tables before the first evaluation: a one-evaluation DE
  job with dimension 10,000 and population 1,000,000 passed validation and
  would have needed 80 GB per table. BiteOpt's default population,
  `9 + 3 × dimension`, exceeds the limit from dimension 1,825 on.

## [0.1.5] - 2026-08-13

### Added

- Added `#![forbid(unsafe_code)]` to all three workspace crates
  (fcmaes-core, fcmaes-gtop, fcmaes-py). The crates contain no unsafe
  code and this is now enforced at compile time.

- Added a security policy covering supported releases, private disclosure,
  Python/FFI and dependency issues, and silent optimizer-integrity failures;
  linked it from the package metadata, repository guide, and mdBook.

- Added a dependency-isolated GTOP experiment that runs external serial
  `cmaes` through one serial restart lane and through physical-core restart
  lanes coordinated by generic `fcmaes_core::retry`. The primary 100-pair,
  seven-GTOP protocol gives both arms the same four-second wall allowance and
  reports best-objective mean/sdev plus paired retry wins; measured wall
  mean/sdev, CPU time, active cores, starts, and evaluations audit fairness and
  expose the deliberately higher parallel work. Deterministic seed streams,
  immediate restart after protective termination, alternating arm order,
  resume validation, and generated reports complete the protocol. A separate
  five-pair fixed-work pilot retains 11.18×–12.23× scheduling evidence at 16
  physical cores but is explicitly secondary to equal-wall solution quality.
  The completed campaign improves mean objective on all seven problems and
  wins 86–96 of 100 pairs; sdev improves on five problems but increases on
  SAGAS and Tandem. Cassini1 success rises from 38/100 to 100/100, while the
  other six cases honestly remain at zero target successes.
- Added a dependency-isolated active-CMA-ES implementation diagnostic against
  `cmaes` 0.2.2. Its shared reflected objective, explicit three-arm topology,
  physical-core default, paired deadline ordering, direct cost calibration,
  termination accounting, resume validation, raw CSV/JSON artifacts, and
  three-seed smoke bundle establish the protocol without treating smoke data
  as publication evidence or the easy controls as recommended CMA-ES
  applications.
- Completed its 20-pair, 7,920-row publication campaign on a 16-core Ryzen 9
  9950X, recording about 24.96 billion objective calls, 5.327 active wall
  hours, exhaustive generated tables, and deterministic quality/throughput
  figures. The scoped result reports mixed quality, a `cmaes` serial advantage
  on cheap/high-dimensional cases, a fcmaes-core aggregate-throughput
  advantage in equal multistart, and the observed 61.5% external protective-
  stop rate.

### Fixed

- Rejected non-finite and physically impossible negative time-to-50-AU values
  in the Rust SAGAS port. The equal-wall campaign exposed one false negative
  objective; a focused regression guard and complete same-seed SAGAS rerun
  replace it with 200 validated rows and zero false target successes.

### Changed

- Updated the AI operational context for the published 0.1.4 surface,
  twenty-two tutorials, equal-wall retry evidence, population ask/tell,
  optimizer boundary, and current reference map; refreshed the measured
  Rustdoc coverage from 399 to 452 documented public items.

- Promoted equal-wall solution quality to an explicit retry design principle
  in the main README and retry guide. The external-CMA GTOP benchmark now
  carries complete quality, wall/core fairness, and starts/evaluations tables,
  and documents how the generic retry closure can coordinate compatible
  single-threaded third-party or FFI optimizers.
- Promoted population ask/tell as the complementary fixed-wall-time strategy
  for expensive objectives. The documentation now enumerates each core
  optimizer's batch boundary, records sequential Dual Annealing as the one
  non-population exception, distinguishes external `cmaes` 0.2.2's internal
  `run_parallel()` from public ask/tell, and warns against nested-worker
  oversubscription.
- Audited the Foundations evidence narrative against its artifacts: clarified
  initial/requested/actual budgets, the scalar DE batch overshoot, exact timing
  scope, the ten-seed Lennard-Jones scale, and L-BFGS's early-stop traversal
  advantage.
- Corrected split-brain attribution in both agent tutorials. GTOC1 now exposes
  the assisted run's 4/95/1 ranked-choice split, incremental versus prior-chain
  cost, 7–9-route concentration, JPL calibration gap, and reconstructible
  provider prompts. Oscillator search now records that the unlabeled
  repressilator was offered 17 times, attributes results to the complete v4
  menu–model policy, and names the missing menu-matched controls.
- Clarified that every Foundations MODE example and publication result uses
  the default NSGA-II-style population update, while the supported DE update
  is not part of that evidence; froze the setting and intentional serial
  evaluation policy in the benchmark contract and run manifest, and documented
  ordered `parallel_batch` evaluation for costly objectives.
- Hardened the oscillator topology-search live-agent protocol with forced
  structured output, an 8,000-token MiniMax cap, and local unauthenticated
  llama.cpp support. Protocol v4 now gives OpenAI-compatible models a balanced
  deterministic menu of unseen elite mutations, underrepresented structures,
  and random immigrants; deduplicates rejection feedback; and rejects older
  agent archives at resume time.
- Replaced the oscillator tutorial's preliminary 20-candidate serial evidence
  with a matched seed-42 comparison of 200 random, evolutionary, and Gemma 4
  31B Q8 proposals at 16 × 12,000 inner evaluations. The v4 agent completed
  without proposal failures, achieved the best and median scores, and exactly
  rediscovered the held-out repressilator at proposal 188.
- Reframed the GTOC1 route-search tutorial around impulsive-MGA portfolio
  discovery and replaced its interim cold-Gemma snapshot with complete
  100-route seed-42 random, evolutionary, and Gemma 4 evidence. Cold Gemma
  concentrates 90 routes at the 14-encounter limit and trails evolutionary
  search on the declared best-20 sum while using more than twice its worker
  time.
- Added the separately versioned `gemma4-assisted-v1` follow-up. It verifies
  and consumes the completed baseline archives, presents length-stratified
  unseen candidate menus, and uses ranked fallbacks; the completed run raises
  the best-20 MGA sum from 19.676 M to 26.964 M and cuts wall time from 11.66
  to 4.70 hours. Documentation explicitly treats it as prior-informed protocol
  evidence rather than an independent model-comparison arm.

## [0.1.4] - 2026-07-31

### Added

- Added a standalone Foundations guide with seven compact, size-tested
  lessons; eight classic scalar functions; ZDT1–4/ZDT6 and DTLZ1–7 with
  deterministic analytic fronts; a strict local CEC transform loader; and
  explicit WFG/BBOB evidence-gate skip artifacts.
- Added reusable `fcmaes-core::indicators` APIs for hypervolume, IGD/IGD+,
  GD/GD+, additive epsilon, spacing, and spread, including exact-vs-sampled
  provenance, explicit reference points, sampling uncertainty, and front
  cleanup accounting.
- Added schedule-independent `RetryContext::run_seed`, exact ragged
  `GridLayout` reporting for MAP-Elites, strict/excluding hypervolume
  reference-box policies with exclusion counts, and public non-dominated-sort
  and crowding-distance utilities.
- Added a dependency-isolated, 20-seed optimizer-boundary experiment with
  exact wall-resource accounting, held-out stochastic validation, equal-wall
  DE/EGO traces, and raw per-seed artifacts. Its public guide defines retry's
  closure as the supported adapter point for external local, Bayesian,
  gradient, and structured solvers.
- Added schema-v2 Foundations conformance evidence with equal-budget random
  controls, initial-population baselines, stored front decisions,
  deterministic same-evaluator rechecks, recorded normalization extrema, MODE
  convergence checkpoints, and four deterministic explanatory/result SVGs.
- Extended Foundations with a 33–294-dimensional Lennard-Jones cluster study:
  analytic gradients, finite C1 overlap handling, free and fixed-frame
  encodings, independently audited source-cited putative targets without
  redistributed coordinates, schedule-independent retry arms, external
  `argmin` L-BFGS and basin-hopping references, tiered target attainment,
  explicit pair/population accounting, a CR-FM-NES configuration sensitivity
  check, ten-seed scaling evidence, and a pre-registered descriptor-pilot
  rejection with an explicit QD skip.

- Added the reviewed GTOC1 “Save the Earth” tutorial with the real
  `EVEEEJSJA` sequence, staged global optimization, a finite-thrust ZOH
  transcription, accelerated Taylor propagation, independent DOP853
  validation, and a 5–8-segment-per-leg whole-tour formulation.
- Added a work-in-progress split-brain GTOC1 route-search tutorial with a
  provider-independent agent subprocess, deterministic grammar and duration
  decoding, equal-budget random and evolutionary controls, crash-safe replay
  artifacts, feasibility-first Lambert L0 evaluation, Sims–Flanagan L1
  promotion, and optional Taylor/DOP853 L2 validation.
- Added the reviewed MiniMax-M3 seed-42 L0 audit bundles: all three arms
  complete 40 candidates after repairing evolutionary bootstrap and
  exploration, random supplies 15 L0-admissible routes, and evolutionary
  supplies 24.
- Added a predeclared random-arm L1 follow-up promoting L0 ranks 1, 8, and 15;
  none passes closure, the leader yields a finite surrogate-gap diagnostic,
  and both lower-ranked controls retain typed propagation failures.
- Added GitHub-only tutorials for `sindr` AC circuit design, `thevenin`
  transient gate-driver design, pure-Rust optical lens design, and Rapier
  quadruped gait repertoires.
- Added GitHub-only tutorials for hardware-quantized phased-array codebooks,
  bilevel energy-hub sizing with an embedded dispatch LP, robust random-key
  field-service routing, and `epanet-rs` water-network pump scheduling.
- Added a GitHub-only truss topology and catalogue-section sizing tutorial
  with exact-k decoding, a validated native FEM, typed mechanism/conditioning
  failures, equal-budget scalar retry, constrained MODE, removal reanalysis,
  and a pre-registered descriptor-gate rejection.
- Added a GitHub-only weighted network-coverage tutorial with deterministic
  synthetic fixtures, exact native group-pair scoring, separate matching and
  primal-dual certificates, exact tiny ILPs, a pre-optimization throughput
  gate, integer-aware DE/MODE, and an honestly dominant marginal-greedy
  baseline.
- Added a GitHub-only split-brain oscillator topology-search tutorial with a
  signed three-gene grammar, runtime ReBop Hill propensities, variable
  10–18-dimensional fixed-budget BiteOpt tuning, held-out motif rediscovery,
  equal-budget random/evolutionary controls, an optional live-agent boundary,
  and a fresh descriptor-pilot rejection with explicit QD skip.
- Added shared result-schema, descriptor-pilot, and robustness/holdout
  protocols for application tutorials, with deterministic custom renderers
  and compact checked-in publication evidence.
- Added dependency-policy files for application workspaces, including a
  crate-specific MPL-2.0 exception and notice for the unmodified
  `pykep-core` dependency used by GTOC1 route search.
- Added a rendered-mdBook link and anchor validator to the GitHub Pages build.

### Changed

- Bumped the unreleased Rust workspace version to 0.1.4 for the additive core
  evidence and reproducibility APIs. `Archive::grid_shape()` remains as a
  compatibility convenience, while exact rendering uses
  `Archive::grid_layout()`; refreshed standalone local-path tutorial lockfiles
  while leaving deliberate crates.io `=0.1.3` reproduction pins unchanged.
- Marked `RetryContext` as non-exhaustive while adding `run_seed`. Normal retry
  closures are unaffected, but downstream direct struct literals must be
  removed; retry owns construction of this input context.
- Kept Nelder–Mead, Bayesian optimization, gradient solvers, and their
  dependencies outside `fcmaes-core` after the corrected boundary experiment
  found no general DE→NM advantage and only a narrow low-budget BO regime.

- Expanded the tutorial CI matrix, rendered guide, main index, and mdBook
  navigation to cover all twenty-two application tutorials.
- Made result-driven figure checks use the CI-pinned plotting environment and
  allow tutorials with domain-specific artifacts to opt into custom
  renderers.
- Upgraded GTOC1 to `pykep-core` 0.1.4 and separated the fixed-sequence
  continuous-thrust chapter from the variable-order campaign protocol.
- Extended the route-search evidence from its mock transport fixture to a
  feasibility-first completed live seed-42 L0 audit and targeted random-arm
  L1 controls, while retaining independent seeds, matched three-arm L1
  promotions, and L2 validation as open requirements.
- Hardened the oscillator-topology descriptor pilot with an explicit
  two-of-three-arm failure, observed ranges and bound fractions, 6×6 coarse
  retention, and an additive eight-replication sensitivity measurement.
- Added deterministic worker-budgeted parallel BiteOpt retry inside each
  oscillator topology while preserving sequential agent/evolutionary feedback,
  fixed seeds, and explicit per-retry versus total evaluation accounting;
  physical-core retry and worker counts are the default.

### Fixed

- Replaced degenerate partial-front Foundations hypervolume with one
  union-front reference shared by every arm and checkpoint of a problem;
  retained fixed `[1.1; m]` hypervolume as a nullable secondary field without
  filtering points, and labeled same-evaluator repeats as deterministic
  rechecks rather than independent validation.
- Marked the one-seed Foundations `publication` preset as conformance evidence,
  completed WFG/BBOB skip manifests with command/protocol fields, and
  documented that the initial scalar baseline is nested in the random stream.

- Prevented an infeasible high raw-score Earth–Saturn route from being
  described or plotted as a campaign leader; its launch-excess violation is
  now documented and result figures follow the Rust archive ordering.
- Diagnosed the seed-42 evolutionary control as a protocol failure: one-edit
  mutations cannot clear the edit-distance-3 gate while the archive remains
  below its six-route bootstrap threshold.
- Repaired evolutionary route search with independent bootstrap seeds and
  random exploration immigrants, preserving elite mutations for exploitation;
  numerical L1 propagation failures now become archived promotion outcomes
  instead of aborting the campaign.
- Repaired oscillator evolutionary search to sample eight ranked elites plus
  deterministic 20% random immigrants instead of exhausting one incumbent's
  one-edit neighborhood, and added schema-v2 resume validation for the seed,
  optimizer protocol, worker count, proposal policy, and candidate budgets.
- Added an oscillator `--mode report` path that validates completed matched
  arms, preserves their manifests and archives, retains agent usage accounting,
  and writes only the comparison and descriptor-gate reports without launching
  optimization, an agent, or QD.
- Hardened the oscillator agent boundary with a no-request configuration
  preflight, typed transport versus response errors, format repair only for
  malformed responses, a persistent three-failure circuit breaker with the
  final diagnostic, and cumulative attempts/failures/tokens across resume.
- Replaced the oscillator tutorial's visibility-patch claim with an accurate
  reduced-ReBop compatibility notice and a dual-source upstream replay test;
  its skipped-QD manifest, comparison direction, rediscovery cells, and exact
  random-sampling prior now match the shared documentation contracts.
- Fixed mdBook links to directory `README.md` chapters, published linked
  supporting chapters, and replaced non-browsable artifact-directory links
  with their GitHub tree targets.
- Corrected moved docs.rs, ReBop, Optiland, and release-history links.
- Reconciled all 22 tutorial inventories, corrected stale architecture and AI
  context counts, removed drift-prone tutorial ordinals, aligned the
  phased-array and energy-hub QD summaries with their accepted native-grid
  pilots, and made release commands derive the workspace version. Added a CI
  consistency check for tutorial inventories, repeated counts, registry pins,
  MODE-using tutorial counts, and workspace lockfile versions.

## [0.1.3] - 2026-07-25

### Added

- Added complete rustdoc for every public `fcmaes-core` item, runnable examples
  for all major solver families, and primary literature references for DE,
  active CMA-ES, CR-FM-NES, PGPE, Dual Annealing, MODE and MAP-Elites.
- Added complete runtime docstrings for every public PyO3 function, class,
  method, and property, with an installed-extension test preventing regression.
- Added an mdBook documentation site assembled from the canonical guides and
  tutorials, plus a GitHub Pages deployment workflow.
- Added a combinatorial encoding cookbook and tested, dependency-free example
  helpers for bounded and logarithmic integers, categories, Booleans,
  random-key permutations, exact-cardinality subsets, unique-selection repair,
  route partitions, and ordered breakpoints.
- Added a GitHub-only fixed-topology neural-controller policy-search tutorial
  with a native stochastic cart-pole model, PGPE and CR-FM-NES showcases,
  equal-protocol active CMA-ES and BiteOpt comparisons, common scenario sets,
  disjoint validation, a frozen final test, parallel-scaling measurements,
  tests, raw result data, and deterministic figures.
- Added a GitHub-only SmartCore hyperparameter-optimization tutorial with a
  native probability-forest adapter, mixed-variable decoding, fixed-fold
  tuning, disjoint selection and frozen final evaluation, BiteOpt retry,
  constrained MODE, a MAP-Elites pilot, fair baselines, cost accounting,
  latency/scaling measurements, tests, and deterministic figures.
- Added a GitHub-only room-ventilation optimization tutorial with a
  purpose-built D2Q9/D2Q5 Rust backend, worst-case training releases, held-out
  validation, BiteOpt retry, MODE, MAP-Elites, a straight-channel property
  check, three-grid sensitivity, three optimizer seeds, and deterministic
  field/result figures.
- Added a GitHub-only atmospheric dispersion source-localization tutorial with
  a native ISC-3-derived educational model, BiteOpt coordinated advanced retry,
  MODE, MAP-Elites, disjoint holdout validation, reproducible result artifacts,
  and deterministic figures.
- Added the GitHub-only `buckingham-pi` example with native dimension-matrix
  preprocessing, nullspace calculation, repeating-variable enumeration,
  π-group construction, deterministic train/holdout regression, independent
  BiteOpt retry, constrained MODE, tests, and a dedicated guide.

### Changed

- Raised `fcmaes-core` rustdoc coverage from 37.34% to 100% and made missing
  public API documentation a compile-time and CI error.
- Reframed module documentation around algorithms and primary publications
  instead of historical implementation provenance.
- Pointed the crates.io and PyPI package documentation paths at the generated
  API reference and rendered guide, respectively.
- Extended tutorial artifact validation to check the neural policy-search
  comparison, scaling, convergence, and replay figures byte for byte.
- Extended tutorial artifact validation to check the room-ventilation
  multi-seed, field, and resolution figures byte for byte.
- Separated Pareto titles and legends in the shared tutorial renderer and
  regenerated the byte-for-byte checked SVG figures.

## [0.1.2] - 2026-07-24

First synchronized crates.io and PyPI release.

### Released

- Published `fcmaes-core` 0.1.2 on crates.io with API documentation on
  docs.rs.
- Published `fcmaes-rust` 0.1.2 on PyPI with a source distribution, CPython
  3.11 through 3.13 wheels for Linux x86-64, Windows x86-64, macOS x86-64 and
  macOS ARM64, and a PyPy 3.11 wheel for Linux x86-64.
- Kept `fcmaes-gtop`, the example crate and the five simulator tutorials as
  GitHub-only source; they are not separate registry packages.

The synchronized release contains the pure-Rust implementations of
Differential Evolution, active CMA-ES, CR-FM-NES, PGPE, Dual Annealing,
BiteOpt, MODE, weighted multi-objective retry, CVT MAP-Elites and the
Diversifier. It also contains independent and coordinated retry, reproducible
per-worker random streams, ask/tell interfaces, parallel batch evaluation and
the optional `fcmaes_rust` Python facade.

### Packaging

- Added a tag-gated crates.io workflow for publishing `fcmaes-core` with
  short-lived GitHub OIDC credentials after package validation.
- Released both public packages from the `v0.1.2` source revision through
  registry trusted publishing.
- Rust 1.88 is the tested minimum supported Rust version.

## [0.1.1] - 2026-07-24

Initial crates.io bootstrap release.

### Added

- Pure-Rust implementations of Differential Evolution, active CMA-ES,
  CR-FM-NES, PGPE, Dual Annealing and BiteOpt.
- MODE, weighted multi-objective retry, CVT MAP-Elites and the Diversifier.
- Independent and coordinated retry with reproducible per-worker random
  streams.
- Ask/tell and parallel batch-evaluation interfaces.
- `fcmaes-core` crates.io package metadata and docs.rs documentation.

### Packaging

- Published `fcmaes-core` 0.1.1 manually to establish crates.io ownership
  before configuring trusted publishing.
- There was no corresponding `fcmaes-rust` 0.1.1 release on PyPI.

[Unreleased]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.1.5...v0.2.0
[0.1.5]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/dietmarwo/fcmaes-rust/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/dietmarwo/fcmaes-rust/releases/tag/v0.1.2
[0.1.1]: https://crates.io/crates/fcmaes-core/0.1.1
