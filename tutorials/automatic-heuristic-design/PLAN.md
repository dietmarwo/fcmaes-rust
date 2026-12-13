# Can numerical optimization improve an AI-designed routing heuristic?

Implementation plan for an executable fcmaes-rust application tutorial · 12 December 2026

**Deliverable.** Add a standalone Rust 2024 workspace under [tutorials/automatic-heuristic-design](https://github.com/dietmarwo/fcmaes-rust/tree/main/tutorials) against fcmaes-rust commit `32fc5b850da0f06bc3a302894688075eac4596ec`. Include a walkthrough, synthetic dispatch data, code, tests, a measured example and reproduction commands. Keep existing solver defaults and the shared worker API unchanged.

## 1. The question and the decision

Can a black-box optimizer find a better removal rule for repeated capacitated vehicle routing with a fixed fleet? Teach three distinct activities. Design the score expression, tune its coefficients and decide whether to reuse one policy or choose among several. Readers should finish with a frozen policy they can evaluate on unfamiliar days, with an explicit reason for accepting it or retaining baseline.

The original [AILS-AHD paper](https://arxiv.org/abs/2602.23092v2) evolved removal rules offline. [vrp-craft](https://github.com/dietmarwo/vrp-craft/tree/be55b6b35d1c0ba2e4bf06043146f5a1d4a43e92) implements the search in Rust. An earlier development comparison used the C++ BiteOpt backend from Python and a separate experimental solver patch. Its raw finalist logs were lost. Treat those results as motivation only. The new comparison uses native Rust, names its own data and work budgets, and publishes the measured outputs even when baseline wins.

## 2. Freeze the integration boundary

1. Link the checkout’s `fcmaes-core` and `fcmaes-surrogate` crates by path. Keep a tutorial-specific Cargo.lock and Rust 1.88 compatibility. Use ordinary Cargo commands from a clean checkout.
2. Keep the routing engine in a small licensed library snapshot of the pinned vrp-craft source. Record its origin and local changes. Preserve the existing search, exact-fleet checker, fallback counts and published methods. Expose occupied-shell DDD, the historical grammar proposals and the hybrid through solve-local parameters. No mutable process-global switch between simultaneous evaluations.
3. Compile a finite set of inspected expressions with a bounded grammar. Keep the exact source of each proposal. No runtime LLM, uploaded executable, subprocess per solve or Python callback is necessary.
4. Explain the cost of this choice. The tutorial now owns the maintenance of a small integration fork. Refresh it from the documented revision and rerun regression checks whenever upstream changes.

## 3. Prepare the data before optimization

Use the recovered synthetic train and selection days with their exact fleet and repriced priors. Keep related days together. Reserve a separate, reproducible test set from fresh generator seeds, avoiding the untouched Stage 7 campaign. Include cold and common-prior starts. Keep customer IDs, integer distances, capacity, previous plan, number of vehicles and random seeds fixed within each comparison. Include small smoke and representative study schedules. Document that synthetic fleets give an engineering example and cannot qualify an operator deployment.

For every scored plan independently count customers, enforce the exact number of nonempty depot tours, verify loads and recompute the rounded route cost. Check prior costs and feasibility before any search. Preserve failures, repeated proposals, fallback counts, seeds and schedules. A warm result may keep its valid prior. Invalid plans can never improve an objective.

## 4. Define the expensive function

For candidate x, solve the same block of dispatch problems at a fixed iteration budget. Average 100 × cost / repriced prior over trials, with a large penalty per missing or invalid plan. Keep a defined contribution for failed trials. Report head-to-head changes separately as 100 × (candidate cost / reference cost − 1) on mutually checked plans. A negative change favors the candidate. A prior-normalized score is neither a BKS gap nor a percentage saving against baseline.

| DDD input | Search interval | Decoder |
|---|---:|---|
| Radius exponent | −1 to 6 | Round and apply 2 to that power |
| Shell decay | 0.8 to 1 | Linear |
| Demand weight | 0 to 64 | Linear |
| Noise weight | 0 to 3 | Linear |
| Distance offset | 0.1 to 64 | Linear |

Work through unit-sensitive radius accounting. Compare original DDD with the occupied-shell control before attributing an improvement to tuning. Explain parameter plateaus, common random numbers and the risk that a cheap fallback masks which selector ran.

## 5. Compare designs at equal evaluation allocations

| Arm | What may change | Important control |
|---|---|---|
| Fixed | AILS-II, seed, PFD, DDD, EN, existing designed rule and corrected DDD | Shared construction and exact fleet |
| Random, BiteOpt, DE, CMA-ES | Same five DDD coordinates | Same decode, seeds and work limits |
| Gaussian process | Same coordinates, small evaluation budget | Charge the initial design and every batch |
| Code proposals | Previously generated bounded expressions, replayed offline | Expose the historical provenance and selection bias |
| Hybrid | Numerical coefficients of the archived code30 expression | Compare its unmodified form on the same trials |
| MAP-Elites | Find behaviorally distinct configurations, then choose a portfolio | Compare one fixed elite and a context-dependent choice |

Use a common maximum of 32 evaluations per track for the study, explicitly accounting for any starting configuration. Provide faster bounded runs for readers. Keep worker allocation configurable and parallelize trials over a single shared pool. Count actual calls, failures, duplicate phenotypes and elapsed time. Equal objective calls do not imply equal CPU, inference or engineering cost. Compare finalists on separate selection data. Never choose a candidate or change an optimizer using test scores.

## 6. Diversification and deployment

Use fcmaes-rust MAP-Elites with observable behavior descriptors. Keep descriptor cells separate from problem contexts. Build a contextual portfolio from selection results using information known before dispatch, such as fleet size and start type. Predeclare a fallback for unseen contexts. Evaluate the portfolio on the same test trials as the best fixed policies. Persist policy parameters, context assignments, per-trial costs and an audit trail. Include a way to replay or verify the stored results. Quantify variability and matched sample counts. Label small studies descriptive and reserve hard-deadline, repeated optimizer-seed and operator-history qualification for subsequent research.

## 7. Build, measure and publish

- Exercise invalid dimensions, parameter boundaries, deterministic schedules, infeasible and repeated customers, warm starts, scoring penalties, policy isolation, budget accounting and archive behavior.
- Run formatting, unit tests, documentation checks, a complete small example and a measured comparison on eight workers where available. Confirm that selection excludes test data. Report actual run sizes and any hardware or tooling limitations.
- Walk readers from a single candidate through the optimizer loop to the saved policy. Explain the differences from the existing field-service routing tutorial. Connect the tutorial from repository indexes, book navigation, change log and agent guidance as applicable.
- Save generated outputs in a bounded example. Include input provenance, recorded seeds and normalized scores, paired results and cautions. Avoid presenting a single optimizer run as a superiority test.
- Verify a binary-safe patch against a clean copy of the pinned fcmaes-rust commit. Check the applied tutorial with its lockfile. Deliver a ZIP with patch, overlay, base revision, checksums and instructions. Do not push to GitHub.
