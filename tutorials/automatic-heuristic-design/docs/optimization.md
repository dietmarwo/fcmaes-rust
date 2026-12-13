# Optimizing the optimizer

The outer search sees one number per candidate. To compute it, a Rust function must construct and improve several route plans, check every one and reduce the results in schedule order. Start with `examples/tune_ddd.rs`. It fits on one screen and uses the same objective as the larger comparison.

## 1. Turn a batch of routes into a loss

A trial fixes one day, a vehicle count, a routing seed and a start type. Each day supplies a prior, the previous plan with customer replacements mapped and its cost recomputed on the new distance matrix. A cold trial uses that cost only as the denominator. A warm trial also gives the plan to the solver. Both start types are therefore scored in the same unit.

The score is the mean of the per-trial ratios. Suppose two valid plans cost 80 and 930 and their priors cost 100 and 1,000. The per-trial scores are 80 and 93, and the optimizer sees their mean of **86.5**. Dividing the combined costs by the combined priors would give 91.82 and make the larger day much more influential.

```text
valid trial loss = 100 × checked route cost / checked prior cost
candidate score  = sum of trial losses / number of scheduled trials
```

A missing or invalid result incurs at least 1,000,000 for that trial. An invalid starting plan cannot earn a good score. The checker recomputes the cost from the integer distance matrix, independently of the search's incremental accounting, and includes both depot legs. It rejects duplicate, missing or unknown customers, empty routes and capacity violations. A warm result must keep or improve its accepted prior. A published selector's fallback can still produce a valid route, so fallbacks are recorded separately.

## 2. Connect fcmaes to the solver

The callback in the small example has two jobs. It turns a real vector into a policy and returns its score. It also remembers the best feasible policy seen so far. The optimizer never sees customer IDs or route data.

```rust,ignore
let train = load("train", "quick")?;
let control = Policy::Tuned(DDD_DEFAULT);
let mut best = (evaluate(&control, &train, 30).score, control);

search("biteopt", &DDD_BOUNDS, 15, 42, |x| {
    let policy = Policy::tuned(x);
    let result = evaluate(&policy, &train, 30);
    if result.misses() == 0 && result.score < best.0 {
        best = (result.score, policy);
    }
    result.score
})?;
```

One initial control and fifteen proposals cost 16 × 8 = 128 routing solves. The example then measures the control and the winner on separate selection trials. The initial evaluation is charged to the budget. It does not initialize the population of any method.

`src/optimization.rs` contains the actual adapter. Here is its central native call, with `evaluate` mapping a unit-box vector back to the physical bounds.

```rust,ignore
let mut bite = BiteOpt::new(&lower, &upper, None, &params);
let result = bite.optimize_batch(1, |rows| {
    rows.iter().map(|x| evaluate(x)).collect()
});
```

A batch of one keeps BiteOpt's feedback sequential, while Rayon runs the routing trials of that candidate in parallel. The results are collected by index and summed serially, so the order of floating-point additions does not depend on the worker count. The GP proposes from a single-threaded pool, so nested model fitting cannot monopolize the routing pool.

## 3. Decide what equal effort means

| Track | Adjustable object | Proposal policy |
|---|---|---|
| `random` | DDD parameters | Uniform points in a five-dimensional box |
| `biteopt` | Same | BiteOpt, population six |
| `de` | Same | Differential evolution, population six |
| `cma` | Same | Active CMA-ES, midpoint start, initial unit-box sigma 0.25, population six |
| `gp` | Same | Gaussian process, four initial observations then sequential acquisition |
| `code` | Ranking program | Existing Designed policy followed by an ordered prefix of 31 archived expressions |
| `hybrid` | Four code30 coefficients | Original expression first, then BiteOpt |
| `map_elites` | DDD parameters | Uniform initialization and a native archive with Iso+Line variation |

Each track receives 8, 16 or 32 training evaluations, depending on the profile and including its starting control. The DDD tracks begin with occupied-shell DDD. Three accounting rules apply.

- A partial final generation of DE or CMA-ES evaluates only the remaining rows. The runner keeps their scores but does not feed an incomplete population back to the optimizer.
- Duplicate decoded policies still consume evaluations.
- The code track in Quick sees proposals 1–15. **Code30 is a separate fixed control and the hybrid starting point**, even in the smaller profiles.

The GP uses the checkout's `fcmaes-surrogate` with a deliberately small budget of 96 acquisition candidates, one fitting restart and 16 fitting iterations. The model sees the continuous radius exponent while the solver sees its rounded value. To test that mismatch, try a GP over a discrete radius catalogue before increasing the solver budget.

An objective call is the common currency for **training** only. Generating expressions, fitting models, routing and selecting a variable number of finalists have different costs, so the output files record wall times and solve counts per track. The comparison covers search strategies over a fixed set of programs. It does not measure the cost of generating new code with an LLM.

## 4. Separate behavioral diversity from dispatch context

The MAP-Elites objective returns two descriptors in addition to the loss. Both are averaged over the valid training trials.

- **Route turnover** is the fraction of yesterday's undirected route legs that are absent today. Legs are counted as a multiset, so a one-customer route has two depot legs. Reversing a tour leaves the descriptor unchanged.
- **Load spread** is the highest route load minus the lowest, divided by vehicle capacity.

In a preliminary Quick run, turnover clustered near 0.75 and load spread near 0.43. A grid with cuts at one third and two thirds put every observed candidate in one cell. A portfolio with one member cannot specialize.

The executable therefore calibrates its 3 × 3 grid on the first `min(9, floor((budget − 1) / 2))` uniform training samples.

- For each axis, sort the m distinct values and cut at the values with zero-based indices floor(m/3) and floor(2m/3). A boundary value enters the upper band.
- With two distinct values, use the outer bands. With a constant sample, use the middle band so that later values can fall on either side.
- Keep the boundaries fixed and reuse those first scores to initialize the archive.

The ledger retains the raw descriptors. The bins are relative to the run, so compare raw values across runs.

A dispatcher cannot know a new route's eventual turnover at 7:55. The customer count and the availability of a previous plan are known. The runner therefore keeps behavior and dispatch context in separate steps.

1. Find different behaviors on **training** days. Retain the best policy observed in each occupied archive cell.
2. On **selection** days, compare up to four elites in each dispatch context. The size bands end at 40, 80 and 160 customers, with a fourth band above 160. Cold and warm starts have separate assignments. Store the overall best selection elite as the fallback.
3. On **test** days, look up the frozen policy before solving. Compare it with the single best MAP elite and with the single selection winner across all tracks.

A filled archive alone says little about the value of specialization. Look at how many distinct policies were dispatched and how the portfolio fares against its own fixed fallback.

## 5. Keep the final comparison honest

`src/experiment.rs` ranks candidates by misses and then by score. It sends at most four distinct configurations per track to selection, alongside eight fixed controls. It writes the selection ledger and the frozen policy choices before it loads any test trial. Test results are reported for all track winners for transparency. Deploying the lowest value in that final column would turn the test set into another selection set.

Change `--seed` to repeat the outer optimization. Routing seeds stay tied to the schedule. Repeating optimizer seeds measures sensitivity to the search path. Estimating transfer to different maps requires new independent series. Smoke and Quick use subsets of Study, so never pool the profiles as independent replications.

Continue to [the measured comparison](comparison.md).
