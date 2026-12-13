# Reading a routing experiment

## What would we deploy?

**Keep the original AILS-II baseline for now.** In Quick, the hybrid of an archived AI expression and BiteOpt had the lowest selection score. On new days its mean paired cost was 0.079% higher than baseline. It won five times, tied once and lost six times. The worst loss was 1.17%.

![Six synthetic days with the percentage change in route cost from applying the frozen hybrid instead of the baseline. Cold and warm starts can favor opposite policies.](../images/quick-paired.svg)

The mean was **+0.2971% cold** and **−0.1398% warm**. On the mixed 160-customer day, for example, the hybrid lost 1.17% cold and saved 0.41% warm. A route planner might investigate a separate warm-start policy. Deciding to specialize after seeing this figure would require another test set.

## What was measured?

The bundled run uses optimizer seed 42, eight workers and 30 search iterations per solve.

| Stage | Work | Solves |
|---|---|---:|
| Training | 8 tracks × 16 candidates × 8 trials | 1,024 |
| Selection | (4 finalists per track + 8 controls) × 8 trials | 320 |
| Test | 18 reported rows × 12 trials | 216 |

All **1,560 solves** returned checked plans. The three stages took about 74 seconds in total on the development host, excluding compilation and replay. A separate four-worker replay matched all 216 test results.

The test sample contains **six independent synthetic days**, each run cold and warm. The test days use their own generator seeds, separate from the archived development schedules. The results are descriptive. A single outer seed and a small test set cannot rank optimizer families with confidence.

The **selection** column is the mean cost as a percentage of the prior on selection days. The **test change** column averages `100 × (candidate / baseline − 1)` within matched test trials. The denominators and samples differ. Lower is better in both columns. Every row below had 12 matched pairs.

| Policy | Selection ↓ | Test change | Wins / ties / losses |
|---|---:|---:|---:|
| `baseline` | 53.4964 | Reference | 0 / 12 / 0 |
| `seed` | 53.5117 | +0.0066% | 4 / 2 / 6 |
| `pfd` | 53.7836 | +0.1485% | 3 / 2 / 7 |
| `ddd` | 53.8483 | +0.4252% | 4 / 2 / 6 |
| `en` | 53.7084 | −0.0023% | 4 / 2 / 6 |
| `designed` | 53.4805 | +0.0972% | 4 / 2 / 6 |
| `ddd_occupied` | 53.4923 | +0.0586% | 4 / 2 / 6 |
| `code30` | 53.4649 | +0.0856% | 6 / 2 / 4 |
| `random` | 53.4458 | +0.1534% | 5 / 2 / 5 |
| `biteopt` | 53.4458 | +0.1534% | 5 / 2 / 5 |
| `de` | 53.4923 | +0.0586% | 4 / 2 / 6 |
| `cma` | 53.4725 | +0.0263% | 4 / 2 / 6 |
| `gp` | 53.4458 | +0.1534% | 5 / 2 / 5 |
| `code` | 53.4077 | +0.0032% | 6 / 0 / 6 |
| `hybrid` | 53.3890 | +0.0787% | 5 / 1 / 6 |
| `map_elites` | 53.4271 | +0.1257% | 2 / 2 / 8 |
| `map_portfolio` | Context rule | +0.1407% | 3 / 2 / 7 |

Two rows are not independent discoveries. The `selected_single` row in the CSV is an explicit copy of the chosen winner, and the portfolio draws on selection results already evaluated for MAP-Elites.

Selectors can also use different coefficients and still reach identical costs. Here random search, BiteOpt and the GP selected different parameter vectors with the same radius step of 8. They produced identical costs on all 12 test trials.

## Which comparisons answer which questions?

| Question | Paired contrast on the same test trials | Mean change | Wins / ties / losses |
|---|---|---:|---:|
| Did optimizing DDD beat its own control? | BiteOpt versus occupied-shell DDD | +0.0951% | 4 / 4 / 4 |
| Did fitting the expression help? | Hybrid versus original code30 | −0.0069% | 3 / 3 / 6 |
| Did context help MAP-Elites? | Portfolio versus its best fixed selection elite | +0.0149% | 2 / 8 / 2 |

These values use direct per-trial ratios. Subtracting two percentages measured against baseline would answer a slightly different question. The hybrid improved the *mean* relative to its starting expression although it lost twice as often as it won, so inspect the individual days.

The calibrated grid retained five occupied cells. Four elite policies went to selection, and the frozen portfolio used three distinct policies on test days. That diversity did not improve the mean test cost here.

The code track selected proposal 12 from its prefix. Its small average difference from baseline is not evidence that a live AI agent would outperform a numerical optimizer.

## Inspect the saved decisions

The directory `results/quick-42/` holds the saved ledgers of the run. Open the files in this order.

| File | What to check |
|---|---|
| `training.json` | Schedules and input fingerprints, raw vectors, decoded policies, losses, calls, fallbacks and raw descriptors. Archive indices are zero-based in the evaluation list. |
| `selection.json` | Candidate indices linking back to each track, selection scores and fixed controls. |
| `frozen.json` | Upstream ledger digests, the chosen single policy, other frozen policies, the deployment context table and the fallback. |
| `test.json` | Hash of the frozen choices, per-trial applied policies, paired changes and full tours in original customer IDs. |
| `summary.csv` | Paired results and coverage. Its sample standard deviation describes the trial changes, not uncertainty across new regions. |
| `timings.json` | Worker count and elapsed wall seconds by stage, kept separate from deterministic outputs. |

Training and selection omit the tour lists to limit file size. `verify` validates the ledger links and schedules, rebuilds the choices from the selection ledger, checks the saved tours and reruns the frozen test policies. It does not rerun the optimization. To reproduce the proposal sequences, run the same profile and seed in a fresh directory. Compare floating-point results on the same platform and toolchain before treating a mismatch as an algorithm change.

The plot is generated from the saved test file. With Python 3.10 or later, `python3 plot_results.py --check` validates it. Python is optional for building, optimizing and replaying the tutorial.

## Run the larger experiment

```bash
cargo run --release --locked -- run --profile study --threads 8 --seed 55159 --out results/study-55159
cargo run --release --locked -- verify --threads 8 --out results/study-55159
```

Study uses 120 iterations, all 32 candidates per track and sizes through 320. Each training vector costs 72 solves. Time Quick before committing a machine, and expect more than a linear extrapolation from its solve count because the instances are larger and the searches longer. Only the Quick results are bundled.

Keep the output directory throughout the run. The runner writes stage files in order and refuses to overwrite a nonempty directory. An interrupted optimization needs a fresh output directory and the original seed.

The train and selection schedules come from an older Python/C++ development race. The native optimizers use a different implementation and random stream, so this run makes no claim to replay C++ BiteOpt's proposal sequence. The test data were generated for this tutorial and leave the previous project's large confirmation campaign untouched.
