# Five Rust optimizers on eight high-dimensional applications

A campaign of November 2026 at commit `00110a32` ran the Rust ask/tell
optimizers on the eight cases of the
[high-dimensional examples](../../examples/high_dimensional/README.md), from
120 to 6,392 variables:

- economic dispatch (CEC 2011, five and ten units);
- MOPTA08 vehicle mass with 68 constraints;
- Earth–Mars low-thrust transfers with 50 and 100 segments;
- CORT TG119 radiotherapy fluence;
- MuJoCo Ant and Humanoid linear policies.

Each setting ran three teams of eight independent retries, with 256 to
4,960 evaluations per retry. The compared settings were BiteOpt with its
automatic population and with 64, DE, CR-FM-NES, active CMA-ES with its
default and with Hansen's population, and Hansen-reference CMA-ES.

**For high-dimensional problems, try CR-FM-NES and CMA-ES with
`hansen_reference=true` first.** No setting won everywhere:

- CR-FM-NES had the best median on both dispatch cases and, after DE, the
  lowest optimizer overhead per candidate on seven of the eight cases.
- The reference mode had the best median on CORT and beat active CMA-ES in
  all three teams there, on MOPTA08 and on the ten-unit dispatch.
- DE led the five default-population settings on both transfers, where
  active CMA-ES beat the reference mode in every team.
- BiteOpt with its population capped at 64 had the best median of all
  seven settings on MOPTA08, both transfers and Ant. Its automatic
  population of 9 + 3d is too large for these budgets.

Three teams give screening precision: close rankings can change with more
teams. [Choosing an optimizer](../../docs/choosing-an-optimizer.md#6-is-the-candidate-naturally-a-bounded-real-vector)
turns this into a recommendation.

| Document | Content |
|---|---|
| [Results](RESULTS.md) | The delivered report, unchanged: quality, paired wins, budgets, time and overhead, raw-constraint runs, locomotion detail |
| [Review](REVIEW.md) | What was rerun and checked when the examples were merged |
| [Examples](../../examples/high_dimensional/README.md) | Setup, data sources, scoring conventions and commands |

## Reproduce

The runs are seeded. With the example built (see its README), these
commands reproduce the dispatch and Earth–Mars medians of the report
exactly:

```sh
cd examples/high_dimensional
python run.py ded5 --algorithms bite de crfmnes cma cma-hansen cma-matched bite64 --groups 3
python run.py mars50 --algorithms bite de crfmnes cma cma-hansen cma-matched bite64 --groups 3
```

Use `--output teams.jsonl` to keep every retry score and winning design.
The MOPTA08 and CORT inputs are downloaded and hash-checked by
`prepare.py`; the locomotion cases need the pinned Gymnasium and MuJoCo.

## Evidence

The delivery consisted of the example patch and the report. The evidence
archive that the report describes was not part of it; this repository has
no raw rows from the campaign. The review reran the dispatch, Earth–Mars
and part of the locomotion settings from the example itself.

| File | Bytes | SHA-256 |
|---|---:|---|
| `fcmaes-rust-high-dimensional-examples.zip` | 56,510 | `89c1fbb63b36d4a3b7ebb1f0e8b60e98b3609a5d9af2881b5c796f005e21b7e3` |
| `rust-high-dimensional-benchmark.md` (this `RESULTS.md`) | 18,190 | `e316998ef2a002862499b3882e25bc45d1bdce074900f19f685c97b371397856` |
