# Review of the high-dimensional examples and benchmark

29 November 2026. The delivery had two parts:

- `fcmaes-rust-high-dimensional-examples.patch`, which adds
  `examples/high_dimensional/`;
- the report [RESULTS.md](RESULTS.md), unchanged here.

The patch was made against `0a00925` (`main`) and applies unchanged. The
report was measured at `00110a32`. Between the two commits only BiteOpt's
direct-mode secondary optimizers changed, which ask/tell does not use, and
their seeded runs are unchanged anyway.

**Every rerun median matches the report exactly: 30 of 30.** The review
reran the dispatch, Earth–Mars and two locomotion settings, checked the
scorers against independent references, then corrected the README, added
CI tests and wrote the selection advice.

## Reruns

Linux x86-64, GCC 13.3, Python 3.13, NumPy 2.5.5, SciPy 1.18.1, PyKEP 3.1.0
from PyPI, Gymnasium 1.4.0, MuJoCo 3.3.7, two CPUs. All runs used the
example's defaults and three teams.

| Case | Settings | Result |
|---|---|---|
| Dispatch, 5 and 10 units | all seven | 14 of 14 medians equal to the report, and the paired win counts |
| Earth–Mars, 50 and 100 segments | all seven | 14 of 14 medians equal, and the paired win counts |
| Ant | BiteOpt, automatic population | held-out 994.33, training 999.08, as reported |
| Humanoid | DE | held-out 241.60, training 447.58, as reported |
| MOPTA08, CORT TG119 | not run | the archive hosts were not reachable from the review machine |

The README's check value, 44,057.9476107 for CR-FM-NES on the five-unit
dispatch, also reproduces.

## Independent checks

- **Dispatch against the organizers' code.** The two JSON files equal the
  data in `fn_DED_5.m` and `fn_DED_10.m` of the CEC 2011 repository at
  `acdf8b4`. A port of the two functions gives the C++ scorer's unrepaired
  merit to a relative 5e-15 on 4,000 points, and the cost of repaired
  schedules to 1.5e-15. The organizers' `MY_FUNCTION` rounds every
  generation to four decimals, and the example does not. On 3,002 sampled
  feasible repaired schedules, rounding added at most 2.4 to the penalty.
- **Earth–Mars anchors.** Both stored starts are feasible, with equality
  residuals of at most 7e-14. Their arrival masses, 1,143.652 and
  1,164.898 kg, are the report's unrepaired medians.
  `mars.py` does not rebuild them exactly. Its least-squares system has 22
  unknowns and seven equations. With SciPy 1.18.1 it converges to another
  feasible point (50 segments: 1,143.588 kg, coordinates up to 0.22 apart).
- **Locomotion.** The native rollout equals Gymnasium's step loop to
  1.4e-14 in return on twelve random policies. The zero-action policy scores
  994.33 on Ant and 206.73 on Humanoid on the 16 held-out resets, as
  reported.
- **CORT and MOPTA08**, by reading only:
  - CORT: `1 + zᵀHz − 2qᵀz`, with H and q as built, is the stated loss, and
    preparation checks it against sparse scoring at two points.
  - MOPTA08: the Fortran parser was not exercised.
- **Report arithmetic.** The differences quoted in its text follow from its
  tables: 26.3 and 14.2 kg, 0.9 return, 3.28 and 1.00 kg, and 242.751 to
  239.080. 249 groups of eight are its 1,992 retries.

## Changes

1. **README.**
   - Python 3.11 to 3.13, as in `pyproject.toml`; `hashlib.file_digest`
     needs 3.11. It said 3.12.
   - PyKEP from PyPI, with conda-forge as an alternative.
   - The anchor-regeneration sentence now says that the stored files define
     the cases.
   - How `--raw` relates to the CEC functions and their rounding.
   - The license status of the CEC repository, which has no license file.
   - The DE and CR-FM-NES populations (31 and 32 at every dimension).
   - The reproducibility of the medians, and a link to this benchmark.
2. **Tests.** `test_high_dimensional.py` builds the dispatch scorer. It
   checks the scorer against the ported CEC functions and the repaired
   starts for feasibility. It then runs a 310-evaluation retry of every
   algorithm twice, which must repeat. These 11 tests run in the Python
   binding job of CI and are in the default `testpaths`. The other cases
   need downloads and are not tested.
3. **Documentation.**
   - This benchmark page, with the report unchanged.
   - The example and the benchmark in the book and the benchmark index.
   - A changelog entry that names the cases and the evidence.
4. **Selection advice.** From about a hundred variables, try CR-FM-NES and
   CMA-ES with `hansen_reference=true` first, with BiteOpt at `popsize=64`
   as a third baseline. This is now in:
   - [Choosing an optimizer](../../docs/choosing-an-optimizer.md#6-is-the-candidate-naturally-a-bounded-real-vector)
     and its quick reference;
   - [the algorithm portfolio](../../docs/algorithm-portfolio.md#the-high-dimensional-benchmark);
   - the CR-FM-NES and Hansen sections of
     [the optimizer guide](../../docs/optimizers.md);
   - `ai-context.md`.

## Limits

- The evidence archive that the report describes was not delivered. Only
  the rerun settings above are checked against code.
- MOPTA08 and CORT were not run here, so their numbers rest on the report.
- Three teams per setting resolve large differences only. A tie, such as
  Ant at the start policy or MOPTA08 between BiteOpt and the reference mode,
  is not evidence of equality.
- Each application has one budget. With longer runs, the ranking of CMA-ES
  in particular can change: on Humanoid both modes stop after eight
  generations, long before their first covariance refresh at about 41 to 43.
- Held-out locomotion returns sit well below training returns; the
  Humanoid DE teams scored 437 to 530 on the two training resets and 175 to
  331 on the 16 held-out resets.
