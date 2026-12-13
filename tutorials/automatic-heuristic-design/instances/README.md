# Frozen dispatch inputs

Each scheduled trial fixes a synthetic day, an exact fleet, a solver seed and a start type. Cold and warm trials use the same repriced prior as the scoring denominator. Warm trials also give that plan to the solver. All days use capacity 500 and a fleet sized at one vehicle per ten customers. The cost sums nearest-integer Euclidean distances, including both depot legs.

| Profile | Train trials | Selection trials | Test trials | Customers per day |
|---|---:|---:|---:|---|
| Smoke | 2 | 2 | 2 | 40 |
| Quick | 8 | 8 | 12 | 40, 80, 160 |
| Study | 72 | 120 | 24 | 40, 80, 160, 320 |

Each partition has equal counts of cold and warm starts in every profile. Smaller profiles select rows of the study schedule in their original order. Train and selection each use four series in Quick, with two seeds per series. The study uses 24 separate series per development partition, with three seeds per training day and five per selection day. Quick uses six fresh test series. The study uses 12, spanning three layouts at four sizes. Each fresh day uses the same solver seed for its cold and warm trials.

## Provenance and checks

- [Train](train.json) and [selection](selection.json) preserve the complete Stage 6 schedules under `work/cross/{train,selection}/inputs/stage6-manifest.json` in the recovered `vrp-craft-followup-evidence.zip`. Repacking verifies each archived manifest and its instance, previous plan and repriced prior member hashes. The bundles preserve the instance and repriced plan texts, their SHA-256 digests, the exact fleet, original external IDs, solver seeds and reference costs. The archived results are unnecessary to reproduce the schedules.
- [Test](test.json) uses fresh generator seeds 4,900,000 through 4,911,000 in steps of 1,000 and solver seeds 49001 through 49012. The generator adapts the archive's crossed-dispatch geometry, complementary demand and history sweep at target utilizations of 86%, 91% and 97%. A history day and a scored day make each series. The scored day rotates through unchanged, drift, 5% churn and 15% churn. Departures are matched to equal-demand arrivals in ID order, then the prior is priced at current distances. No Stage 7 inputs or outcomes are used.
- At load time, the tutorial checks the embedded instance and repriced plan hashes for each scheduled day. It checks the number of nonempty tours, customer coverage, vehicle capacity and recomputed integer cost before using the prior. Rust embeds the bundles, so no additional input files or Python are required to run the experiment.

Regenerate the test bundle from the tutorial directory with Python 3.12.16 using the standard library. Pass the recovered ZIP only to repack the two historical development bundles as well.

```sh
python3 instances/generate.py
python3 instances/generate.py --archive /path/to/vrp-craft-followup-evidence.zip
sha256sum instances/train.json instances/selection.json instances/test.json
```

The adapted generator uses the [upstream MIT license](../vendor/ails-rust/LICENSE). These synthetic dispatch cases are engineering examples for reproducing the tutorial.
