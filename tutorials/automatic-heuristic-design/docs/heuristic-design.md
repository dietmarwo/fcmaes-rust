# Designing a removal rule

A van drives from A through customer B to C. Its two legs cost 13 and 11. Going directly from A to C costs 9. Removing B saves 13 + 11 − 9 = 15 units at once. If another van can insert B for 7 units, the combined change is −8. A useful removal rule exposes opportunities like this without solving the entire routing problem for every possible removal.

## Read the controls first

Eight fixed policies serve as controls. The reports use these labels.

| Report label | Decision made during perturbation |
|---|---|
| `baseline` | AILS-II chooses its built-in sequential or geographically concentrated removal. No pluggable selector is called. |
| `seed` | The hand-written starting rule mixes successor walks and nearest-neighbor lists. |
| `pfd` | A probabilistic walk or rank-based choice uses frequency decay. In the reconstructed listing, frequency is initialized on each call. |
| `ddd` | A random anchor defines expanding distance shells. Demand, distance and a seeded random term order the customers inside a shell. |
| `en` | The neighborhood expands in steps of two distance units. Eligible customers are visited in internal-ID order within each shell. |
| `designed` | The earlier vrp-craft expression combines proximity, removal savings relative to depot distance and demand. |
| `ddd_occupied` | DDD with its default coefficients. The work guard is charged for the scan, occupied shells, draws and removals. |
| `code30` | A bounded score combines relative proximity, relative savings, demand and noise. The hybrid track starts from these coefficients. |

A removal request must list distinct eligible customers. It can fail, for example when a large quota exhausts a neighbor list or admits the depot. For the published selectors the engine can then substitute the first eligible internal IDs, which counts as a fallback. A fatal failure of a compiled design is scored as a missed trial. Baseline reports 0/0 because its own operator handles removal.

## Why tune a distance shell?

DDD removes customers shell by shell around a random anchor. Let an eligible stop have demand q and anchor distance d. A step s admits it at radius r. Its priority in that shell is

```text
r = s × max(1, ceil(d / s))
priority = demand_weight × q × decay^r / (d + offset) + noise_weight × U
```

U is a seeded random draw. The nearest occupied shell comes first, and the priority only orders customers inside the same shell. If each occupied shell has one member, a larger demand weight can leave the entire removal order unchanged.

The step decides who competes. Two stops at distances 15 and 16 enter different shells with s = 1 and the same shell with s = 16. The decay adds a subtler effect. Raising 0.9 to a large radius suppresses the demand term, so changing the unit of distance can alter the balance between demand and noise.

The numerical tracks search five coordinates.

| Coordinate | Bounds | Initial value | What changes |
|---|---:|---:|---|
| Exponent | −1 to 6 | 0 | Step equals 2 raised to the rounded coordinate |
| Decay | 0.8 to 1 | 0.9 | Rate at which the demand contribution disappears |
| Demand weight | 0 to 64 | 1 | Strength of the demand term |
| Noise weight | 0 to 3 | 1 | Randomness within a shell |
| Distance offset | 0.1 to 64 | 1 | Relative influence of near-zero distances |

The original work guard also counts empty radii. If the first neighbor is 4,000 units away, walking there one unit per step can exhaust the allowance, although a sorted implementation would jump straight to that neighbor. The occupied-shell variant does not charge for empty radii. Use `ddd_occupied` as the control for all five-coordinate searches. Comparing them only with `ddd` would mix the accounting change with the parameter tuning.

## The hybrid experiment

The archived proposal `30-noisy-normalized-designed.ails`, reported as `code30`, also uses a random anchor. Let d be the distance to the anchor, D the depot distance, S the nonnegative part of the immediate removal saving and q the demand. Its rank score is

```text
score = −w0 × d / max(1, d + D)
        + w1 × S / max(1, S + D)
        + w2 × log(1 + q)
        + w3 × U
```

Higher is preferred. The original weights are [1, 0.9, 0.12, 0.06]. BiteOpt can adjust them within [0, 2], [0, 2], [0, 0.5] and [0, 0.3]. Multiplying all weights by the same positive constant usually preserves the rank, so even continuous coefficients can produce broad plateaus.

The code track replays a frozen set of expressions. The hybrid track starts from a structure that earlier work on the development data had found to be strong, which is an advantage. To isolate the contribution of tuning, compare the hybrid with the unmodified `code30` on the same fresh days. A comparison with the code track alone cannot isolate the value of an AI agent.

## Try changing one thing

Run `cargo run --release --locked --example one_candidate`. Change `wider[0]` in `examples/one_candidate.rs` from 4 to 2 and run it again. Predict how many calls will fall back before you look at the score. Next, vary the demand weight while keeping the radius fixed. If the score never changes, examine shell occupancy and the scale of the decay term.

Next, [turn this simulation into a numerical objective](optimization.md).
