# BiteOpt secondary optimizers on Aleksey Vaneev's test suites

An investigation of 29 November 2026 against commit `00110a32` asked whether
direct BiteOpt should follow upstream BiteOpt (`6f3a63a0`) and use
MiniBiteOpt instead of sequential Nelder–Mead as its second secondary
optimizer, after SpherOpt. It ran seven search configurations, the upstream
C++ among them, on the upstream test2, test3 (shifted and rotated), test4 and
NIST suites at the upstream budgets, then checked Cassini1 and Cassini2.

**The answer was no: SpherOpt and Nelder–Mead stay.** The investigation
delivered a patch that changes no search decision: SpherOpt stopped
allocating per step and keeps its rank weights. The review extended that to
Nelder–Mead. Both landed together; seeded runs make the same calls and
return the same results as before.

| Document | Content |
|---|---|
| [Review](REVIEW.md) | What was rerun and found when the patch was merged, and what the review changed |
| [Results](RESULTS.md) | The delivered investigation, unchanged |

## Raw evidence

The raw rows are not committed. They ship in the delivery archive:

| Archive | Bytes | SHA-256 | Files |
|---|---:|---|---:|
| `rust-biteopt-patch-and-benchmarks.zip` | 1,870,159 | `0e4a3213787fb0e40b42e018845e3504df467a6580cc89a00a32198043ba4ed7` | 43 |

[`evidence.sha256`](https://github.com/dietmarwo/fcmaes-rust/blob/main/benchmarks/biteopt-companions/evidence.sha256)
lists every file of the archive; check a copy with `sha256sum -c` from the
extracted directory. The list was made at import, because the archive
carries no list of its own.

The archive holds the patch, 17 CSV files with every run of the suite
comparisons, the timing and allocation probes and the GTOP checks, the
build and test logs, and the harness: a C++ bridge to the upstream test
functions, the Python drivers, the generator of the experimental Rust
variants and `mini.rs`, the Rust port of MiniBiteOpt used as an experiment
input. `research/REPRODUCE.md` lists the commands. The C++ bridge and
`mini.rs` are derived from upstream BiteOpt (MIT license, included as
`research/LICENSE-BiteOpt`); none of it is in this repository.

## Reproduce the review

`replay_digest` (an example of `fcmaes-core`) prints one digest line per
seeded run: a hash of every evaluated point and of the result. `bite` runs
480 short BiteOpt runs; `bite-long` runs 672 runs long enough for both
secondary optimizers to stall and restart. The example uses only the public
API, so copy it into a checkout that predates `bite-long`.

```bash
git worktree add ../fcmaes-before 00110a32
cp crates/fcmaes-core/examples/replay_digest.rs \
   ../fcmaes-before/crates/fcmaes-core/examples/
for tree in . ../fcmaes-before; do
  (cd "$tree" && cargo build --release --locked -p fcmaes-core --example replay_digest)
done
for kind in bite bite-long; do
  target/release/examples/replay_digest "$kind" > "after-$kind.txt"
  ../fcmaes-before/target/release/examples/replay_digest "$kind" > "before-$kind.txt"
  cmp "before-$kind.txt" "after-$kind.txt" && echo "$kind: same"
done
```
