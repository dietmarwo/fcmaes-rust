# AILS-II routing engine snapshot

The MIT-licensed library comes from vrp-craft revision
`be55b6b35d1c0ba2e4bf06043146f5a1d4a43e92`. This snapshot contains the native
engine, exact-fleet dispatch and checker, and the original frozen Designed and
Tuned candidates. It replaces three tests' external fixture with a synthetic
in-memory instance. The vendored crate uses Rust 2024 with a Rust 1.88 minimum.
[Upstream revision](https://github.com/dietmarwo/vrp-craft/tree/be55b6b35d1c0ba2e4bf06043146f5a1d4a43e92)
· [MIT license](LICENSE)

The 31 historical `.ails` declarations and their provenance are byte-for-byte
copies of `overlay/benchmarks/followup/proposals/` from the recovered
`vrp-craft-experiments-patch.zip`, SHA-256
`34a63bc46b4cc7a9d071732a8b923462ae91cbfcefc015137a66fab9f253e008`.
The original Designed rule is proposal 0. The archive records the generator,
feature sets, rationale and hashes for proposals 1 through 31.
[Archive provenance](candidates/proposals/provenance.json)

Cargo compiles the bundled declarations with the upstream bounded postfix
grammar. The build hashes sources with the Rust `sha2` crate and emits the
fixed selector table. The `EngineConfig::selector_parameters` field carries
each proposal or hybrid's configuration into its solve. With the hybrid's
archived weights `[1.0, 0.9, 0.12, 0.06]`, it reproduces code30. Its terms,
in accumulation order, are negative anchor proximity, nonnegative removal
savings relative to depot distance, `log1p(demand)`, and seeded noise.
[Original code30 declaration](candidates/proposals/30-noisy-normalized-designed.ails)

For `Selector::Ddd`, `SelectorParameters::occupied_shells()` ports the
experiment patch's work accounting. It charges for scanned customers,
occupied shells, DDD jitter draws and removals, while retaining the same
physical radius, decay, priority queue and draw order. A work-cap rejection
uses the original fallback path and the original statistics.

To refresh the snapshot, compare the pinned library and candidate sources
with the proposed upstream revision, carry forward the solve-local selector
changes, and run `cargo test --locked -p ails-rust` from the tutorial root.
The tests cover the original controls, checker acceptance, proposal bounds,
code30 parity, selector isolation and work-cap accounting.
