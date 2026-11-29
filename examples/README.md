# Native examples

`examples/` contains realistic but project-specific objectives such as GTOP,
Mazda, trading, jobshop, multi-UAV assignment, and Buckingham–Pi analysis.

| Directory | Role |
|---|---|
| [`../foundations/`](../foundations/) | standard academic suites, Lennard-Jones scaling, indicators, and seven compact lessons |
| `examples/` | realistic native objective implementations and executable examples |
| [`../tutorials/`](../tutorials/) | 22 complete simulator-in-the-loop experiment protocols |

See the [example guide](../docs/examples.md) for binaries, data, and commands.

The [IEA Wind Task 37 Case 4 example](wind_farm/README.md) uses the Python ask/tell
API with the public 81-turbine wake model. Both CMA-ES modes
start from the same feasible layout and use the same retry protocol.

The [high-dimensional examples](high_dimensional/README.md) compare Rust BiteOpt,
DE, CR-FM-NES and both CMA-ES modes on economic dispatch, vehicle mass,
Earth–Mars transfers, radiation fluence and MuJoCo locomotion (120–6,392 variables).
