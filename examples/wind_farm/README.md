# IEA Wind Task 37 Case 4

Place 81 turbines within the five Borssele lease parcels and maximize annual
energy production (AEP). The search moves 162 normalized coordinates. The
example projects turbines into the lease union, repairs turbine spacing, and
penalizes layouts with residual spacing violations. The Gaussian-wake scorer
uses the published wind-direction and wind-speed probabilities. Each retry
starts from the published feasible layout at approximately 2,851.095 GWh/year
and retains it as its incumbent.

## Run the example

From a checkout, install the matching `fcmaes-rust` build and run:

```sh
python examples/wind_farm/wind_farm.py
python examples/wind_farm/wind_farm.py --hansen-reference
```

The example uses `fcmaes_rust.ACMA` for ask/tell and compiles the bundled
Case 4 evaluator with a C++17 compiler on Linux or macOS. Set `CXX` to
choose the compiler. The default uses eight independent retries in eight
processes, each with a cap of 4,960 objective calls. The serial quick
check uses `--budget 310 --retries 1 --workers 1`. Use `--seed` to
reproduce the group and `--library` to reuse a compiled evaluator.

Active CMA-ES is the default. `--hansen-reference` uses the Rust Hansen
reference strategy, which selects 19 offspring on this 162-variable
problem. The script evaluates only whole populations that fit its cap.
The output contains the winning AEP, physical turbine coordinates,
minimum spacing, and lease validity. The winner is checked using the
complete untruncated wake calculation.

## Data source

The checked-in numeric inputs come from the public supplement to Thomas et
al., *A comparison of eight optimization methods applied to a wind farm
layout optimization problem* (Wind Energy Science, 2023). They include the
lease polygons, base layout, wind rose, and speed probabilities. The
scorer is a numerical implementation of the published Gaussian wake and
turbine power models. Input file names and SHA-256 values are recorded in
[`data/input-sha256.json`](data/input-sha256.json).
[Public supplement at revision 41d7290](https://github.com/jaredthomas68/thomas2022-8-opt-algs-wflop/tree/41d7290b8cc9bf3d90b25d844312f4790037806d)

The input files credit the lease geometry to Sebastian Sanchez and Erik
Quaeghebeur (adapted from Borssele III and IV, modified by N. F. Baker for
case study 4) and define the wind resource and turbine in the IEA Wind
Task 37 plant ontology. The supplement has no license file; its Zenodo
archive ([10.5281/zenodo.7125349](https://doi.org/10.5281/zenodo.7125349))
is marked "Other (Open)" without further terms. The article
([10.5194/wes-8-865-2023](https://doi.org/10.5194/wes-8-865-2023)) is
published under CC BY 4.0. Cite it when you report results on this case.
With the published Python model of the supplement, the starting layout
scores 2,851.095027 GWh/year, as in this evaluator.
