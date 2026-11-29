# High-dimensional black-box optimization examples

Compare the Rust implementations of BiteOpt, DE, CR-FM-NES, active CMA-ES
and Hansen-reference CMA-ES on eight applications. A Python driver calls
the same Rust ask/tell API on every problem and scores the best feasible
candidate across independent retries. The
[high-dimensional benchmark](../../benchmarks/high-dimensional/README.md)
has the results of three teams per setting on all eight cases.

| Case | Application | Free variables | Evaluations per retry | Reported score |
|---|---|---:|---:|---|
| `ded5` | CEC 2011 five-generator dispatch | 120 | 4,960 | Minimize 24-hour generation cost |
| `ded10` | CEC 2011 ten-generator dispatch | 216 | 4,960 | Minimize 24-hour generation cost |
| `mopta` | MOPTA08 vehicle design | 124 | 1,536 | Minimize mass subject to 68 inequalities |
| `mars50` | Earth–Mars low-thrust transfer, 50 segments | 153 | 1,536 | Maximize feasible arrival mass in kg |
| `mars100` | Earth–Mars low-thrust transfer, 100 segments | 303 | 1,536 | Maximize feasible arrival mass in kg |
| `cort` | CORT TG119 phantom, five beams | 418 | 4,960 | Minimize quadratic fluence loss |
| `ant` | MuJoCo Ant-v4 linear policy | 888 | 384 | Maximize held-out episodic return |
| `humanoid` | MuJoCo Humanoid-v4 linear policy | 6,392 | 256 | Maximize held-out episodic return |

## Quick start

Use Linux, Python 3.11 to 3.13, a C++17 compiler and a Rust toolchain that
can build this checkout. In an active Python environment, run these commands from the
repository root. The dispatch example uses the included numerical inputs.

```sh
python -m pip install .
cd examples/high_dimensional
python prepare.py dispatch
python run.py ded5 --algorithms cma cma-hansen --budget 310 --retries 1
```

For a full comparison, run one case with its default evaluation budget.
The first command runs three teams per algorithm and writes one JSON record
per team. Each record includes the winning schedule and all eight retry
scores. The command prints the median team score for each algorithm.

```sh
python run.py ded5 --groups 3 --output ded5-teams.jsonl
python run.py ded10 --algorithms bite bite64 cma cma-matched cma-hansen --groups 3
```

For a numerical check, `python run.py ded5 --algorithms crfmnes` with defaults
returns a feasible dispatch cost of **44,057.9476107** across eight retries
on Linux x86-64. This is the first team, before taking a median across teams.
Runs are seeded: with `--groups 3` and all seven algorithms, the dispatch and
Earth–Mars medians of the benchmark are reproduced exactly (Linux x86-64,
GCC 13, Python 3.13).

`pytest` in this directory builds the dispatch scorer and checks it against
the CEC 2011 MATLAB functions, then runs a short seeded retry of every
algorithm twice. CI runs these tests.

## Prepare other cases

Run these commands in this directory. Each family loads its own dependencies.

```sh
python prepare.py mopta
python run.py mopta --groups 3
python prepare.py cort
python run.py cort --groups 3
```

The preparation script downloads the MOPTA08 or TG119 archive, verifies its
SHA-256 and caches the prepared model under `cache/`. For an offline run,
supply the published file with `python prepare.py mopta --archive /path/to/UNIX.zip`
or `python prepare.py cort --archive /path/to/TG119.zip`. Set `CXX` to choose
the compiler for the dispatch, MOPTA and locomotion evaluators.

For the Mars cases, install PyKEP 3.1.0 in the environment that has this
checkout's Rust binding. PyPI has Linux x86-64 wheels; conda-forge
(`conda install -c conda-forge pykep=3.1.0`) works as well. The two feasible
starting transfers and their repair matrices are included as text. Still in
the example directory, run

```sh
python -m pip install pykep==3.1.0
python run.py mars50 --groups 3
python run.py mars100 --groups 3
```

For the control cases, use the pinned Gymnasium and MuJoCo Python packages.
Rebuild the native rollout scorer when moving to a different environment.

```sh
python -m pip install 'gymnasium[mujoco]==1.4.0' 'mujoco==3.3.7'
python prepare.py locomotion
python run.py ant --groups 3
python run.py humanoid --groups 3
```

## Scoring and population settings

The default is one team of eight retries. Each retry uses the same initial
design, evaluates it once outside the budget, then scores up to the stated
number of optimizer proposals. A partial final generation counts toward the
cap. Only complete generations are passed to `tell`. Every algorithm uses
seed `18181 + 3001 * group + 37 * retry` by default. DE and CR-FM-NES run
with their library populations, 31 and 32, at every dimension. Use `--seed`, `--groups`,
`--retries`, `--workers` and `--budget` to vary these settings independently.

`cma` uses active CMA-ES (`hansen_reference=False`). `cma-hansen` enables
the Hansen-reference strategy, including its default population. Use
`cma-matched` for active CMA-ES at the same population as `cma-hansen`.
`bite` uses the automatic population and one candidate per ask. `bite64`
caps the population at 64. Humanoid defaults to `bite64` because the automatic
population is 19,185 at this dimension. On Humanoid, BiteOpt and active CMA
default to four concurrent processes for eight retries to limit peak memory.
Set `--workers 8` to run them simultaneously on a machine with enough RAM.

For constrained cases the optimizer minimizes a scalar merit. Each retry
archives its best feasible objective or, until it finds a feasible point,
the smallest violation. The team reports that objective in its physical
direction. `best_merit` is the smallest penalized value observed, including
the start. The median uses feasible teams and reports their count.
`optimizer_us_per_eval` sums process CPU time in the constructors and in
ask/tell, including binding overhead, and divides by evaluated candidates.
`wall_s` measures the entire retry team through collection of the winner
candidates. Both metrics exclude held-out replay.

## Objectives and data

**Dispatch.** The two JSON files contain the demand, generator bounds, valve-point
cost coefficients, symmetric ramps and transmission-loss coefficients from the
CEC 2011 MATLAB examples by Krishnanand K.R. and Santanu Kumar Nayak. The
ten-unit case fixes its tenth generator at 55 MW each hour. The default
decoder shifts hourly set-points within ramp and box limits to meet demand
and rounded network losses. The feasibility tolerance is 0.00015 MW. Use
`--raw` for the original box coordinates and penalty: the merit then equals
the total value of the organizers' `fn_DED_5` and `fn_DED_10`. Their
`MY_FUNCTION` also rounds every generation to four decimals before scoring.
The example does not. On 3,002 sampled feasible repaired schedules, that
rounding added at most 2.4 to the penalty, against costs near 44,000 and
1,040,000. The source repository has no license file; the two JSON
files hold only the published test-system data credited above.
[CEC 2011 source archive](https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems/tree/acdf8b42545094c301209cb7341a97c3010be46b)

**MOPTA08.** The example reads the published Fortran model coefficients and
the feasible start (mass 251.07059614) from the UNIX archive. Its in-process
evaluator reuses distances shared by the Kriging models. The search adds
200 times the sum of positive constraints to mass. The reported design
satisfies a maximum violation of at most 1e-8 when marked feasible.
[Jones and Anjos, Edinburgh DataShare](https://doi.org/10.7488/ds/7894)

**Earth–Mars.** PyKEP evaluates the Sims–Flanagan leg with zero endpoint excess
velocities, 1,500 kg departure mass, 0.6 N thrust and 3,000 s specific impulse.
Each attempt gets five fixed-Jacobian corrections plus one final trajectory
evaluation. The maximum scaled constraint residual for a feasible transfer
is 1e-6. With `--raw`, PyKEP evaluates each proposal directly once.
`python mars.py regenerated-anchors` builds anchors of the same construction
in that directory. Its least-squares system has 22 unknowns and seven
equations, so the feasible point it reaches depends on the SciPy and BLAS
build: with SciPy 1.18.1 the 50-segment start has 1,143.588 kg against the
stored 1,143.652 kg. The stored files define the cases.
[ESA PyKEP transfer example](https://esa.github.io/pykep/notebooks/udp_sf_pl2pl.html)

**CORT TG119.** Each variable is a beamlet fluence between 0 and 100 MU.
The example objective sums the mean squared deviation of OuterTarget from
1 Gy, the mean squared Core dose and 0.1 times the mean squared dose to the
remaining BODY voxels. Preparation builds a quadratic form from the five
published dose matrices and checks it against direct sparse scoring.
[Craft et al., CORT phantom dataset](https://doi.org/10.5524/100110)

**MuJoCo.** A bias-free linear policy maps the raw observation to clipped
actuator commands. Ant enables contact forces (8 × 111 weights) and Humanoid
uses 17 × 376 weights. Search ranks the mean return on reset seeds 8301 and
9419. Each team then replays only its training winner on 16 disjoint reset
seeds, using up to 1,000 steps per episode. The example verifies every
held-out return against Gymnasium's step loop and uses their mean as that
team's reported score. [Gymnasium MuJoCo environments](https://gymnasium.farama.org/environments/mujoco/)
