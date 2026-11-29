# Five Rust optimizers on eight high-dimensional engineering and control instances

The measurements use fcmaes-rust commit `00110a32c58c73b14dfe65fc92a8185948e16959`. Three matched teams of eight independent retries were run per setting. In the main comparison each team keeps its best feasible result. For locomotion the training champion is selected first, then evaluated on 16 separate resets. The table reports the median of the three team scores.

## Solution quality

Lower is better for dispatch cost, MOPTA mass and CORT loss. Higher is better for Earth–Mars arrival mass in kilograms and for held-out locomotion return. The ordinary CMA and Hansen CMA columns use their native default populations. The extra active-CMA column uses Hansen's population size for that instance.

| Problem | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | 46,133.17 | 46,901.96 | 44,027.19 | 44,245.02 | 45,584.60 | 44,750.24 | 45,761.25 |
| CEC 10-unit dispatch | 1,047,064.51 | 1,047,929.78 | 1,041,272.35 | 1,045,263.20 | 1,043,787.50 | 1,043,626.19 | 1,044,696.76 |
| MOPTA08 vehicle mass | 242.75 | 242.94 | 247.95 | 244.82 | 242.75 | 243.61 | 239.08 |
| Earth–Mars, 50 segments | 1,192.26 | 1,200.73 | 1,199.54 | 1,197.11 | 1,170.82 | 1,186.44 | 1,204.01 |
| Earth–Mars, 100 segments | 1,186.10 | 1,201.07 | 1,189.05 | 1,191.98 | 1,177.73 | 1,181.71 | 1,202.07 |
| CORT TG119 | 0.14015 | 0.09413 | 0.42598 | 0.21496 | 0.07228 | 0.23021 | 0.08926 |
| MuJoCo Ant | 994.33 | 994.33 | 994.33 | 994.33 | 994.33 | 994.33 | 1,107.90 |
| MuJoCo Humanoid | — | 241.60 | 319.61 | 362.14 | 361.29 | 316.58 | 351.72 |

CORT gives a second example alongside the earlier wind-farm case where the reference mode helps. Its median loss was 0.07228, compared with 0.21496 for active CMA and 0.23021 for active CMA at the same population. On the feasible Earth–Mars transfers, active CMA retained 26.3 kg more at 50 segments and 14.2 kg more at 100 segments. At the largest dimension, the held-out Humanoid medians differed by just 0.9 return. Dimension alone would have picked the wrong mode on at least one of these applications.

Bite auto uses its native population of 9 + 3d. Bite 64 uses a 64-member population across all eight instances. On Humanoid, the eight main population buffers in a single auto-sized BiteOpt already require about 7.3 GiB before the auxiliary optimizers. That setting was omitted there. On Humanoid, Bite 64 and the two active-CMA configurations were executed in two waves of four. An eight-at-once active-CMA attempt lost two workers under memory pressure. It was discarded and the complete team rerun. All other teams ran eight at a time.

Changing BiteOpt from its automatic population to 64 reduced median MOPTA mass from 242.751 to 239.080 and CORT loss from 0.14015 to 0.08926. On the two transfer meshes, DE had the higher median arrival mass among the five native-population configurations. Bite 64 finished 3.28 kg and 1.00 kg above DE, respectively. For Ant the automatic population is 2,673 and the budget is 384. The capped population lets BiteOpt adapt within that budget. The automatic population and Hansen were effectively tied on MOPTA, separated by about 0.0013 mass units in median score.

## Paired comparisons

Each win count is out of three independent best-of-eight teams. The first winner column compares the five requested algorithms with native populations, using Bite 64 on Humanoid. Population sensitivities appear in the preceding table. Three teams give a screening result with limited precision for close rankings.

| Problem | Best median | Hansen beats active | Hansen beats matched active | Median winner finishes first |
| --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | CR | 0 | 1 | 3 |
| CEC 10-unit dispatch | CR | 3 | 1 | 3 |
| MOPTA08 vehicle mass | Bite-auto | 3 | 2 | 0 |
| Earth–Mars, 50 segments | DE | 0 | 0 | 3 |
| Earth–Mars, 100 segments | DE | 0 | 0 | 3 |
| CORT TG119 | Hansen | 3 | 3 | 3 |
| MuJoCo Ant | all five tied | 0 | 0 | — |
| MuJoCo Humanoid | CMA | 2 | 2 | 1 |

## Evaluation budgets and initialization

Both CMA modes and CR-FM-NES use the same per-coordinate initial scale on each task. All optimizers receive bounds [0,1] and the same problem-specific start. CMA and CR-FM-NES receive those coordinates directly. DE receives the same guess and sigma vector and uses its native initialization. BiteOpt uses its native initialization around the supplied guess. A common initial incumbent is checked once outside each retry budget. Only candidates actually evaluated count toward the cap, including candidates in an incomplete final batch. Such a batch is scored without a distribution update.

| Instance | Free coordinates | Candidates per retry | Sigma on [0,1] | CMA active λ | Hansen λ |
| --- | --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | 120 | 4960 | 0.12 | 31 | 18 |
| CEC 10-unit dispatch | 216 | 4960 | 0.12 | 31 | 20 |
| MOPTA08 vehicle mass | 124 | 1536 | 0.055 | 31 | 18 |
| Earth–Mars, 50 segments | 153 | 1536 | 0.045 | 31 | 19 |
| Earth–Mars, 100 segments | 303 | 1536 | 0.045 | 31 | 21 |
| CORT TG119 | 418 | 4960 | 0.12 | 31 | 22 |
| MuJoCo Ant | 888 | 384 | 0.025 | 31 | 24 |
| MuJoCo Humanoid | 6392 | 256 | 0.006 | 31 | 30 |

The Rust ask/tell entry points were used throughout. DE used 31 candidates per batch, CR-FM-NES used 32, and BiteOpt requested one candidate at a time. Rust Hansen uses its deterministic generation rule for basis refresh in this checkout. The eight retries use seeds 18181 + 3001 × group + 37 × retry. The Linux x86-64 host exposed nine logical CPUs and about 9.7 GiB of RAM. Each worker was pinned to one of eight CPUs. Rust ran in release mode. NumPy, OpenMP and Rayon were limited to one thread per worker.

## Time and algorithm overhead

Median elapsed seconds per eight-retry team include worker setup and scoring. Humanoid Bite 64 and both active-CMA columns include both waves in their elapsed time.

| Problem | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | 0.68 | 0.29 | 0.31 | 0.65 | 1.31 | 0.90 | 0.34 |
| CEC 10-unit dispatch | 0.77 | 0.29 | 0.33 | 2.04 | 4.39 | 2.96 | 0.34 |
| MOPTA08 vehicle mass | 5.20 | 7.16 | 9.80 | 11.27 | 11.17 | 8.58 | 10.18 |
| Earth–Mars, 50 segments | 1.22 | 1.82 | 1.35 | 1.40 | 1.83 | 2.27 | 1.43 |
| Earth–Mars, 100 segments | 1.61 | 1.96 | 1.75 | 3.04 | 5.52 | 2.79 | 1.86 |
| CORT TG119 | 1.81 | 0.70 | 0.89 | 12.15 | 32.93 | 12.96 | 0.95 |
| MuJoCo Ant | 10.96 | 108.33 | 172.20 | 203.08 | 160.57 | 186.64 | 189.70 |
| MuJoCo Humanoid | — | 14.43 | 15.19 | 61.36 | 62.73 | 71.41 | 56.83 |

Optimizer CPU microseconds per evaluated candidate. Within each team the eight CPU times for constructor, ask and tell, including Python–Rust binding overhead, are added and divided by actual calls. The table shows the median across the three teams. Objective evaluation, feasibility handling in the objective, holdout validation, process creation and outer Python bookkeeping are excluded from this measure.

| Problem | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | 14.76 | 1.84 | 6.30 | 68.34 | 188.17 | 107.02 | 7.93 |
| CEC 10-unit dispatch | 30.68 | 2.82 | 11.04 | 315.53 | 680.73 | 449.86 | 10.77 |
| MOPTA08 vehicle mass | 40.58 | 4.65 | 11.45 | 84.79 | 222.70 | 131.95 | 29.87 |
| Earth–Mars, 50 segments | 21.38 | 3.79 | 10.04 | 127.87 | 341.10 | 186.00 | 16.95 |
| Earth–Mars, 100 segments | 48.25 | 5.34 | 15.48 | 801.05 | 1,458.57 | 660.13 | 30.46 |
| CORT TG119 | 98.27 | 4.28 | 19.62 | 2,027.07 | 3,856.64 | 1,749.12 | 26.69 |
| MuJoCo Ant | 940.34 | 45.01 | 141.48 | 2,873.24 | 6,389.18 | 4,615.54 | 713.57 |
| MuJoCo Humanoid | — | 439.53 | 1,044.29 | 73,863.33 | 151,572.78 | 84,682.99 | 46,366.96 |

## Objectives and validation

**CEC 2011 dynamic dispatch.** The five-unit case has 120 free hourly set-points, network losses rounded to four decimal places and ramp limits. The ten-unit case has 216 free set-points and a tenth generator fixed at 55 MW. In the main experiment a common hourly repair adjusts the proposed outputs by a scalar shift, clips to the available unit and ramp limits, and solves the power balance where reachable. The published penalty ranks proposals. A feasible schedule must satisfy each physical constraint to 0.00015 MW. A separate NumPy implementation checked all team champions. A comparison using the original decision coordinates without repair is below. [CEC organizers’ data and MATLAB evaluator](https://github.com/P-N-Suganthan/CEC-2011--Real_World_Problems)

**MOPTA08.** We use the Jones 124-variable mass objective, its 68 inequalities, the archived start of mass 251.07059614 and bounds [0,1]. The search merit is mass plus 200 times the sum of positive published constraint values. The reported champion has maximum violation at most 1e-8. For throughput the evaluator precomputes shared Kriging distances from the original Fortran data. The original Linux binary checked every group winner, including all 68 constraints. [Jones and Anjos, Edinburgh DataShare](https://datashare.ed.ac.uk/items/0e859824-c4b5-464a-81cf-9f9aab77db32)

**Earth–Mars.** PyKEP 3.1.0 supplies the published Earth–Mars Sims–Flanagan model, with 1,500 kg initial mass, 0.6 N thrust, 3,000 s specific impulse and zero hyperbolic excess velocity at both endpoints. Free variables are departure epoch, arrival mass, flight time and three throttle components per segment. Each mesh has a shared feasible start. It was constructed by least squares on seven throttle knots. At that start we estimated a single finite-difference mismatch Jacobian. Each optimizer proposal gets the same five fixed corrections using its pseudoinverse and throttle clipping, followed by an independent final fitness call. Thus 1,536 optimizer evaluations use 9,216 native trajectory fitness calls per retry, plus one six-call starting check. One-time anchor preparation is excluded. Rankings use true arrival mass for scaled residuals at or below 1e-6. Every winning full trajectory was evaluated with a fresh PyKEP problem. The experiment measures refinement from these anchors, with the shared repair included. [ESA worked transfer](https://esa.github.io/pykep/notebooks/udp_sf_pl2pl.html)

**CORT TG119.** All five published dose matrices and all 418 beamlets are used. We defined a deterministic research objective on this phantom. Beamlet fluences have bounds 0–100 MU. The loss is mean squared deviation from 1 Gy on OuterTarget, plus mean squared dose on Core, plus 0.1 times mean squared dose on the remaining BODY voxels. Each term is normalized by its own voxel count. We precomputed the exact quadratic to accelerate scoring. Its best solutions were re-evaluated with the sparse dose matrices. An independent bounded L-BFGS-B run obtained **0.027949250**. The box first-order duality gap was 2e-07, bounding its distance to the minimum in objective units. The uniform start scored 0.500551711. [Original CORT dose data](https://gigadb.org/dataset/100110)

**MuJoCo.** We used Gymnasium 1.4.0, MuJoCo 3.3.7, Ant-v4 with contact forces enabled (111 observations × 8 actions) and Humanoid-v4 (376 × 17). Each policy is a bias-free linear map with weights in [-1,1], raw observations and actions clipped to the environment limits. Each fitness is the mean return over two fixed resets (8301 and 9419) at the normal 1,000-step horizon and termination rule. For each team's training winner we evaluated 16 disjoint seeds and checked the native rollout against Gymnasium itself. On Ant the budgets allow 12 full active-CMA generations or 16 Hansen generations. On Humanoid both modes finish eight generations. Their first default covariance/basis refreshes would require about 41–43 generations on that instance, so these Humanoid scores characterize early sampling and step-size adaptation. [Gymnasium MuJoCo environments](https://gymnasium.farama.org/environments/mujoco/)

## Unrepaired CEC objective

These teams ran with the same schedules, boxes, seeds and 4,960-candidate budget, passing each vector directly to the published penalty formula. Scores below are median best official penalized objectives, lower is better. For these rows the best penalized archive and best feasible archive were tracked separately.

| Problem | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DED-5-raw | 54,278.96 | 109,496.27 | 69,507.41 | 56,754.37 | 110,475.60 | 69,282.80 | 51,881.62 |
| DED-10-raw | 1,074,406.18 | 1,074,406.18 | 1,074,406.18 | 1,074,406.18 | 1,074,406.18 | 1,074,406.18 | 1,074,406.18 |

| Problem | Metric | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DED-5-raw | Retries producing a distinct feasible candidate / 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DED-5-raw | Retries with a feasible incumbent / 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DED-10-raw | Retries producing a distinct feasible candidate / 24 | 24 | 0 | 0 | 0 | 0 | 0 | 24 |
| DED-10-raw | Retries with a feasible incumbent / 24 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |

The five-unit direct search produced no feasible retry in this experiment. In the ten-unit case the starting schedule was feasible. DE, CR-FM-NES and both CMA modes retained it in every retry. BiteOpt proposed new feasible schedules very close to it. The much lower feasible costs in the main table were obtained with the common hourly repair.

## Direct PyKEP constraints

We repeated both mesh sizes with the box-bounded decision vector passed directly to PyKEP, the same feasible anchor and scalar search penalty, and one native trajectory fitness call per candidate. These runs separate the behavior of the black-box methods under seven equalities from their ability to refine feasible transfers with the shared correction.

| Problem | Metric | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mars-50-raw | Median feasible mass, kg | 1,143.65 | 1,143.65 | 1,143.65 | 1,143.65 | 1,143.65 | 1,143.65 | 1,143.65 |
| Mars-50-raw | Retries with a distinct feasible candidate / 24 | 24 | 0 | 0 | 0 | 0 | 0 | 24 |
| Mars-50-raw | Median team closest distinct residual | 2.7e-12 | 0.00015 | 0.0039 | 0.0041 | 0.005 | 0.0043 | 9.2e-13 |
| Mars-100-raw | Median feasible mass, kg | 1,164.90 | 1,164.90 | 1,164.90 | 1,164.90 | 1,164.90 | 1,164.90 | 1,164.90 |
| Mars-100-raw | Retries with a distinct feasible candidate / 24 | 6 | 0 | 0 | 0 | 0 | 0 | 24 |
| Mars-100-raw | Median team closest distinct residual | 8.2e-08 | 0.00012 | 0.0038 | 0.0035 | 0.0059 | 0.0034 | 4.1e-13 |

Without the five mismatch corrections, DE, CR-FM-NES and both CMA modes retained their starting transfers on both meshes. Bite 64 improved the median arrival mass by less than 0.001 kg on either mesh. Most of the practical improvement here depended on the feasible parameterization.

## Locomotion and feasibility detail

| Problem | Metric | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ant | Training return | 999.08 | 999.08 | 999.08 | 999.08 | 999.08 | 999.08 | 1,174.97 |
| Ant | Held-out return | 994.33 | 994.33 | 994.33 | 994.33 | 994.33 | 994.33 | 1,107.90 |
| Humanoid | Training return | — | 447.58 | 490.38 | 522.46 | 518.65 | 553.77 | 503.51 |
| Humanoid | Held-out return | — | 241.60 | 319.61 | 362.14 | 361.29 | 316.58 | 351.72 |

The shared zero-action policy averaged 994.33 on Ant and 206.73 on Humanoid on the 16 held-out seeds.

For Ant we also selected the best newly proposed policy from all eight retries, using training scores only and excluding the common start. These secondary scores show what each optimizer produced when retaining the zero-action incumbent would obscure differences. The archive includes the selected vectors, training scores and Gymnasium-verified returns for all 16 held-out resets. Where an original run stored the best new score alone, we replayed its selected seed and checked that it reproduced that training score before evaluating it on held-out seeds.

| Ant, best new policy | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | -11.60 | 890.22 | 872.16 | 898.66 | 855.67 | 865.22 | 1174.97 |
| heldout | -40.03 | 632.57 | 699.14 | 864.68 | 840.22 | 795.27 | 1107.90 |

The counts below give retries producing at least one feasible input distinct from the supplied starting input. The initial incumbent is excluded. A distinct input can map to the same phenotype under a repair.

| Problem | Bite auto | DE | CR-FM-NES | CMA false | CMA true | CMA false, matched λ | Bite 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CEC 5-unit dispatch | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| CEC 10-unit dispatch | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| MOPTA08 vehicle mass | 24 | 23 | 24 | 24 | 24 | 24 | 24 |
| Earth–Mars, 50 segments | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| Earth–Mars, 100 segments | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| CORT TG119 | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| MuJoCo Ant | 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| MuJoCo Humanoid | — | 24 | 24 | 24 | 24 | 24 | 24 |

Across the main comparisons, population controls, and direct-constraint checks, the campaign completed **249 groups**, **1,992 retries** and **5,558,016 optimizer candidate evaluations**. Repeated trajectory propagations, the common starting check and held-out episodes are reported separately from this count. The evidence archive includes all retry metrics and winning vectors, scorer checks, the two mesh anchors, and the scripts for reproducing the experiments.
