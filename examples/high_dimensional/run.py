"""Compare Rust optimizers on one high-dimensional application using matched independent retries."""

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

# Each retry uses one core. Set before importing NumPy and the Rust extension.
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from cases import CASES, load_case
from fcmaes_rust import ACMA, CRFMNES, DE, Bite

ALGORITHMS = ("bite", "de", "crfmnes", "cma", "cma-hansen", "bite64", "cma-matched")


def make_optimizer(algorithm, start, sigma, seed, budget):
    dim = start.size
    low, high, scale = np.zeros(dim), np.ones(dim), np.full(dim, sigma)
    if algorithm in ("bite", "bite64"):
        return Bite(
            start,
            low,
            high,
            popsize=64 if algorithm == "bite64" else 0,
            batch_size=1,
            seed=seed,
            max_evaluations=budget,
        )
    if algorithm == "de":
        return DE(dim, low, high, start, scale, [], seed=seed)
    if algorithm == "crfmnes":
        return CRFMNES(start, low, high, sigma, seed=seed, normalize=False)
    population = 4 + int(3 * math.log(dim)) if algorithm == "cma-matched" else None
    return ACMA(
        start,
        low,
        high,
        scale,
        popsize=population,
        normalize=False,
        seed=seed,
        hansen_reference=algorithm == "cma-hansen",
        max_evaluations=budget,
    )


def rank(loss, violation, tolerance):
    return (0, loss) if violation <= tolerance else (1, violation)


def retry(seed, *, name, algorithm, budget, raw):
    spec = CASES[name]
    model = load_case(name, raw)
    start = model.x
    if start.shape != (spec.dimension,):
        raise ValueError(f"expected {spec.dimension} free variables, got {start.shape}")
    best_merit, best_loss, best_v = model.evaluate(start)
    start_loss = best_loss
    best_rank = rank(best_loss, best_v, spec.tolerance)
    best_x = start.copy()
    tick = time.process_time()
    state = make_optimizer(algorithm, start, spec.sigma, seed, budget)
    optimizer_cpu = time.process_time() - tick
    calls = updates = 0
    stop = 0
    while calls < budget:
        tick = time.process_time()
        batch = state.ask()
        optimizer_cpu += time.process_time() - tick
        if batch is None or len(batch) == 0:
            raise RuntimeError(f"{algorithm} returned an empty population")
        scores = []
        for z in batch[: budget - calls]:
            merit, loss, violation = model.evaluate(z)
            if not np.isfinite((merit, loss, violation)).all():
                raise ValueError(f"{name} returned a non-finite score")
            scores.append(merit)
            best_merit = min(best_merit, merit)
            candidate_rank = rank(loss, violation, spec.tolerance)
            if candidate_rank < best_rank:
                best_rank, best_loss, best_v, best_x = (
                    candidate_rank,
                    loss,
                    violation,
                    z.copy(),
                )
        calls += len(scores)
        if len(scores) < len(batch):
            break
        values = np.asarray(scores)
        tick = time.process_time()
        stop = state.tell(values)
        optimizer_cpu += time.process_time() - tick
        updates += 1
        if stop < 0:
            raise RuntimeError(f"{algorithm}.tell returned {stop}")
        if stop:
            break
    sign = -1 if spec.maximize else 1
    return {
        "seed": seed,
        "score": float(sign * best_loss),
        "start_score": float(sign * start_loss),
        "best_merit": float(best_merit),
        "violation": float(best_v),
        "feasible": bool(best_rank[0] == 0),
        "evaluations": calls,
        "updates": updates,
        "stop": int(stop),
        "optimizer_cpu_s": optimizer_cpu,
    }, best_x


def run_team(args, algorithm, group, output):
    spec = CASES[args.case]
    seeds = [args.seed + 3001 * group + 37 * index for index in range(args.retries)]
    budget = args.budget or spec.budget
    solve = partial(
        retry, name=args.case, algorithm=algorithm, budget=budget, raw=args.raw
    )
    workers = min(args.workers or 8, args.retries)
    if (
        args.workers is None
        and args.case == "humanoid"
        and algorithm in ("bite", "bite64", "cma", "cma-matched")
    ):
        workers = min(workers, 4)
    begin = time.perf_counter()
    if workers == 1:
        runs = [solve(seed) for seed in seeds]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            runs = list(pool.map(solve, seeds))
    wall = time.perf_counter() - begin
    sign = -1 if spec.maximize else 1
    winner, z = min(
        runs,
        key=lambda pair: rank(
            sign * pair[0]["score"], pair[0]["violation"], spec.tolerance
        ),
    )
    rows = [row for row, _ in runs]
    calls = sum(row["evaluations"] for row in rows)
    report = {
        "case": args.case,
        "algorithm": algorithm,
        "group": group,
        "raw": args.raw,
        "budget": budget,
        "workers": workers,
        "metric": spec.metric,
        "winner": winner,
        "total_evaluations": calls,
        "best_merit": min(row["best_merit"] for row in rows),
        "wall_s": wall,
        "optimizer_us_per_eval": 1e6
        * sum(row["optimizer_cpu_s"] for row in rows)
        / calls,
    }
    policy = args.case in ("ant", "humanoid")
    if output or policy:
        model = load_case(args.case, args.raw)
    if policy:
        report.update(model.heldout(z))
    print(json.dumps(report, allow_nan=False), flush=True)
    if output:
        output.write(
            json.dumps(
                dict(
                    report,
                    retries=rows,
                    normalized_x=z.tolist(),
                    design=model.design(z),
                ),
                allow_nan=False,
            )
            + "\n"
        )
        output.flush()
    return report


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=CASES)
    cli.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        help="default: bite (bite64 on Humanoid), de, crfmnes, cma, cma-hansen",
    )
    cli.add_argument(
        "--budget",
        type=positive,
        help="candidate evaluations per retry (case-specific default)",
    )
    cli.add_argument("--retries", type=positive, default=8)
    cli.add_argument(
        "--workers", type=positive, help="concurrent retry processes (default up to 8)"
    )
    cli.add_argument(
        "--groups", type=positive, default=1, help="independent best-of-retries teams"
    )
    cli.add_argument("--seed", type=int, default=18181, help="first retry seed")
    cli.add_argument(
        "--raw",
        action="store_true",
        help="disable the common dispatch or trajectory repair",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="write team designs and retry scores to a new JSONL file",
    )
    args = cli.parse_args()
    if args.raw and not args.case.startswith(("ded", "mars")):
        cli.error("--raw applies to dispatch and Mars")
    if (
        args.seed < 0
        or args.seed + 3001 * (args.groups - 1) + 37 * (args.retries - 1) >= 2**32
    ):
        cli.error("all generated seeds must fit in an unsigned 32-bit integer")
    algorithms = args.algorithms or [
        "bite64" if args.case == "humanoid" else "bite",
        *ALGORITHMS[1:5],
    ]
    with args.output.open("x") if args.output else nullcontext() as output:
        for alg in algorithms:
            teams = [run_team(args, alg, g, output) for g in range(args.groups)]
            feasible = [
                r.get("heldout_mean", r["winner"]["score"])
                for r in teams
                if r["winner"]["feasible"]
            ]
            print(
                json.dumps(
                    {
                        "case": args.case,
                        "algorithm": alg,
                        "teams": len(teams),
                        "feasible_teams": len(feasible),
                        "median_feasible_score": statistics.median(feasible)
                        if feasible
                        else None,
                    }
                )
            )


if __name__ == "__main__":
    main()
