"""Run paired eight-core Case 4 retry teams against the public ask/tell APIs.

Needs Linux with eight free logical CPUs, both Python packages installed and
WIND_EXAMPLE_DIR set to examples/wind_farm of a checkout. Results append to
WIND_RESULTS (default teams.jsonl here); completed groups are skipped.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import time_ns

import numpy as np

sys.path.insert(0, str(Path(os.environ["WIND_EXAMPLE_DIR"]).resolve()))
from wind_farm import Case4, build_scorer, run_retry

HERE = Path(__file__).resolve().parent
LIBRARY = HERE / "case4.so"
CAP = 4960
ROOTS = 6
ARMS = list(itertools.product(("rust", "cpp", "python"), (False, True)))


def lane(backend, mode, seed):
    # Imports and the common incumbent are outside the timed interval.
    if backend == "rust":
        import fcmaes_rust
    elif backend == "cpp":
        from fcmaes import cmaescpp
    else:
        from fcmaes import cmaes
    farm = Case4(LIBRARY)
    x = farm.start()
    y = farm(x)
    print("ready", flush=True)
    if sys.stdin.read(1) != "1":
        raise RuntimeError("missing team start signal")
    begin = time_ns()
    result = run_retry(farm, x, y, backend, mode, seed, CAP)
    result["start_ns"] = begin
    result["end_ns"] = time_ns()
    print(json.dumps(result))


def team(backend, mode, seeds, cpus):
    workers = []
    try:
        for cpu, seed in zip(cpus, seeds, strict=True):
            workers.append(subprocess.Popen(
                ["taskset", "-c", str(cpu), sys.executable, __file__, "lane", backend,
                 str(int(mode)), str(seed)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
        for worker in workers:
            if worker.stdout.readline().strip() != "ready":
                _, error = worker.communicate(timeout=20)
                raise RuntimeError(error)
        for worker in workers:
            worker.stdin.write("1")
            worker.stdin.close()
            worker.stdin = None
        runs = []
        for worker in workers:
            output, error = worker.communicate(timeout=180)
            if worker.returncode:
                raise RuntimeError(error)
            runs.append(json.loads(output))
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    for seed, run in zip(seeds, runs, strict=True):
        assert run["seed"] == seed and run["population"] == (19 if mode else 31)
        assert 0 < run["evaluations"] <= CAP and run["evaluations"] % run["population"] == 0
    assert min(r["end_ns"] for r in runs) > max(r["start_ns"] for r in runs)
    winner = max(runs, key=lambda r: r["aep_gwh"])
    validation = Case4(LIBRARY).validate(winner["x"])
    assert abs(winner["aep_gwh"] - validation["full_aep_gwh"]) < 1e-8
    return {
        "backend": backend, "hansen_reference": mode, "aep_gwh": winner["aep_gwh"],
        "group_s": (max(r["end_ns"] for r in runs) - min(r["start_ns"] for r in runs)) / 1e9,
        "lanes": runs, "validation": validation, "budget": CAP, "winner_seed": winner["seed"],
    }


def main():
    if not LIBRARY.exists():
        build_scorer(HERE)
    output = Path(os.environ.get("WIND_RESULTS", HERE / "teams.jsonl"))
    completed = set()
    if output.exists():
        completed = {(r["root"], r["backend"], r["hansen_reference"])
                     for r in map(json.loads, output.read_text().splitlines())}
    cpus = sorted(os.sched_getaffinity(0))[:8]
    assert len(cpus) == 8
    labels = ARMS.copy()
    random.Random(37164).shuffle(labels)
    with output.open("a", buffering=1) as handle:
        for root in range(1, ROOTS + 1):
            seeds = [int(s) for s in np.random.SeedSequence(root).generate_state(8, dtype=np.uint64)]
            for offset in (0, 1, 5, 2, 4, 3):
                backend, mode = labels[(root - 1 + offset) % 6]
                if (root, backend, mode) in completed:
                    continue
                row = team(backend, mode, seeds, cpus)
                row["root"] = root
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                print(root, backend, mode, f"{row['aep_gwh']:.9f} GWh/year {row['group_s']:.3f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "lane":
        lane(sys.argv[2], bool(int(sys.argv[3])), int(sys.argv[4]))
    else:
        main()
