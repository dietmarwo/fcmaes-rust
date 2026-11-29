#!/usr/bin/env python3
"""Compare the Rust Hansen reference port with unmodified c-cmaes, run by run.

    python3 compare_upstream.py C_DRIVER RUST_TRACE [OUTPUT.json]

C_DRIVER is c_driver.c built against c-cmaes 4450d3d, RUST_TRACE the
`hansen_reference_trace` example of fcmaes-core. Every generation line of the
two programs must agree bit for bit, as must the final evaluation count and
stop code. The grid is fixed by the seed below.
"""
import collections
import itertools
import json
import random
import subprocess
import sys


def run(exe, args):
    out = subprocess.run([exe, *map(str, args)], capture_output=True, text=True,
                         timeout=600, check=True).stdout
    return out.strip().splitlines()


def compare(c_driver, rust_trace, args):
    c, r = run(c_driver, args), run(rust_trace, args)
    same = len(c) == len(r) and c[-1] == r[-1] and all(
        [float(v) for v in a.split()] == [float(v) for v in b.split()]
        for a, b in zip(c[:-1], r[:-1]))
    return dict(args=args, generations=(len(c) - 1, len(r) - 1), end=(c[-1], r[-1]), identical=same)


def cases():
    rng = random.Random(5)
    grid = []
    for n, fn, mode in itertools.product([2, 3, 5, 10, 20, 40], range(6), [0, 1, 2]):
        for seed in rng.sample(range(1, 2**31 - 2), 2):
            lam = rng.choice([0, 0, 12, 40])
            mu = rng.choice([0, 0, 3]) if (lam == 0 or lam >= 6) else 0
            gap = rng.choice([-1, -1, 0, 3])
            lb, ub = (-2.0, 3.0) if mode else (0.0, 0.0)
            x0 = rng.choice([0.5, 2.9, -1.95]) if mode else 0.5
            grid.append([n, lam, mu, seed, fn, mode, lb, ub, x0, 0.3 if mode != 2 else 0.2,
                         0 if n <= 10 else 30000, gap])
    for n in [80, 162]:
        for fn, mode in [(1, 2), (2, 1), (4, 2)]:
            grid.append([n, 0, 0, 37 + n, fn, mode, -1.0, 1.0, 0.9, 0.025, 6000, -1])
    # Termination tests the grid does not reach: TolUpX, condition limit, NoEffect.
    for n, seed in itertools.product([2, 5, 10], [3, 11, 29]):
        grid.append([n, 0, 0, seed, 6, 0, 0, 0, 0.5, 1e-3, 0, -1])
        grid.append([n, 0, 0, seed, 7, 0, 0, 0, 0.5, 0.3, 0, -1])
        grid.append([n, 0, 0, seed, 8, 0, 0, 0, 1e6 + 1, 0.3, 0, -1])
    return grid


def main():
    c_driver, rust_trace = sys.argv[1], sys.argv[2]
    results = [compare(c_driver, rust_trace, args) for args in cases()]
    summary = dict(
        runs=len(results),
        identical=sum(r["identical"] for r in results),
        generations=sum(r["generations"][0] for r in results),
        stop_codes=dict(sorted(collections.Counter(r["end"][0].split()[-1] for r in results).items())),
    )
    print(json.dumps(summary, indent=1))
    for r in results:
        if not r["identical"]:
            print("differs:", r)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as handle:
            json.dump(results, handle)
    return 0 if summary["identical"] == summary["runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
