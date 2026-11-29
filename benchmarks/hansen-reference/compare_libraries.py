#!/usr/bin/env python3
"""Ask/tell fast-cma-es and fcmaes-rust in Hansen reference mode, side by side.

    python3 compare_libraries.py

Needs both packages, `fcmaes` (vendored c-cmaes behind ACMA_C) and
`fcmaes_rust` (the Rust port), installed in one environment. ACMA_C derives
its native seed from `rg`; the same value goes to fcmaes_rust. Every asked
population and every stop code must agree exactly.
"""
import collections
import itertools
import json
import math
import random
import sys

import numpy as np
from scipy.optimize import Bounds

import fcmaes_rust
from fcmaes.cmaescpp import ACMA_C


def objective(k, x):
    n = len(x)
    if k == 0: return float(np.sum((x - 0.3) ** 2))
    if k == 1: return float(np.sum(1e6 ** (np.arange(n) / max(1, n - 1)) * x * x))
    if k == 2: return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    if k == 3: return float(10 * n + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))
    if k == 4: return float(np.sum((x - 4) ** 2))
    if k == 5: return float(math.floor(4 * np.sum(x * x)))
    if k == 6: return float("nan") if x[0] > 0.8 else float(np.sum(x * x))  # non-finite values
    if k == 7: return float(np.sum(x))                                        # TolUpX
    if k == 8: return float(np.sum(1e14 ** (np.arange(n) / max(1, n - 1)) * x * x))  # condition
    if k == 9: return float(1e30 * np.sum((x - 1e6) ** 2))                    # NoEffect
    raise ValueError(k)


def run(opt, k, cap):
    trace, stop, evaluations = [], 0, 0
    while stop == 0 and evaluations < cap:
        xs = np.asarray(opt.ask())
        stop = opt.tell(np.asarray([objective(k, row) for row in xs]))
        evaluations += len(xs)
        trace.append(xs)
    return trace, stop


def pair(n, k, bounded, normalize, key, lam, gap, guess, sigma, cap):
    seed = int(np.random.default_rng(key).uniform(0, 2**32 - 1))
    lower = np.full(n, -2.0) if bounded else np.empty(0)
    upper = np.full(n, 3.0) if bounded else np.empty(0)
    popsize = dict(popsize=lam) if lam else {}
    cpp = ACMA_C(n, bounds=Bounds(lower, upper) if bounded else None, x0=guess,
                 input_sigma=sigma, rg=np.random.default_rng(key), normalize=normalize,
                 update_gap=gap, hansen_reference=True, **popsize)
    rust = fcmaes_rust.ACMA(guess, lower, upper, sigma, seed=seed, normalize=normalize,
                            update_gap=gap, hansen_reference=True, **popsize)
    (tc, sc), (tr, sr) = run(cpp, k, cap), run(rust, k, cap)
    same = sc == sr and len(tc) == len(tr) and all(np.array_equal(a, b) for a, b in zip(tc, tr))
    return dict(case=[n, k, bounded, normalize, key, lam, gap], generations=len(tc),
                stop=(sc, sr), identical=same)


def main():
    rng = random.Random(17)
    results = []
    for n, k, bounded, normalize in itertools.product([2, 5, 13, 40], range(7), [False, True], [False, True]):
        if normalize and not bounded:
            continue
        guess = np.minimum(0.5 + 0.13 * np.arange(n), 2.9 if bounded else 1e9)
        sigma = 0.25 * (1 + 0.1 * (np.arange(n) % 3))
        results.append(pair(n, k, bounded, normalize, rng.randrange(1, 2**31),
                            rng.choice([0, 0, 9, 30]), rng.choice([-1, -1, 0, 4]),
                            guess, sigma, 4000 if n > 5 else 100000))
    for k, (x0, s0) in {7: (0.5, 1e-3), 8: (0.5, 0.3), 9: (1e6 + 1, 0.3)}.items():
        for n, key in itertools.product([2, 5, 10], [3, 11, 29]):
            results.append(pair(n, k, False, True, key, 0, -1, np.full(n, x0), np.full(n, s0), 100000))
    summary = dict(runs=len(results), identical=sum(r["identical"] for r in results),
                   generations=sum(r["generations"] for r in results),
                   stop_codes=dict(sorted(collections.Counter(r["stop"][0] for r in results).items())))
    print(json.dumps(summary, indent=1))
    for r in results:
        if not r["identical"]:
            print("differs:", r)
    return 0 if summary["identical"] == summary["runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
