"""Smoke tests for the dispatch cases, the only ones without downloads.

The unrepaired scorer must equal the CEC 2011 MATLAB functions fn_DED_5 and
fn_DED_10, and a short seeded retry of every algorithm must run, repeat and
keep a feasible schedule.
"""

import json
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="the native scorer is built on Linux"
)

from cases import CACHE, DATA, HERE, Dispatch  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def scorer():
    if not (CACHE / "dispatch.so").is_file():
        subprocess.run([sys.executable, "prepare.py", "dispatch"], cwd=HERE, check=True)


def cec_reference(units, schedule):
    """Total value and cost of fn_DED_5 / fn_DED_10 (Krishnanand K.R., Santanu Kumar Nayak)."""
    data = json.loads((DATA / f"dispatch{units}.json").read_text())
    pmin, pmax, a, b, c, e, f = np.asarray(data["data"], float).T
    ramp, loss_b = np.asarray(data["ramp"], float), np.asarray(data["loss"], float)
    ramp_weight = 1e5 if units == 5 else 1e3
    cost = penalty = 0.0
    previous = None
    for hour, x in enumerate(schedule):
        loss = x @ loss_b @ x
        if units == 5:
            loss = round(loss * 10000) / 10000
        balance = abs(data["demand"][hour] + loss - x.sum())
        capacity = np.sum(np.abs(x - pmin) - (x - pmin) + np.abs(pmax - x) - (pmax - x))
        ramps = 0.0
        if previous is not None:
            up = np.minimum(pmax, previous + ramp)
            down = np.maximum(pmin, previous - ramp)
            ramps = np.sum(np.abs(x - down) - (x - down) + np.abs(up - x) - (up - x))
        previous = x
        cost += np.sum(a * x**2 + b * x + c + np.abs(e * np.sin(f * (pmin - x))))
        penalty += 1e3 * balance + 1e3 * capacity + ramp_weight * ramps
    return cost + penalty, cost


@pytest.mark.parametrize("units", [5, 10])
def test_unrepaired_scorer_equals_cec_reference(units):
    model = Dispatch(units, repair=False)
    rng = np.random.default_rng(units)
    for _ in range(200):
        z = rng.random(model.x.size)
        merit, cost, _ = model.evaluate(z)
        schedule = np.asarray(model.design(z)["schedule_mw"])
        value, reference_cost = cec_reference(units, schedule)
        assert merit == pytest.approx(value, rel=1e-12)
        assert cost == pytest.approx(reference_cost, rel=1e-12)


@pytest.mark.parametrize("units", [5, 10])
def test_repaired_start_is_feasible(units):
    model = Dispatch(units, repair=True)
    merit, cost, violation = model.evaluate(model.x)
    assert violation <= 0.00015
    schedule = np.asarray(model.design(model.x)["schedule_mw"])
    assert cost == pytest.approx(cec_reference(units, schedule)[1], rel=1e-12)


@pytest.mark.parametrize(
    "algorithm", ["bite", "bite64", "de", "crfmnes", "cma", "cma-hansen", "cma-matched"]
)
def test_seeded_retry_repeats(algorithm):
    import run

    first, x = run.retry(18181, name="ded5", algorithm=algorithm, budget=310, raw=False)
    again, _ = run.retry(18181, name="ded5", algorithm=algorithm, budget=310, raw=False)
    assert first["evaluations"] == 310
    assert first["feasible"]
    assert first["score"] <= first["start_score"]
    assert {k: v for k, v in first.items() if k != "optimizer_cpu_s"} == {
        k: v for k, v in again.items() if k != "optimizer_cpu_s"
    }
    assert x.shape == (120,)
