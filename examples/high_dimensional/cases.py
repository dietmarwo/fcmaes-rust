"""The eight published instances share a normalized [0,1] search box."""

import ctypes
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CACHE = HERE / "cache"
DOUBLE = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


@dataclass(frozen=True)
class Case:
    dimension: int
    budget: int
    sigma: float
    metric: str
    maximize: bool = False
    tolerance: float = 0.0


CASES = {
    "ded5": Case(120, 4960, 0.12, "dispatch_cost", tolerance=0.00015),
    "ded10": Case(216, 4960, 0.12, "dispatch_cost", tolerance=0.00015),
    "mopta": Case(124, 1536, 0.055, "vehicle_mass", tolerance=1e-8),
    "mars50": Case(153, 1536, 0.045, "arrival_mass_kg", True, 1e-6),
    "mars100": Case(303, 1536, 0.045, "arrival_mass_kg", True, 1e-6),
    "cort": Case(418, 4960, 0.12, "fluence_loss"),
    "ant": Case(888, 384, 0.025, "episode_return", True),
    "humanoid": Case(6392, 256, 0.006, "episode_return", True),
}


def scorer_path(family):
    path = CACHE / f"{family}.so"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path.name}; run python prepare.py {family}")
    return path


class Dispatch:
    def __init__(self, units, repair):
        self.units = units
        self.repair = repair
        data = json.loads((DATA / f"dispatch{units}.json").read_text())
        self.params = [
            np.asarray(data[k], dtype=float) for k in ("data", "ramp", "demand", "loss")
        ]
        generators, _, demand, _ = self.params
        lower, upper = generators[:, 0], generators[:, 1]
        fraction = (demand - sum(lower)) / (sum(upper) - sum(lower))
        self.x = np.repeat(fraction, sum(upper > lower))
        self.schedule = np.empty((24, units))
        self.result = np.empty(3)
        self.dispatch = ctypes.CDLL(str(scorer_path("dispatch"))).dispatch
        self.dispatch.argtypes = [
            ctypes.c_int,
            DOUBLE,
            DOUBLE,
            DOUBLE,
            ctypes.c_int,
        ] + [DOUBLE] * 4
        self.dispatch.restype = None

    def evaluate(self, z):
        if z.shape != self.x.shape:
            raise ValueError(f"expected {self.x.size} dispatch coordinates")
        self.dispatch(
            self.units, z, self.result, self.schedule, self.repair, *self.params
        )
        cost, violation, merit = self.result
        return merit, cost, violation

    def design(self, z):
        self.evaluate(z)
        return {"schedule_mw": self.schedule.tolist()}


class Cort:
    def __init__(self):
        path = CACHE / "cort.npz"
        if not path.is_file():
            raise FileNotFoundError("run python prepare.py cort first")
        with np.load(path) as data:
            self.x, self.h, self.q = (data[k] for k in ("x", "H", "q"))

    def evaluate(self, z):
        loss = 1.0 + z @ self.h @ z - 2.0 * (self.q @ z)
        return loss, loss, 0.0

    def design(self, z):
        return {"fluence_mu": (100 * z).tolist()}


def load_case(name, raw=False):
    if name.startswith("ded"):
        return Dispatch(int(name[3:]), repair=not raw)
    if name.startswith("mars"):
        from mars import Mars

        return Mars(int(name[4:]), repair=not raw)
    if name == "cort":
        return Cort()
    if name == "mopta":
        from mopta import Mopta

        return Mopta()
    if name in ("ant", "humanoid"):
        from locomotion import Locomotion

        return Locomotion(name)
    raise ValueError(f"unknown case {name}")
