from pathlib import Path

import numpy as np
import pykep as pk

DATA = Path(__file__).resolve().parent / "data"


def problem(n):
    def planet(name):
        return pk.planet_to_keplerian(
            pk.planet(pk.udpla.jpl_lp(body=name)), when=pk.epoch(5000)
        )

    return pk.trajopt.sf_pl2pl(
        pls=planet("EARTH"),
        plf=planet("MARS"),
        ms=1500,
        mu=pk.MU_SUN,
        max_thrust=0.6,
        veff=3000 * pk.G0,
        t0_bounds=[7360.0, 8300.0],
        tof_bounds=[100.0, 350.0],
        mf_bounds=[1000.0, 1500.0],
        vinfs=0,
        vinff=0,
        nseg=n,
        cut=0.6,
        mass_scaling=1500.0,
        r_scaling=pk.AU,
        v_scaling=pk.EARTH_VELOCITY,
        with_gradient=False,
    )


class Mars:
    """Sims–Flanagan transfer with an optional fixed-Jacobian feasible-start repair."""

    def __init__(self, n, repair=True, load_anchor=True):
        self.u = problem(n)
        self.n = n
        self.repair = repair
        self.lo, hi = np.asarray(self.u.get_bounds())
        self.free = hi > self.lo
        self.width = hi[self.free] - self.lo[self.free]
        if load_anchor:
            anchor = np.loadtxt(DATA / f"mars{n}.txt")
            self.x = anchor[:, 0].copy()
            self.Ji = np.ascontiguousarray(anchor[:, 1:])

    def real(self, z):
        x = self.lo.copy()
        x[self.free] += self.width * z
        return x

    def raw(self, z):
        return self.u.fitness(self.real(z))

    def clamp(self, z):
        z = np.clip(z, 0, 1)
        th = 2 * z[2:-1].reshape(-1, 3) - 1
        th /= np.maximum(1, np.linalg.norm(th, axis=1))[:, None]
        z[2:-1] = 0.5 * (1 + th.ravel())
        return z

    def decoded(self, z):
        if not self.repair:
            return z.copy()
        z = self.clamp(z)
        for _ in range(5):
            z = self.clamp(z - self.Ji @ self.raw(z)[1:8])
        return z

    def design(self, z):
        return {"pykep_decision_vector": self.real(self.decoded(z)).tolist()}

    def evaluate(self, z):
        z = self.decoded(z)
        f = self.raw(z)
        v = max(abs(f[1:8]).max(), f[8:].max(), 0.0)
        mass = -f[0] * 1500
        return (
            -mass + 2e5 * np.linalg.norm(f[1:8]) + 2e5 * sum(np.maximum(f[8:], 0)),
            -mass,
            v,
        )


def prepare(n, output):
    from scipy.optimize import least_squares

    m = Mars(n, load_anchor=False)
    t = (np.arange(n) + 0.5) / n
    knots = np.linspace(0, 1, 7)
    base = np.random.default_rng(261).uniform(-0.15, 0.15, (7, 3))

    def to_z(a):
        ctrl = a[1:].reshape(-1, 3)
        th = np.stack([np.interp(t, knots, ctrl[:, i]) for i in range(3)], axis=1)
        return np.r_[(7452 - 7360) / 940, a[0], 0.5 + 0.5 * th.ravel(), 0.96]

    def errors(a):
        return m.raw(to_z(a))[1:8]

    r = least_squares(
        errors,
        np.r_[0.32, base.ravel()],
        bounds=(np.r_[0.01, np.full(21, -0.88)], np.r_[0.95, np.full(21, 0.88)]),
        max_nfev=400,
        gtol=1e-14,
        xtol=1e-14,
        ftol=1e-14,
    )
    x = to_z(r.x)
    res = m.raw(x)
    assert max(abs(res[1:8])) < 1e-7 and max(res[8:]) < 1e-8, (r.message, res)
    eps = 1e-6
    J = np.stack(
        [
            (m.raw(x + e)[1:8] - m.raw(x - e)[1:8]) / (2 * eps)
            for e in eps * np.eye(len(x))
        ],
        axis=1,
    )
    weight = np.ones(len(x))
    weight[0] = 0.025
    weight[-1] = 0.1
    weight[1] = 0.15
    Ji = weight[:, None] * np.linalg.pinv(J * weight)
    np.savetxt(
        output / f"mars{n}.txt",
        np.column_stack((x, Ji)),
        fmt="%.17g",
        header="normalized start, then seven columns of the weighted mismatch pseudoinverse",
    )
    print(n, "start mass", -res[0] * 1500, "max eq", max(abs(res[1:8])), flush=True)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(
        description="Regenerate the two feasible starting transfers."
    )
    cli.add_argument(
        "output", type=Path, help="directory for the regenerated anchor files"
    )
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for segments in (50, 100):
        prepare(segments, args.output)
