import ctypes as c

import numpy as np
from cases import CACHE, DOUBLE, scorer_path


class Mopta:
    def __init__(self):
        library = scorer_path("mopta")
        db = np.load(CACHE / "mopta.npz")
        self.x = db["start"]
        self.args = [
            np.ascontiguousarray(db[k])
            for k in [
                "xl",
                "xu",
                "fix",
                "mass",
                "gu",
                "sign",
                "ids",
                "weights",
                "betas",
                "coefs",
                "pointers",
                "spec",
                "keyi",
                "keyv",
            ]
        ]
        db.close()
        nk = len(self.args[-1])
        self.args += [nk, np.empty(nk)]
        self.out = np.empty(69)
        self.fun = c.CDLL(str(library)).eval_mopta
        ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.fun.argtypes = [DOUBLE, DOUBLE] + [
            ip if i in [6, 10, 12] else c.c_int if i == 14 else DOUBLE
            for i in range(16)
        ]
        self.fun.restype = None

    def raw(self, z):
        if z.shape != self.x.shape:
            raise ValueError("expected 124 normalized vehicle variables")
        self.fun(z, self.out, *self.args)
        return self.out

    def evaluate(self, z):
        y = self.raw(z)
        v = np.maximum(y[1:], 0)
        return y[0] + 200 * np.sum(v), y[0], max(v)

    def design(self, z):
        return {
            "normalized_vehicle_variables": z.tolist(),
            "constraints": self.raw(z)[1:].tolist(),
        }
