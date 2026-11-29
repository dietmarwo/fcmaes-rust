import ctypes as c

import gymnasium as gym
import mujoco
import numpy as np
from cases import DOUBLE, scorer_path


class Locomotion:
    def __init__(self, name):
        if (gym.__version__, mujoco.__version__) != ("1.4.0", "3.3.7"):
            raise ValueError(
                "install gymnasium==1.4.0 and mujoco==3.3.7 for these v4 models"
            )
        self.ant = name == "ant"
        self.env = gym.make(
            name.title() + "-v4", **({"use_contact_forces": True} if self.ant else {})
        )
        self.u = self.env.unwrapped
        self.shape = (
            self.env.action_space.shape[0],
            self.env.observation_space.shape[0],
        )
        if self.shape != ((8, 111) if self.ant else (17, 376)):
            raise ValueError(
                f"unexpected MuJoCo action and observation dimensions {self.shape}"
            )
        self.x = np.full(np.prod(self.shape), 0.5)
        lib = c.CDLL(str(scorer_path("locomotion")))
        self.roll = lib.rollout
        self.roll.argtypes = [c.c_void_p, c.c_void_p, DOUBLE, c.c_int, c.c_int]
        self.roll.restype = c.c_double
        self.action = lib.action
        self.action.argtypes = [DOUBLE, DOUBLE, c.c_int, c.c_int, DOUBLE, DOUBLE]
        self.action.restype = None

    def episode(self, w, seed, horizon=1000):
        if w.shape != self.x.shape:
            raise ValueError(f"expected {self.x.size} policy weights")
        self.env.reset(seed=seed)
        return self.roll(
            self.u.model._address, self.u.data._address, w, int(self.ant), horizon
        )

    def values(self, z, seeds, horizon=1000):
        w = np.ascontiguousarray(2 * z - 1)
        return np.array([self.episode(w, s, horizon) for s in seeds])

    def evaluate(self, z):
        value = -np.mean(self.values(z, [8301, 9419]))
        return value, value, 0.0

    def compare(self, z, seed, horizon):
        w = 2 * z - 1
        ref = self.episode(w, seed, horizon)
        obs, _ = self.env.reset(seed=seed)
        total = 0.0
        a = np.zeros(self.u.model.nu)
        for i in range(horizon):
            self.action(obs, w, len(a), len(obs), self.u.model.actuator_ctrlrange, a)
            obs, reward, term, trunc, _ = self.env.step(a)
            total += reward
            if term or trunc:
                break
        return ref, total

    def design(self, z):
        return {"policy_weights": (2 * z - 1).reshape(self.shape).tolist()}

    def heldout(self, z):
        # Select the team winner on training resets before calling this method.
        paired = np.array([self.compare(z, 71221 + 97 * i, 1000) for i in range(16)])
        if not np.allclose(paired[:, 0], paired[:, 1], atol=1e-6, rtol=0):
            raise ValueError("native rollout disagrees with Gymnasium")
        return {
            "heldout_mean": float(paired[:, 1].mean()),
            "heldout_returns": paired[:, 1].tolist(),
        }
