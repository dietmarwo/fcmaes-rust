"""Prepare the mass model and the 68 published Kriging constraints from MOPTA08."""

import re

import numpy as np


def assignments(source, name):
    pattern = rf"^\s*{name}\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*=\s*([-+.\dde]+)\s*$"
    return [
        (int(i), int(j or 0), float(v.replace("d", "e")))
        for i, j, v in re.findall(pattern, source, re.MULTILINE)
    ]


def vector(source, name):
    return np.array([value for _, _, value in sorted(assignments(source, name))])


def prepare(archive, output):
    prefix = "UNIX/individual_fortran_files/"
    function = archive.read(prefix + "func.f90").decode().lower()
    maps = {
        name: vector(function, name + "2opt").astype(int)
        for name in ("uuuu", "eeee", "ssss", "rrrr")
    }
    maps["xxxx"] = np.arange(1, 125)
    keys = {}
    blocks = {name: [] for name in ("ids", "weights", "betas", "coefs", "pointers")}
    spec = []
    for group in range(1, 69):
        source = archive.read(f"{prefix}g{group}.f").decode().lower()
        size = int(vector(source, "nused")[0])
        dim = int(re.search(r"dcont = (\d+)", source)[1])
        variables = maps[re.search(rf"call g{group}\(x(\w+),", function)[1]]
        if variables.size != dim or not 1 <= size <= 1024:
            raise ValueError(f"unexpected dimensions for MOPTA08 constraint {group}")
        # The same variable and center can occur in several Kriging models.
        centers = np.zeros((dim, size))
        for i, j, value in assignments(source, "s"):
            centers[j - 1, i - 1] = value
        ids = np.empty(centers.shape, dtype=np.int32)
        for row, (variable, column) in enumerate(zip(variables, centers)):
            unique, inverse = np.unique(column, return_inverse=True)
            indices = [
                keys.setdefault((int(variable), value), len(keys)) for value in unique
            ]
            ids[row] = np.asarray(indices)[inverse]
        blocks["ids"].append(ids.ravel())
        blocks["weights"].append(vector(source, "theta"))
        blocks["betas"].append(vector(source, "beta"))
        blocks["coefs"].append(vector(source, "pcoef") * (1 - vector(source, "evp")[0]))
        blocks["pointers"].append(variables.astype(np.int32))
        spec.append(
            (dim, size, vector(source, "uselog")[0], vector(source, "offset")[0])
        )
    with archive.open("UNIX/text_files/start.txt") as file:
        start = np.loadtxt(file)
    np.savez(
        output,
        start=start,
        xl=vector(function, "xl"),
        xu=vector(function, "xu"),
        mass=vector(function, "mmmm"),
        fix=vector(function, "aaaa"),
        sign=vector(function, "ssss"),
        gu=vector(function, "gu"),
        spec=np.array(spec),
        keyi=np.array([k for k, _ in keys], dtype=np.int32),
        keyv=np.array([v for _, v in keys]),
        **{name: np.concatenate(parts) for name, parts in blocks.items()},
    )
