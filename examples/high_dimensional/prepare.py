"""Prepare one example family on Linux. Supply --archive to reuse a local dataset."""

import argparse
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from cases import CACHE, HERE

ARCHIVES = {
    "mopta": (
        "UNIX.zip",
        "https://datashare.ed.ac.uk/server/api/core/bitstreams/1034efb3-4b8e-4d28-b5ed-7d399daece63/content",
        "5bde0c12c5f92f82bedc10ccfdbe6e845151457d5c1e690bb2a2f149621ec060",
    ),
    "cort": (
        "TG119.zip",
        "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100110/TG119.zip",
        "6479d0d2d2638c390908b4b20ba6e6e2fd5dbd3781b0291390daca169606d8c0",
    ),
}


@contextmanager
def source_zip(family, supplied, temp):
    filename, url, expected = ARCHIVES[family]
    archive = supplied or CACHE / filename
    download = not supplied and not archive.exists()
    path = temp / filename if download else archive
    if download:
        with urlopen(url, timeout=90) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {digest}"
        )
    if download:
        path.replace(archive)
    with ZipFile(archive) as z:
        yield z


def prepare_cort(z, output):
    from scipy.io import loadmat
    from scipy.sparse import hstack

    def array(name, key):
        with z.open(name + ".mat") as file:
            return loadmat(file)[key]

    def voxels(name):
        return array(name + "_VOILIST", "v").ravel().astype(int) - 1

    dose = hstack(
        [array(f"Gantry{angle}_Couch0_D", "D") for angle in (0, 72, 144, 216, 288)],
        format="csr",
    )
    target, core = voxels("OuterTarget"), voxels("Core")
    healthy = np.setdiff1d(voxels("BODY"), np.union1d(target, core))
    # z is normalized, so convert to the [0,100] monitor-unit fluence here.
    matrices = [dose[indices] * 100 for indices in (target, core, healthy)]
    weights = (1.0, 1.0, 0.1)
    h = sum((m.T @ m).toarray() * w / m.shape[0] for m, w in zip(matrices, weights))
    q = np.asarray(matrices[0].mean(axis=0)).ravel()
    x = np.full(q.size, np.clip(q.sum() / h.sum(), 0, 1))
    for sample in (x, np.random.default_rng(65).random(q.size)):
        direct = sum(
            w * np.mean((m @ sample - goal) ** 2)
            for m, w, goal in zip(matrices, weights, (1, 0, 0))
        )
        if abs(direct - (1 + sample @ h @ sample - 2 * q @ sample)) > 1e-10:
            raise ValueError("quadratic loss disagrees with original CORT matrices")
    np.savez(output, x=x, H=h, q=q)


def compile_scorer(family, temp):
    flags = []
    if family == "locomotion":
        import mujoco

        if mujoco.__version__ != "3.3.7" or version("gymnasium") != "1.4.0":
            raise ValueError(
                "install gymnasium==1.4.0 and mujoco==3.3.7 for these v4 policies"
            )
        root = Path(mujoco.__file__).resolve().parent
        flags = [
            f"-I{root / 'include'}",
            str(root / "libmujoco.so.3.3.7"),
            f"-Wl,-rpath,{root}",
        ]
    out = temp / (family + ".so")
    subprocess.run(
        [
            *shlex.split(os.getenv("CXX", "c++")),
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            str(HERE / "native" / f"{family}.cpp"),
            *flags,
            "-o",
            str(out),
        ],
        check=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("dispatch", "cort", "mopta", "locomotion"))
    cli.add_argument("--archive", type=Path, help="original UNIX.zip or TG119.zip")
    args = cli.parse_args()
    if args.archive and args.family not in ARCHIVES:
        cli.error("--archive applies to cort and mopta")
    if sys.platform != "linux" and args.family != "cort":
        cli.error("building these shared scorers requires Linux")
    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as tmp:
        temp = Path(tmp)
        if args.family in ARCHIVES:
            with source_zip(args.family, args.archive, temp) as z:
                if args.family == "cort":
                    prepare_cort(z, temp / "cort.npz")
                else:
                    from prepare_mopta import prepare

                    prepare(z, temp / "mopta.npz")
        if args.family != "cort":
            compile_scorer(args.family, temp)
        for path in temp.iterdir():
            path.replace(CACHE / path.name)
    print(f"Prepared {args.family} in {CACHE}")


if __name__ == "__main__":
    main()
