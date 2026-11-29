"""Type stubs for the native ``fcmaes_rust._fcmaes_ext`` extension.

The stubs are the authoritative signature reference for editors and type
checkers. They exist for a second reason too: PyO3 cannot render non-literal
Rust defaults in ``__text_signature__``, so ``inspect.signature`` reports
``Ellipsis`` for parameters whose real default is ``-inf`` or ``inf``
(``stop_fitness``, ``value_limit``) and for negative literals
(``stop_hist=-1.0``, ``update_gap=-1``). The defaults written here are the
values the Rust code actually uses.

Array parameters accept NumPy arrays and sequences such as lists and tuples,
converted by NumPy to ``float64`` (``bool`` for the ``ints`` masks); a
``float64`` array is used without a copy. An argument with the wrong number of
dimensions raises ``TypeError``, values NumPy cannot convert raise
``ValueError``. Mismatched lengths, invalid bounds and population sizes raise
``ValueError``, as does a ``tell`` with the wrong number of values or without
a pending ``ask``; a rejected ``tell`` leaves the optimizer unchanged. ``Bite``
raises ``RuntimeError`` for ``tell`` before ``ask`` and for two ``ask`` calls
in a row, as ``JSO`` and ``MODE`` raise ``ValueError`` for the latter; a
second ``ask`` of ``ACMA``, ``CRFMNES``, ``DE`` or ``PGPE`` replaces the
pending batch. ``ACMA.tell_x`` needs no pending ``ask``.

As in fcmaes, an objective callback that raises does not abort the run: the
call counts as a failed evaluation (ranked worst) and the exception is not
re-raised. The same holds for a return value of the wrong type or shape. The
first such failure of a run is logged once, with its traceback, as a warning
on the ``fcmaes_rust`` logger (``logging.getLogger("fcmaes_rust")``); later
failures in that run are not logged, and deliberate non-finite values never
are. Exceptions from the ``optimize`` callbacks of ``minimize_retry`` and
``minimize_moretry`` propagate, and so do those of ``fun`` in
``minimize_retry``, which only ``optimize`` calls.

``evaluations`` in an ``optimize_*`` result is the number of objective
evaluations actually made. ``optimize_bite``, ``optimize_da`` and
``optimize_jso`` keep to ``max_evaluations``. ``optimize_de`` checks it before each generation and can
make up to ``2 * popsize - 1`` more; ``optimize_acma``, ``optimize_crfmnes``,
``optimize_pgpe`` and ``Archive.diversify`` evaluate whole generations and can
make up to ``popsize - 1`` more.

"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

_F64 = NDArray[np.float64]
_ArrayLike = Sequence[float] | _F64
_Matrix = Sequence[Sequence[float]] | _F64

# (x, fun, evaluations, iterations, stop)
_Result = tuple[_F64, float, int, int, int]

def phase1_build_info() -> dict[str, Any]:
    """Return native-extension build information.

    Keys: ``module``, ``phase``, ``backend``, ``nanobind``, ``core_version``,
    ``binding_version``.
    """

def _phase1_probe_sum(values: _F64) -> float:
    """Installation probe. Not a numerical reduction API."""

# --------------------------------------------------------------------------
# One-shot optimizers
# --------------------------------------------------------------------------

def optimize_acma(
    fun: Callable[[_F64], float],
    batch_fun: Callable[[_F64], _ArrayLike] | None,
    guess: _ArrayLike,
    lower: _ArrayLike,
    upper: _ArrayLike,
    sigma: _ArrayLike,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int | None = None,
    stop_fitness: float = -np.inf,
    stop_hist: float = -1.0,
    mu: int = 0,
    popsize: int | None = None,
    accuracy: float = 1.0,
    normalize: bool = True,
    delayed_update: bool = True,
    update_gap: int = -1,
    workers: int = 1,
    repair_z: bool = False,
    hansen_reference: bool = False,
) -> _Result: ...
def optimize_bite(
    fun: Callable[[_F64], float],
    guess: _ArrayLike,
    lower: _ArrayLike,
    upper: _ArrayLike,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    stop_fitness: float = -np.inf,
    M: int = 1,
    popsize: int = 0,
    stall_criterion: int = 0,
) -> _Result: ...
def optimize_crfmnes(
    batch_fun: Callable[[_F64], _ArrayLike],
    guess: _ArrayLike,
    lower: _ArrayLike,
    upper: _ArrayLike,
    sigma: float = 0.3,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    stop_fitness: float = -np.inf,
    popsize: int = 32,
    penalty_coef: float = 100_000.0,
    use_constraint_violation: bool = True,
    normalize: bool = False,
) -> _Result: ...
def optimize_da(
    fun: Callable[[_F64], float],
    guess: _ArrayLike,
    lower: _ArrayLike,
    upper: _ArrayLike,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    use_local_search: bool = True,
) -> _Result: ...
def optimize_de(
    fun: Callable[[_F64], float],
    dim: int,
    lower: _ArrayLike,
    upper: _ArrayLike,
    guess: _ArrayLike,
    sigma: _ArrayLike,
    ints: Sequence[bool] | NDArray[np.bool_],
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    keep: float = 200.0,
    stop_fitness: float = -np.inf,
    popsize: int = 31,
    F: float = 0.5,
    CR: float = 0.9,
    min_sigma: float = 0.0,
    min_mutate: float = 0.1,
    max_mutate: float = 0.5,
    workers: int = 1,
    terminate: Callable[[], bool] | None = None,
) -> _Result: ...
def optimize_jso(
    fun: Callable[[_F64], float],
    dim: int,
    lower: _ArrayLike,
    upper: _ArrayLike,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    stop_fitness: float = -np.inf,
    popsize: int = 0,
    workers: int = 1,
) -> _Result: ...
def optimize_pgpe(
    batch_fun: Callable[[_F64], _ArrayLike],
    guess: _ArrayLike,
    lower: _ArrayLike,
    upper: _ArrayLike,
    sigma: _ArrayLike,
    *,
    seed: int,
    runid: int = 0,
    max_evaluations: int = 100_000,
    stop_fitness: float = -np.inf,
    popsize: int = 32,
    lr_decay_steps: int = 1000,
    use_ranking: bool = True,
    center_learning_rate: float = 0.15,
    stdev_learning_rate: float = 0.1,
    stdev_max_change: float = 0.2,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-08,
    decay_coef: float = 1.0,
    normalize: bool = True,
) -> _Result: ...

# --------------------------------------------------------------------------
# Retry drivers
# --------------------------------------------------------------------------

def minimize_retry(
    fun: Callable[[_F64], float],
    optimize: Callable[..., tuple[_F64, float, int]],
    lower: _ArrayLike,
    upper: _ArrayLike,
    num_retries: int = 1024,
    workers: int = 0,
    capacity: int = 500,
    value_limit: float = np.inf,
    stop_fitness: float = -np.inf,
    max_evaluations: int = 50_000,
    statistic_num: int = 0,
    seed: int = 0,
) -> dict[str, Any]: ...
def minimize_advanced_retry(
    fun: Callable[[_F64], float],
    optimize: Callable[..., tuple[_F64, float, int]],
    lower: _ArrayLike,
    upper: _ArrayLike,
    num_retries: int = 5000,
    workers: int = 0,
    capacity: int = 500,
    value_limit: float = np.inf,
    stop_fitness: float = -np.inf,
    min_evaluations: int = 1500,
    max_eval_fac: float = 50.0,
    check_interval: int = 100,
    statistic_num: int = 0,
    seed: int = 0,
) -> dict[str, Any]: ...
def minimize_moretry(
    fun: Callable[[_F64], _ArrayLike],
    optimize: Callable[..., tuple[_F64, float, int]],
    lower: _ArrayLike,
    upper: _ArrayLike,
    weight_lower: _ArrayLike,
    weight_upper: _ArrayLike,
    ncon: int = 0,
    value_exp: float = 2.0,
    value_limits: _ArrayLike | None = None,
    num_retries: int = 1024,
    workers: int = 0,
    capacity: int = 1024,
    value_limit: float = np.inf,
    stop_fitness: float = -np.inf,
    max_evaluations: int = 50_000,
    statistic_num: int = 0,
    seed: int = 0,
) -> dict[str, Any]: ...

# --------------------------------------------------------------------------
# Stateful ask/tell optimizers
# --------------------------------------------------------------------------

class ACMA:
    """Stateful active CMA-ES driven by external ``ask``/``tell`` calls."""

    def __init__(
        self,
        guess: _ArrayLike,
        lower: _ArrayLike,
        upper: _ArrayLike,
        sigma: _ArrayLike,
        *,
        max_evaluations: int | None = None,
        stop_fitness: float = -np.inf,
        stop_hist: float = -1.0,
        mu: int = 0,
        popsize: int | None = None,
        accuracy: float = 1.0,
        seed: int,
        runid: int = 0,
        normalize: bool = True,
        delayed_update: bool = True,
        update_gap: int = -1,
        repair_z: bool = False,
        hansen_reference: bool = False,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...
    def tell_x(self, ys: _ArrayLike, xs: _Matrix) -> int: ...

class Bite:
    """Stateful BiteOpt driven by external ``ask``/``tell`` calls."""

    def __init__(
        self,
        guess: _ArrayLike,
        lower: _ArrayLike,
        upper: _ArrayLike,
        M: int = 1,
        popsize: int = 0,
        batch_size: int = 8,
        *,
        max_evaluations: int = 100_000,
        stop_fitness: float = -np.inf,
        stall_criterion: int = 0,
        seed: int,
        runid: int = 0,
    ) -> None: ...
    @property
    def current_batch_size(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def population_size(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...

class CRFMNES:
    """Stateful CR-FM-NES driven by external ``ask``/``tell`` calls."""

    def __init__(
        self,
        guess: _ArrayLike,
        lower: _ArrayLike,
        upper: _ArrayLike,
        sigma: float = 0.3,
        popsize: int = 32,
        *,
        seed: int,
        runid: int = 0,
        penalty_coef: float = 100_000.0,
        use_constraint_violation: bool = True,
        normalize: bool = False,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...

class DE:
    """Stateful Differential Evolution driven by external ``ask``/``tell``."""

    def __init__(
        self,
        dim: int,
        lower: _ArrayLike,
        upper: _ArrayLike,
        guess: _ArrayLike,
        sigma: _ArrayLike,
        ints: Sequence[bool] | NDArray[np.bool_],
        popsize: int = 31,
        keep: float = 200.0,
        F: float = 0.5,
        CR: float = 0.9,
        min_sigma: float = 0.0,
        min_mutate: float = 0.1,
        max_mutate: float = 0.5,
        *,
        seed: int,
        runid: int = 0,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...

class JSO:
    """Stateful jSO (adaptive DE with population size reduction) driven by
    external ``ask``/``tell``; one pair per generation, varying batch length."""

    def __init__(
        self,
        dim: int,
        lower: _ArrayLike,
        upper: _ArrayLike,
        popsize: int = 0,
        *,
        seed: int,
        runid: int = 0,
        max_evaluations: int = 100_000,
        stop_fitness: float = -np.inf,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...

class MODE:
    """Stateful multi-objective DE with NSGA-II style population update."""

    def __init__(
        self,
        dim: int,
        nobj: int,
        ncon: int,
        lower: _ArrayLike,
        upper: _ArrayLike,
        ints: Sequence[bool] | NDArray[np.bool_],
        popsize: int = 64,
        F: float = 0.5,
        CR: float = 0.9,
        pro_c: float = 0.5,
        dis_c: float = 15.0,
        pro_m: float = 0.9,
        dis_m: float = 20.0,
        nsga_update: bool = True,
        pareto_update: float = 0.0,
        min_mutate: float = 0.1,
        max_mutate: float = 0.5,
        *,
        seed: int,
        runid: int = 0,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def ncon(self) -> int: ...
    @property
    def nobj(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def set_population(self, xs: _Matrix, ys: _Matrix) -> int: ...
    def tell(self, ys: _Matrix) -> int: ...
    def tell_switch(
        self,
        ys: _Matrix,
        nsga_update: bool = True,
        pareto_update: float = 0.0,
    ) -> int: ...

class PGPE:
    """Stateful PGPE driven by external ``ask``/``tell`` calls."""

    def __init__(
        self,
        guess: _ArrayLike,
        lower: _ArrayLike,
        upper: _ArrayLike,
        sigma: _ArrayLike,
        popsize: int = 32,
        *,
        seed: int,
        runid: int = 0,
        lr_decay_steps: int = 1000,
        use_ranking: bool = True,
        center_learning_rate: float = 0.15,
        stdev_learning_rate: float = 0.1,
        stdev_max_change: float = 0.2,
        b1: float = 0.9,
        b2: float = 0.999,
        eps: float = 1e-08,
        decay_coef: float = 1.0,
        normalize: bool = True,
    ) -> None: ...
    @property
    def dim(self) -> int: ...
    @property
    def popsize(self) -> int: ...
    @property
    def stop(self) -> int: ...
    def ask(self) -> _F64: ...
    def population(self) -> _F64: ...
    def result(self) -> _Result: ...
    def tell(self, ys: _ArrayLike) -> int: ...

# --------------------------------------------------------------------------
# Quality diversity
# --------------------------------------------------------------------------

class Archive:
    """CVT-MAP-Elites archive over a bounded behavior space."""

    def __init__(
        self,
        dim: int,
        lower: _ArrayLike,
        upper: _ArrayLike,
        qd_lower: _ArrayLike,
        qd_upper: _ArrayLike,
        capacity: int = 4000,
        samples_per_niche: int = 20,
        *,
        seed: int,
        seed_parents: bool = True,
    ) -> None: ...
    @property
    def best_y(self) -> float: ...
    @property
    def capacity(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def occupied(self) -> int: ...
    @property
    def qd_dim(self) -> int: ...
    @property
    def qd_score(self) -> float: ...
    def descriptors(self) -> _F64: ...
    def xs(self) -> _F64: ...
    def ys(self) -> _F64: ...
    def diversify(
        self,
        qd_fitness: Callable[[_F64], tuple[float, _ArrayLike]],
        max_evaluations: int = 100_000,
        popsize: int = 31,
        stall_criterion: int = 20,
    ) -> None: ...
    def optimize_map_elites(
        self,
        qd_fitness: Callable[[_F64], tuple[float, _ArrayLike]],
        generations: int = 100,
        chunk_size: int = 20,
        use_sbx: bool = True,
        dis_c: float = 20.0,
        dis_m: float = 20.0,
        iso_sigma: float = 0.02,
        line_sigma: float = 0.2,
        cma_generations: int = 0,
    ) -> None: ...

# --------------------------------------------------------------------------
# GTOP benchmark objectives
# --------------------------------------------------------------------------

def gtop_cassini1(x: _ArrayLike) -> float: ...
def gtop_cassini1_minlp(x: _ArrayLike) -> tuple[float, float]: ...
def gtop_cassini2(x: _ArrayLike) -> float: ...
def gtop_cassini2_minlp(x: _ArrayLike) -> float: ...
def gtop_gtoc1(x: _ArrayLike) -> float: ...
def gtop_messenger(x: _ArrayLike) -> float: ...
def gtop_messengerfull(x: _ArrayLike) -> float: ...
def gtop_rosetta(x: _ArrayLike) -> float: ...
def gtop_sagas(x: _ArrayLike) -> float: ...
def gtop_tandem(x: _ArrayLike, sequence: Sequence[int]) -> float: ...
def gtop_tandem_unconstrained(x: _ArrayLike, sequence: Sequence[int]) -> float: ...


class BordaBoxIndex:
    def __init__(self, points: _Matrix) -> None: ...
    def query(self, low: _ArrayLike, high: _ArrayLike) -> NDArray[np.uint32]: ...
    def query_batch(self, low: _Matrix, high: _Matrix) -> tuple[NDArray[np.uint64], NDArray[np.uint32], list[list[int]]]: ...

class GridBoxIndex:
    def __init__(self, points: _Matrix, query_volume: float) -> None: ...
    def query(self, low: _ArrayLike, high: _ArrayLike) -> NDArray[np.uint32]: ...
    def query_batch(self, low: _Matrix, high: _Matrix) -> tuple[NDArray[np.uint64], NDArray[np.uint32], list[list[int]]]: ...

class ParetoArchive2D:
    def __init__(self, reference: _ArrayLike, payload_dim: int = 0) -> None: ...
    @property
    def reference(self) -> tuple[float, float]: ...
    @property
    def payload_dim(self) -> int: ...
    def __len__(self) -> int: ...
    def clear(self) -> None: ...
    def add(self, y: _ArrayLike, x: _ArrayLike | None = None) -> bool: ...
    def add_batch(self, ys: _Matrix, xs: _Matrix | None = None) -> NDArray[np.bool_]: ...
    def front(self) -> tuple[_F64, _F64]: ...
    def hypervolume(self) -> float: ...

class ParetoArchiveND:
    def __init__(self, nobj: int, payload_dim: int = 0) -> None: ...
    @property
    def nobj(self) -> int: ...
    @property
    def payload_dim(self) -> int: ...
    def __len__(self) -> int: ...
    def clear(self) -> None: ...
    def add(self, y: _ArrayLike, x: _ArrayLike | None = None) -> bool: ...
    def add_batch(self, ys: _Matrix, xs: _Matrix | None = None) -> NDArray[np.bool_]: ...
    def front(self) -> tuple[_F64, _F64]: ...

class ArchiveDE:
    def __init__(self, nobj: int, lower: _ArrayLike, upper: _ArrayLike, *, popsize: int = 100,
                 max_evaluations: int = 100_000, seed: int = 0, gate: bool = True, tiered: bool = True) -> None: ...
    def ask(self) -> _F64: ...
    def tell(self, ys: _Matrix) -> None: ...
    def population(self) -> tuple[_F64, _F64]: ...
    def front(self) -> tuple[_F64, _F64]: ...
    @property
    def nfev(self) -> int: ...

def igd(front: _Matrix, reference: _Matrix) -> float: ...
