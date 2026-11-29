//! Active Covariance Matrix Adaptation Evolution Strategy (CMA-ES).
//!
//! CMA-ES adapts a multivariate normal search distribution; the active
//! rank-μ update also uses unsuccessful samples to reduce variance in
//! unpromising directions. Matrix algebra is implemented with `nalgebra`.
//!
//! # References
//!
//! - N. Hansen and A. Ostermeier, [“Completely Derandomized Self-Adaptation in
//!   Evolution Strategies”](https://doi.org/10.1162/106365601750190398),
//!   *Evolutionary Computation* 9(2), 159–195 (2001).
//! - G. A. Jastrebski and D. V. Arnold, [“Improving Evolution Strategies
//!   through Active Covariance Matrix
//!   Adaptation”](https://ieeexplore.ieee.org/document/1688662), CEC 2006,
//!   9719–9726.
//!
//! # Example
//!
//! ```
//! use fcmaes_core::{Cmaes, CmaesParams, Fitness};
//!
//! let sphere = |x: &[f64]| x.iter().map(|v| v * v).sum::<f64>();
//! let fit = Fitness::bounded(3, 1, &[-5.0; 3], &[5.0; 3]);
//! let params = CmaesParams {
//!     max_evaluations: 2_000,
//!     seed: 7,
//!     ..Default::default()
//! };
//! let mut cma = Cmaes::new(fit, &[2.0; 3], &[0.5], &params);
//! let result = cma.optimize(&sphere, 1);
//! assert!(result.y.is_finite());
//! ```

use nalgebra::{DMatrix, DVector};

use crate::fitness::{Fitness, Objective};
use crate::rng::Rng;

mod hansen_reference;

use hansen_reference::HansenReferenceCmaes;

/// Outcome of an active CMA-ES run.
#[derive(Clone, Debug)]
pub struct AcmaResult {
    /// Best decoded decision vector found.
    pub x: Vec<f64>,
    /// Objective value at [`x`](Self::x).
    pub y: f64,
    /// Objective evaluations actually made (see `max_evaluations`).
    pub evaluations: u64,
    /// Number of completed generations.
    pub iterations: i32,
    /// Termination code; zero means no stop criterion fired.
    pub stop: i32,
}

/// Tunable inputs for [`Cmaes::new`]. `popsize`/`mu` <= 0 select CMA defaults.
#[derive(Clone, Debug)]
pub struct CmaesParams {
    /// Offspring population size. The mode default is 31 for active CMA-ES
    /// and dimension-dependent for the Hansen reference. Non-positive values select
    /// the dimension-dependent population in either mode.
    pub popsize: i32,
    /// Number of selected parents; non-positive values use half the population.
    pub mu: i32,
    /// Evaluation budget, checked before each generation: whole generations
    /// are evaluated, so a run can make up to `popsize - 1` more evaluations.
    /// The result's `evaluations` field reports the actual count. The mode
    /// default is 100,000 for active CMA-ES and `900 * (dim + 3)^2` for
    /// the Hansen reference. It derives its strategy from that default horizon
    /// and applies an explicit budget as a runtime cap.
    pub max_evaluations: u64,
    /// Scale applied to numerical termination tolerances.
    pub accuracy: f64,
    /// Stop after finding an objective value strictly below this threshold.
    pub stop_fitness: f64,
    /// Historical-fitness tolerance; a negative value selects the default.
    pub stop_tol_hist_fun: f64,
    /// Minimum generation gap for covariance updates. A negative value
    /// selects the dimension-dependent default, including reuse of a basis
    /// from the immediately preceding generation at dimension 64 or higher.
    /// Eigen refresh eligibility also depends on the active covariance
    /// learning rates.
    pub update_gap: i32,
    /// Seed for the optimizer's independent random stream.
    pub seed: u64,
    /// Additional run identifier mixed into [`seed`](Self::seed).
    pub runid: i64,
    /// How a sample that was moved into the bounds enters the update
    /// (`REPAIR-Z`). With `false` (the default) it enters with the `z` of the
    /// unmoved sample, the update of fcmaes-core 0.3.0. With `true` it enters
    /// with the `z` of the point that was evaluated, so the evolution paths
    /// and the covariance follow the same points as the mean.
    ///
    /// The setting matters only when samples reach the bounds: runs that stay
    /// inside the bounds, unbounded runs and runs that tell their own points
    /// ([`Cmaes::tell_x`]) give identical results with either value. In
    /// matched comparisons on application problems `false` won more often,
    /// standalone and as the CMA-ES stage of DE→CMA and jSO→CMA. `true` keeps
    /// the step size from growing where samples keep being moved onto the
    /// bounds; try it when runs stop early with `stop_tol_upx` (stop code 3),
    /// when optima lie on or outside the bounds, or when many samples are
    /// clipped throughout the run.
    pub repair_z: bool,
    /// Use Hansen's original CMA-ES strategy and smooth box transform.
    /// Positive-only covariance and raw-coordinate adaptation are intrinsic
    /// to this mode. `repair_z` applies to the active strategy.
    pub hansen_reference: bool,
}

impl CmaesParams {
    /// Select the population default of the chosen strategy.
    pub const DEFAULT_POPULATION: i32 = i32::MAX;
    /// Select the evaluation budget default of the chosen strategy.
    pub const DEFAULT_EVALUATIONS: u64 = u64::MAX - 1;
}

impl Default for CmaesParams {
    fn default() -> Self {
        Self {
            popsize: Self::DEFAULT_POPULATION,
            mu: 0,
            max_evaluations: Self::DEFAULT_EVALUATIONS,
            accuracy: 1.0,
            stop_fitness: f64::NEG_INFINITY,
            stop_tol_hist_fun: -1.0,
            update_gap: -1,
            seed: 0,
            runid: 0,
            repair_z: false,
            hansen_reference: false,
        }
    }
}

/// Ascending order of indices by value (the C++ `sort_index`).
fn sort_index(v: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    idx
}

/// Inverse permutation: `inv[perm[i]] = i` (the C++ `inverse`).
fn inverse_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i;
    }
    inv
}

/// Whether every entry of `m` is finite.
#[cfg(debug_assertions)]
fn all_finite(m: &DMatrix<f64>) -> bool {
    m.iter().all(|v| v.is_finite())
}

/// Column of `m` as an owned `DVector`.
fn col(m: &DMatrix<f64>, j: usize) -> DVector<f64> {
    DVector::from_iterator(m.nrows(), m.column(j).iter().copied())
}

/// Stateful CMA-ES with serial, parallel, and ask/tell evaluation.
pub struct Cmaes(Strategy);

enum Strategy {
    Active(Box<ActiveCmaes>),
    HansenReference(Box<HansenReferenceCmaes>),
}

impl Cmaes {
    /// Initialize the search around a decoded guess. A single sigma is
    /// broadcast to all coordinates. Sigma uses the fitness working units.
    ///
    /// # Panics
    ///
    /// Panics if the guess and fitness dimensions disagree or if the sigma
    /// slice has neither one value nor one value per coordinate.
    pub fn new(fitness: Fitness, guess: &[f64], sigma: &[f64], params: &CmaesParams) -> Self {
        let strategy = if params.hansen_reference {
            Strategy::HansenReference(Box::new(HansenReferenceCmaes::new(
                fitness, guess, sigma, params,
            )))
        } else {
            Strategy::Active(Box::new(ActiveCmaes::new(fitness, guess, sigma, params)))
        };
        Self(strategy)
    }

    /// Number of decision variables.
    pub fn dim(&self) -> usize {
        match &self.0 {
            Strategy::Active(s) => s.dim(),
            Strategy::HansenReference(s) => s.dim(),
        }
    }

    /// Number of offspring per generation.
    pub fn popsize(&self) -> usize {
        match &self.0 {
            Strategy::Active(s) => s.popsize(),
            Strategy::HansenReference(s) => s.popsize(),
        }
    }

    /// Termination code, with zero indicating a running distribution.
    pub fn stop(&self) -> i32 {
        match &self.0 {
            Strategy::Active(s) => s.stop(),
            Strategy::HansenReference(s) => s.stop(),
        }
    }

    /// Evaluate complete generations with the requested worker count.
    pub fn optimize(&mut self, obj: &impl Objective, workers: i32) -> AcmaResult {
        match &mut self.0 {
            Strategy::Active(s) => s.optimize(obj, workers),
            Strategy::HansenReference(s) => s.optimize_until(obj, workers, &|| false),
        }
    }

    /// Evaluate complete generations, checking the callback before sampling each batch.
    pub fn optimize_until(
        &mut self,
        obj: &impl Objective,
        workers: i32,
        stop: &dyn Fn() -> bool,
    ) -> AcmaResult {
        match &mut self.0 {
            Strategy::Active(s) => s.optimize_until(obj, workers, stop),
            Strategy::HansenReference(s) => s.optimize_until(obj, workers, stop),
        }
    }

    /// Ask for decoded candidates. A new ask replaces the pending batch.
    pub fn ask(&mut self) -> Vec<Vec<f64>> {
        match &mut self.0 {
            Strategy::Active(s) => s.ask(),
            Strategy::HansenReference(s) => {
                s.ask_flat();
                s.population()
            }
        }
    }

    /// Ask for a flat, borrowed buffer of decoded candidates.
    pub fn ask_flat(&mut self) -> &[f64] {
        match &mut self.0 {
            Strategy::Active(s) => s.ask_flat(),
            Strategy::HansenReference(s) => s.ask_flat(),
        }
    }

    /// Tell the scores for the pending population in the order it was asked.
    ///
    /// # Panics
    ///
    /// Panics if no batch is pending or the count differs from the population size.
    pub fn tell(&mut self, ys: &[f64]) -> i32 {
        match &mut self.0 {
            Strategy::Active(s) => s.tell(ys),
            Strategy::HansenReference(s) => s.try_tell(ys).expect("invalid CMA-ES tell call"),
        }
    }

    /// Fallible tell. An invalid call leaves the pending batch available.
    ///
    /// # Errors
    ///
    /// Returns an error if no ask is pending or the score count is incorrect.
    pub fn try_tell(&mut self, ys: &[f64]) -> Result<i32, &'static str> {
        match &mut self.0 {
            Strategy::Active(s) => s.try_tell(ys),
            Strategy::HansenReference(s) => s.try_tell(ys),
        }
    }

    /// Tell an external population of decoded points with their scores.
    /// A pending batch, if present, is consumed.
    ///
    /// # Panics
    ///
    /// Panics for a malformed batch. The Hansen reference also requires finite points
    /// inside the box when bounds were supplied.
    pub fn tell_x(&mut self, ys: &[f64], xs: &[Vec<f64>]) -> i32 {
        match &mut self.0 {
            Strategy::Active(s) => s.tell_x(ys, xs),
            Strategy::HansenReference(s) => {
                s.try_tell_x(ys, xs).expect("invalid CMA-ES tell_x call")
            }
        }
    }

    /// Fallible external-population update. Invalid input leaves the state intact.
    ///
    /// # Errors
    ///
    /// Returns an error for incorrect shapes. The Hansen reference also rejects nonfinite
    /// or out-of-bounds supplied points.
    pub fn try_tell_x(&mut self, ys: &[f64], xs: &[Vec<f64>]) -> Result<i32, &'static str> {
        match &mut self.0 {
            Strategy::Active(s) => s.try_tell_x(ys, xs),
            Strategy::HansenReference(s) => s.try_tell_x(ys, xs),
        }
    }

    /// Current decoded population, with one point per row.
    pub fn population(&self) -> Vec<Vec<f64>> {
        match &self.0 {
            Strategy::Active(s) => s.population(),
            Strategy::HansenReference(s) => s.population(),
        }
    }

    /// Current best decoded point and evaluation counts.
    pub fn result(&self) -> AcmaResult {
        match &self.0 {
            Strategy::Active(s) => s.result(),
            Strategy::HansenReference(s) => s.result(),
        }
    }
}

struct ActiveCmaes {
    fitfun: Fitness,
    rng: Rng,
    dim: usize,
    popsize: usize,
    mu: usize,

    // termination
    max_evaluations: u64,
    accuracy: f64,
    stopfitness: f64,
    stop_tol_upx: f64,
    stop_tol_x: f64,
    stop_tol_fun: f64,
    stop_tol_hist_fun: f64,

    // strategy parameters / constants
    weights: DVector<f64>,
    mueff: f64,
    sigma: f64,
    cc: f64,
    cs: f64,
    damps: f64,
    ccov1: f64,
    ccovmu: f64,
    chi_n: f64,
    lazy_update_gap: f64,

    // dynamic state
    xmean: DVector<f64>,
    pc: DVector<f64>,
    ps: DVector<f64>,
    normps: f64,
    b: DMatrix<f64>,
    bd: DMatrix<f64>,
    diag_d: DVector<f64>,
    diag_c: DVector<f64>,
    c: DMatrix<f64>,
    arz: DMatrix<f64>,
    arx: DMatrix<f64>,
    fitness: DVector<f64>,

    iterations: i32,
    allow_basis_reuse: bool,
    last_basis_update: i32,
    last_update: i32,
    fitness_history: Vec<f64>,
    best_value: f64,
    best_x: Vec<f64>,
    stop: i32,
    #[cfg(test)]
    told: usize,
    compute_arz: bool,
    /// Columns of the asked population that were moved into the bounds; their
    /// `arz` is recomputed from the repaired point before the update.
    repaired: Vec<bool>,
    /// [`CmaesParams::repair_z`]: whether `repair_arz` runs before the update.
    repair_z: bool,

    // ask/tell bookkeeping (mirrors AcmaState::Impl)
    asked_x: DMatrix<f64>,
    population_decoded: DMatrix<f64>,
    /// Whether `asked_x` holds a batch from [`Cmaes::ask`] not told yet.
    pending: bool,
    external_evaluations: u64,
}

const CMA_NOT_PENDING: &str = "CMA-ES tell called without a pending ask batch";
const CMA_BATCH_LENGTH: &str = "CMA-ES tell batch length must equal popsize";
const CMA_POINTS: &str = "CMA-ES tell_x needs one decoded point per value";
const CMA_POINT_WIDTH: &str = "CMA-ES tell_x point width must equal dim";

impl ActiveCmaes {
    /// Build a CMA-ES optimizer. `guess` is the initial mean, `input_sigma`
    /// the per-coordinate step sizes (length 1 broadcasts to `dim`).
    ///
    /// # Panics
    ///
    /// Panics if `fitfun.dim()` differs from `guess.len()`, or if
    /// `input_sigma` is neither length 1 nor length `dim`.
    pub fn new(mut fitfun: Fitness, guess: &[f64], input_sigma: &[f64], p: &CmaesParams) -> Self {
        let dim = guess.len();
        assert_eq!(fitfun.dim(), dim, "fitness dim must match guess");
        fitfun.reset_evaluations();

        let popsize = if p.popsize == CmaesParams::DEFAULT_POPULATION {
            31
        } else if p.popsize > 0 {
            p.popsize as usize
        } else {
            (4.0 + 3.0 * (dim as f64).ln()).floor() as usize
        };
        let input_sigma: DVector<f64> = if input_sigma.len() == 1 {
            DVector::from_element(dim, input_sigma[0])
        } else {
            DVector::from_row_slice(input_sigma)
        };
        let sigma = input_sigma.max();

        let mu = if p.mu > 0 { p.mu as usize } else { popsize / 2 };

        // weights for weighted recombination
        let mut weights = DVector::from_iterator(
            mu,
            (1..=mu).map(|i| -((i as f64).ln()) + (mu as f64 + 0.5).ln()),
        );
        let sumw = weights.sum();
        let sumwq = weights.dot(&weights);
        weights /= sumw;
        let mueff = sumw * sumw / sumwq;

        let max_evaluations = if p.max_evaluations == CmaesParams::DEFAULT_EVALUATIONS {
            100_000
        } else {
            p.max_evaluations
        };
        let dimf = dim as f64;
        let cc = (4.0 + mueff / dimf) / (dimf + 4.0 + 2.0 * mueff / dimf);
        let cs = (mueff + 2.0) / (dimf + mueff + 3.0);
        let damps = (1.0 + 2.0 * f64::max(0.0, ((mueff - 1.0) / (dimf + 1.0)).sqrt() - 1.0))
            * f64::max(
                0.3,
                1.0 - dimf / (1e-6 + (max_evaluations / popsize as u64) as f64),
            )
            + cs;
        let ccov1 = 2.0 / ((dimf + 1.3) * (dimf + 1.3) + mueff);
        let ccovmu = f64::min(
            1.0 - ccov1,
            2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dimf + 2.0) * (dimf + 2.0) + mueff),
        );
        let chi_n = dimf.sqrt() * (1.0 - 1.0 / (4.0 * dimf) + 1.0 / (21.0 * dimf * dimf));
        let lazy_update_gap = if p.update_gap >= 0 {
            p.update_gap as f64
        } else {
            1.0 / (ccov1 + ccovmu + 1e-23) / dimf / 10.0
        };

        let xmean = DVector::from_vec(fitfun.encode(guess));
        let diag_d = &input_sigma / sigma;
        let diag_c = diag_d.component_mul(&diag_d);
        let b = DMatrix::identity(dim, dim);
        let bd = DMatrix::from_fn(dim, dim, |i, j| b[(i, j)] * diag_d[j]);
        let c = DMatrix::identity(dim, dim);

        let history_size = 10 + (30.0 * dimf / popsize as f64) as usize;
        let best_value = f64::MAX;
        let mut fitness_history = vec![f64::MAX; history_size];
        fitness_history[0] = best_value;

        let stop_tol_hist_fun = if p.stop_tol_hist_fun < 0.0 {
            1e-13 * p.accuracy
        } else {
            p.stop_tol_hist_fun
        };

        ActiveCmaes {
            dim,
            popsize,
            mu,
            max_evaluations,
            accuracy: p.accuracy,
            stopfitness: p.stop_fitness,
            stop_tol_upx: 1e3 * sigma,
            stop_tol_x: 1e-11 * sigma * p.accuracy,
            stop_tol_fun: 1e-12 * p.accuracy,
            stop_tol_hist_fun,
            weights,
            mueff,
            sigma,
            cc,
            cs,
            damps,
            ccov1,
            ccovmu,
            chi_n,
            lazy_update_gap,
            xmean,
            pc: DVector::zeros(dim),
            ps: DVector::zeros(dim),
            normps: 0.0,
            b,
            bd,
            diag_d,
            diag_c,
            c,
            arz: DMatrix::zeros(dim, popsize),
            arx: DMatrix::zeros(dim, popsize),
            fitness: DVector::from_element(popsize, 0.0),
            iterations: 1,
            allow_basis_reuse: dim >= 64 && p.update_gap < 0,
            last_basis_update: i32::MIN,
            last_update: 0,
            fitness_history,
            best_value,
            best_x: guess.to_vec(),
            stop: 0,
            #[cfg(test)]
            told: 0,
            compute_arz: true,
            repaired: vec![false; popsize],
            repair_z: p.repair_z,
            asked_x: DMatrix::zeros(dim, popsize),
            population_decoded: DMatrix::zeros(dim, popsize),
            pending: false,
            external_evaluations: 0,
            rng: Rng::new(p.seed.wrapping_add(p.runid as u64)),
            fitfun,
        }
    }

    /// Number of decision variables.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Number of offspring in each generation.
    pub fn popsize(&self) -> usize {
        self.popsize
    }
    /// Current termination code, or zero while the optimizer can continue.
    pub fn stop(&self) -> i32 {
        self.stop
    }

    fn normal_matrix(&mut self, rows: usize, cols: usize) -> DMatrix<f64> {
        // Column-major fill so the ask ordering is deterministic per seed.
        let mut m = DMatrix::zeros(rows, cols);
        for j in 0..cols {
            for i in 0..rows {
                m[(i, j)] = self.rng.gaussian();
            }
        }
        m
    }

    /// Sample `popsize` offspring; returns the encoded (normed) columns.
    fn ask_all(&mut self) -> DMatrix<f64> {
        self.arz = self.normal_matrix(self.dim, self.popsize);
        let mut xs = DMatrix::zeros(self.dim, self.popsize);
        for k in 0..self.popsize {
            let delta = (&self.bd * col(&self.arz, k)) * self.sigma;
            let cand = &self.xmean + delta;
            let feasible = self.fitfun.closest_feasible_normed(cand.as_slice());
            // REPAIR-Z: read only by `repair_arz` (`CmaesParams::repair_z: true`).
            self.repaired[k] = feasible.as_slice() != cand.as_slice();
            for i in 0..self.dim {
                xs[(i, k)] = feasible[i];
            }
        }
        self.compute_arz = false;
        xs
    }

    #[cfg(test)]
    fn tell_one(&mut self, y: f64, x: &DVector<f64>) {
        self.fitness[self.told] = if y.is_finite() { y } else { f64::MAX };
        self.arx.set_column(self.told, x);
        self.told += 1;
        if self.told == self.popsize {
            self.finish_generation();
            self.told = 0;
        }
    }

    fn tell_generation(&mut self, ys: &[f64]) {
        for (slot, &y) in self.fitness.iter_mut().zip(ys) {
            *slot = if y.is_finite() { y } else { f64::MAX };
        }
        self.finish_generation();
    }

    fn finish_generation(&mut self) {
        let feasible = self.fitfun.closest_feasible_normed(self.xmean.as_slice());
        self.xmean = DVector::from_vec(feasible);
        if self.compute_arz {
            // arz = BD^{-1} * ((arx - xmean) / sigma)
            let mut diff = self.arx.clone();
            for k in 0..self.popsize {
                for i in 0..self.dim {
                    diff[(i, k)] = (diff[(i, k)] - self.xmean[i]) / self.sigma;
                }
            }
            self.arz = self
                .external_standard_coordinates(&diff)
                .or_else(|| self.bd.clone().try_inverse().map(|inv| inv * diff))
                .unwrap_or_else(|| self.normal_matrix(self.dim, self.popsize));
        } else if self.repair_z {
            // REPAIR-Z: the one call of the repaired-sample update,
            // selected by `CmaesParams::repair_z: true`. Skipping it
            // (`false`, the default) keeps the z of the unrepaired
            // samples, the update of 0.3.0.
            self.repair_arz();
        }
        self.update_cma();
        self.iterations += 1;
    }

    // BD is built from an orthogonal eigenbasis and column scales. Check the
    // reconstruction before using the transpose as the inverse basis.
    fn external_standard_coordinates(&self, steps: &DMatrix<f64>) -> Option<DMatrix<f64>> {
        if self.dim < 64
            || self
                .diag_d
                .iter()
                .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        {
            return None;
        }
        let mut z = self.b.tr_mul(steps);
        for mut col in z.column_iter_mut() {
            col.component_div_assign(&self.diag_d);
        }
        if steps.iter().any(|v| !v.is_finite()) || z.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let scale = steps.amax();
        let residual = (&self.bd * &z - steps).amax();
        let tolerance = 128.0 * self.dim as f64 * f64::EPSILON * scale;
        (residual.is_finite() && residual <= tolerance).then_some(z)
    }

    /// Makes `arz` agree with the evaluated points: a sample moved into the
    /// bounds is told at its repaired point, so its `z` is recomputed as
    /// `D⁻¹ Bᵀ (x - m) / σ`. Otherwise the mean would follow the repaired
    /// points while the evolution paths and the rank-μ update followed the
    /// unrepaired samples; on problems whose samples hit the bounds that
    /// mismatch inflates the step size until the run stops (`stop_tol_upx`).
    ///
    /// REPAIR-Z: runs only with [`CmaesParams::repair_z`] set to `true`;
    /// with `false` (the default) the update uses the `z` of the unrepaired
    /// samples, as in 0.3.0. With `true` results change on every problem
    /// whose samples reach the bounds, including coordinated retry, which
    /// narrows the bounds around good solutions. A sample moved onto the
    /// bound at the mean gets `z = 0`; the guard in `update_covariance`
    /// keeps that zero norm out of the negative update. It has one call
    /// site, in `finish_generation`.
    fn repair_arz(&mut self) {
        for k in 0..self.popsize {
            if !self.repaired[k] {
                continue;
            }
            let y = (col(&self.arx, k) - &self.xmean) / self.sigma;
            let z = self.b.tr_mul(&y).component_div(&self.diag_d);
            self.arz.set_column(k, &z);
            self.repaired[k] = false;
        }
    }

    fn update_evolution_paths(&mut self, zmean: &DVector<f64>, xold: &DVector<f64>) -> bool {
        self.ps = &self.ps * (1.0 - self.cs)
            + (&self.b * zmean) * (self.cs * (2.0 - self.cs) * self.mueff).sqrt();
        self.normps = self.ps.norm();
        let hsig = self.normps
            / (1.0 - (1.0 - self.cs).powf(2.0 * self.iterations as f64)).sqrt()
            / self.chi_n
            < 1.4 + 2.0 / (self.dim as f64 + 1.0);
        self.pc *= 1.0 - self.cc;
        if hsig {
            self.pc += (&self.xmean - xold)
                * ((self.cc * (2.0 - self.cc) * self.mueff).sqrt() / self.sigma);
        }
        hsig
    }

    fn update_covariance(
        &mut self,
        hsig: bool,
        best_arx: &DMatrix<f64>,
        arindex: &[usize],
        xold: &DVector<f64>,
    ) -> f64 {
        let mut negccov = 0.0;
        if self.ccov1 + self.ccovmu > 0.0 {
            let dimf = self.dim as f64;
            // mu difference vectors: arpos = (best_arx - xold) / sigma
            let mut arpos = best_arx.clone();
            for k in 0..self.mu {
                for i in 0..self.dim {
                    arpos[(i, k)] = (arpos[(i, k)] - xold[i]) / self.sigma;
                }
            }
            let roneu = (&self.pc * self.pc.transpose()) * self.ccov1;
            let mut old_fac = if hsig {
                0.0
            } else {
                self.ccov1 * self.cc * (2.0 - self.cc)
            };
            old_fac += 1.0 - self.ccov1 - self.ccovmu;

            negccov = (1.0 - self.ccovmu) * 0.25 * self.mueff
                / ((dimf + 2.0).powf(1.5) + 2.0 * self.mueff);
            let negminresidualvariance = 0.66;
            let negalphaold = 0.5;

            // worst-mu columns of arz (arindex reversed, first mu)
            let rev: Vec<usize> = arindex.iter().rev().copied().collect();
            let worst_mu = &rev[0..self.mu];
            let mut arzneg = DMatrix::zeros(self.dim, self.mu);
            for (k, &src) in worst_mu.iter().enumerate() {
                arzneg.set_column(k, &col(&self.arz, src));
            }
            let arnorms: Vec<f64> = (0..self.mu).map(|k| arzneg.column(k).norm()).collect();
            let idxnorms = sort_index(&arnorms);
            let idx_reverse: Vec<usize> = idxnorms.iter().rev().copied().collect();
            // arnorms = arnorms[reverse] / arnorms[sorted]
            let ratio: Vec<f64> = (0..self.mu)
                .map(|k| arnorms[idx_reverse[k]] / arnorms[idxnorms[k]])
                .collect();
            let inv_idx = inverse_perm(&idxnorms);
            let arnorms_inv: Vec<f64> = (0..self.mu).map(|k| ratio[inv_idx[k]]).collect();

            // NEGATIVE-UPDATE GUARD: the negative update rescales each worst
            // sample by a ratio of step norms, so it divides by those norms.
            // A zero norm (a sample whose z is zero, for example one moved
            // onto the bounds at the mean when `repair_z` recomputes its z)
            // or a non-finite one would put NaN or infinity into the
            // covariance, after which every stop test compares NaN and the
            // run ends as if the step size had become small (stop code 2).
            // Then this generation makes no negative update: `negccov` is 0
            // and only the positive (rank-one and rank-μ) parts apply. With
            // finite nonzero norms and finite ratios the update is unchanged
            // bit for bit.
            let usable = arnorms.iter().all(|n| n.is_finite() && *n > 0.0)
                && arnorms_inv.iter().all(|r| r.is_finite());
            if !usable {
                let rankmu = &arpos * DMatrix::from_diagonal(&self.weights) * arpos.transpose();
                self.c = &self.c * old_fac + roneu + rankmu * self.ccovmu;
                return 0.0;
            }

            // sqarnw = (arnorms_inv^2) . weights
            let sqarnw: f64 = (0..self.mu)
                .map(|k| arnorms_inv[k] * arnorms_inv[k] * self.weights[k])
                .sum();
            let negcov_max = (1.0 - negminresidualvariance) / sqarnw;
            if negccov > negcov_max {
                negccov = negcov_max;
            }
            // scale each column k of arzneg by arnorms_inv[k]
            for k in 0..self.mu {
                let s = arnorms_inv[k];
                for i in 0..self.dim {
                    arzneg[(i, k)] *= s;
                }
            }
            let artmp = &self.bd * &arzneg;
            let w = DMatrix::from_diagonal(&self.weights);
            let cneg = &artmp * &w * artmp.transpose();

            old_fac += negalphaold * negccov;
            let rankmu = &arpos * &w * arpos.transpose();
            let s = self.ccovmu + (1.0 - negalphaold) * negccov;
            self.c = &self.c * old_fac + roneu + rankmu * s - cneg * negccov;
        }
        negccov
    }

    fn update_bd(&mut self, negccov: f64) {
        let denom = self.ccov1 + self.ccovmu + negccov;
        if denom > 0.0 && (self.iterations as f64) % (1.0 / denom / self.dim as f64 / 10.0) < 1.0 {
            // Keep covariance adaptation at its original cadence. A basis
            // computed for the immediately preceding generation can be
            // reused once in the larger, automatic-gap problems.
            if self.allow_basis_reuse
                && self.last_basis_update == self.iterations - 1
                && (0..self.dim).all(|i| {
                    let variance = self.c[(i, i)];
                    variance.is_finite() && variance > 0.0
                })
            {
                return;
            }
            self.last_basis_update = self.iterations;
            // enforce symmetry
            let mut sym = self.c.clone();
            for i in 0..self.dim {
                for j in (i + 1)..self.dim {
                    let avg = 0.5 * (sym[(i, j)] + sym[(j, i)]);
                    sym[(i, j)] = avg;
                    sym[(j, i)] = avg;
                }
            }
            self.c = sym.clone();
            let eig = sym.symmetric_eigen();
            let mut diag_d = eig.eigenvalues.clone();
            self.b = eig.eigenvectors;
            if diag_d.min() <= 0.0 {
                for i in 0..self.dim {
                    if diag_d[i] < 0.0 {
                        diag_d[i] = 0.0;
                    }
                }
                let tfac = diag_d.max() / 1e14;
                for i in 0..self.dim {
                    self.c[(i, i)] += tfac;
                    diag_d[i] += tfac;
                }
            }
            if diag_d.max() > 1e14 * diag_d.min() {
                let tfac = diag_d.max() / 1e14 - diag_d.min();
                for i in 0..self.dim {
                    self.c[(i, i)] += tfac;
                    diag_d[i] += tfac;
                }
            }
            self.diag_c = self.c.diagonal();
            diag_d = diag_d.map(|v| v.sqrt());
            self.diag_d = diag_d;
            // BD = B * diag(diag_d)
            let mut bd = self.b.clone();
            for j in 0..self.dim {
                for i in 0..self.dim {
                    bd[(i, j)] *= self.diag_d[j];
                }
            }
            self.bd = bd;
        }
    }

    fn update_cma(&mut self) {
        let arindex = sort_index(self.fitness.as_slice());
        let xold = self.xmean.clone();
        let best_index = &arindex[0..self.mu];

        let mut best_arx = DMatrix::zeros(self.dim, self.mu);
        let mut best_arz = DMatrix::zeros(self.dim, self.mu);
        for (k, &idx) in best_index.iter().enumerate() {
            best_arx.set_column(k, &col(&self.arx, idx));
            best_arz.set_column(k, &col(&self.arz, idx));
        }
        self.xmean = &best_arx * &self.weights;
        let zmean = &best_arz * &self.weights;
        let hsig = self.update_evolution_paths(&zmean, &xold);

        self.sigma *= f64::exp(f64::min(
            1.0,
            (self.normps / self.chi_n - 1.0) * self.cs / self.damps,
        ));
        let best_fitness = self.fitness[arindex[0]];
        let worst_fitness = self.fitness[arindex[self.popsize - 1]];
        if self.best_value > best_fitness {
            self.best_value = best_fitness;
            self.best_x = self.fitfun.decode(col(&best_arx, 0).as_slice());
            if self.stopfitness.is_finite() && best_fitness < self.stopfitness {
                self.stop = 1;
                return;
            }
        }
        if self.iterations >= self.last_update + self.lazy_update_gap as i32 {
            self.last_update = self.iterations;
            // With the guard in `update_covariance` the update makes no
            // non-finite covariance from finite inputs, so a NaN cannot end
            // the run as a small-step stop (code 2) below.
            #[cfg(debug_assertions)]
            let finite_inputs = all_finite(&self.c)
                && all_finite(&self.arz)
                && all_finite(&self.bd)
                && all_finite(&best_arx)
                && self.pc.iter().all(|v| v.is_finite())
                && xold.iter().all(|v| v.is_finite())
                && self.sigma.is_finite()
                && self.sigma > 0.0;
            let negccov = self.update_covariance(hsig, &best_arx, &arindex, &xold);
            #[cfg(debug_assertions)]
            debug_assert!(
                !finite_inputs || all_finite(&self.c),
                "CMA-ES covariance update made a non-finite covariance"
            );
            self.update_bd(negccov);
            let sqrt_diag_c = self.diag_c.map(|v| v.sqrt());
            let mut all_below = true;
            for i in 0..self.dim {
                if self.sigma * f64::max(self.pc[i].abs(), sqrt_diag_c[i]) > self.stop_tol_x {
                    all_below = false;
                    break;
                }
            }
            if all_below {
                self.stop = 2;
                return;
            }
            for i in 0..self.dim {
                if self.sigma * sqrt_diag_c[i] > self.stop_tol_upx {
                    self.stop = 3;
                }
            }
            if self.stop > 0 {
                return;
            }
        }
        let history_best = self
            .fitness_history
            .iter()
            .cloned()
            .fold(f64::MAX, f64::min);
        let history_worst = self
            .fitness_history
            .iter()
            .cloned()
            .fold(f64::MIN, f64::max);
        if self.iterations > 2
            && f64::max(history_worst, worst_fitness) - f64::min(history_best, best_fitness)
                < self.stop_tol_fun
        {
            self.stop = 4;
            return;
        }
        if self.iterations as usize > self.fitness_history.len()
            && history_worst - history_best < self.stop_tol_hist_fun
        {
            self.stop = 5;
            return;
        }
        if self.diag_d.max() / self.diag_d.min() > 1e7 / self.accuracy.sqrt() {
            self.stop = 6;
            return;
        }
        // flat-fitness step-size adjustments
        let flat_idx = arindex[self.popsize / 4];
        if self.best_value == self.fitness[flat_idx] {
            self.sigma *= f64::exp(0.2 + self.cs / self.damps);
        }
        if self.iterations > 2
            && f64::max(history_worst, best_fitness) - f64::min(history_best, best_fitness) == 0.0
        {
            self.sigma *= f64::exp(0.2 + self.cs / self.damps);
        }
        // shift history
        for i in (1..self.fitness_history.len()).rev() {
            self.fitness_history[i] = self.fitness_history[i - 1];
        }
        self.fitness_history[0] = best_fitness;
    }

    /// Run the full generational loop, evaluating each population through
    /// `obj` with the requested worker count.
    pub fn optimize(&mut self, obj: &impl Objective, workers: i32) -> AcmaResult {
        self.optimize_until(obj, workers, &|| false)
    }

    /// Like [`Self::optimize`], stopping before the next population.
    pub fn optimize_until(
        &mut self,
        obj: &impl Objective,
        workers: i32,
        stop: &dyn Fn() -> bool,
    ) -> AcmaResult {
        self.iterations = 0;
        self.fitfun.reset_evaluations();
        while self.fitfun.evaluations() < self.max_evaluations && !self.fitfun.terminate() {
            if stop() {
                break;
            }
            let xs = self.ask_all();
            let ys = self
                .fitfun
                .eval_population_scalar_flat(xs.as_slice(), self.dim, obj, workers);
            if self.stop == 0 {
                self.arx = xs;
                self.tell_generation(&ys);
            }
            if self.stop != 0 {
                break;
            }
        }
        self.make_result(self.fitfun.evaluations())
    }

    fn make_result(&self, evaluations: u64) -> AcmaResult {
        AcmaResult {
            x: self.best_x.clone(),
            y: self.best_value,
            evaluations,
            iterations: self.iterations,
            stop: self.stop,
        }
    }

    // ---- ask/tell interface (mirrors AcmaState::Impl) ----

    fn decode_population(&self, encoded: &DMatrix<f64>) -> DMatrix<f64> {
        let mut decoded = DMatrix::zeros(self.dim, self.popsize);
        for p in 0..self.popsize {
            let feasible = self
                .fitfun
                .closest_feasible_normed(col(encoded, p).as_slice());
            let dec = self.fitfun.decode(&feasible);
            for i in 0..self.dim {
                decoded[(i, p)] = dec[i];
            }
        }
        decoded
    }

    fn encode_population(&self, decoded: &DMatrix<f64>) -> DMatrix<f64> {
        let mut encoded = DMatrix::zeros(self.dim, self.popsize);
        for p in 0..self.popsize {
            let enc = self.fitfun.encode(col(decoded, p).as_slice());
            for i in 0..self.dim {
                encoded[(i, p)] = enc[i];
            }
        }
        encoded
    }

    /// Ask for a decoded population of `popsize` rows (rows = individuals).
    ///
    /// The batch stays pending until it is told. Calling `ask` again before
    /// that draws a new batch that replaces the pending one; the replaced
    /// batch can no longer be told.
    pub fn ask(&mut self) -> Vec<Vec<f64>> {
        self.ask_flat();
        self.population()
    }

    /// Ask for a decoded population stored as `popsize` contiguous candidates,
    /// each with `dim` coordinates.
    ///
    /// As with [`ask`](Self::ask), this draws a new population and replaces
    /// any previous pending batch. The slice borrows optimizer storage.
    pub fn ask_flat(&mut self) -> &[f64] {
        self.asked_x = self.ask_all();
        self.population_decoded = self.decode_population(&self.asked_x);
        self.pending = true;
        self.population_decoded.as_slice()
    }

    /// Tell one fitness value per row of the population returned by
    /// [`ask`](Cmaes::ask), in the same order. Returns the termination code.
    ///
    /// # Panics
    ///
    /// Panics if no batch is pending or if `ys` does not have `popsize`
    /// values. Use [`Cmaes::try_tell`] to receive these as errors instead.
    pub fn tell(&mut self, ys: &[f64]) -> i32 {
        self.try_tell(ys).expect("invalid CMA-ES tell call")
    }

    /// Fallible tell variant validating call order and batch length. A
    /// rejected call changes no optimizer state.
    ///
    /// # Errors
    ///
    /// Returns an error if no batch is pending (no [`ask`](Cmaes::ask) since
    /// the last successful tell or [`tell_x`](Cmaes::tell_x)) or if `ys` does
    /// not have `popsize` values.
    pub fn try_tell(&mut self, ys: &[f64]) -> Result<i32, &'static str> {
        if !self.pending {
            return Err(CMA_NOT_PENDING);
        }
        if ys.len() != self.popsize {
            return Err(CMA_BATCH_LENGTH);
        }
        self.pending = false;
        std::mem::swap(&mut self.arx, &mut self.asked_x);
        self.tell_generation(ys);
        self.compute_arz = false;
        self.external_evaluations += ys.len() as u64;
        Ok(self.stop)
    }

    /// Tell fitness values for an externally supplied decoded population of
    /// `popsize` rows, for example repaired versions of the asked rows.
    ///
    /// No pending [`ask`](Cmaes::ask) is needed: the supplied population
    /// replaces the asked one, and a pending batch is consumed.
    ///
    /// # Panics
    ///
    /// Panics if `ys` does not have `popsize` values, if `xs_decoded` does
    /// not have one point per value or if a point does not have `dim`
    /// coordinates. Use [`Cmaes::try_tell_x`] to receive these as errors
    /// instead.
    pub fn tell_x(&mut self, ys: &[f64], xs_decoded: &[Vec<f64>]) -> i32 {
        self.try_tell_x(ys, xs_decoded)
            .expect("invalid CMA-ES tell_x call")
    }

    /// Fallible [`tell_x`](Cmaes::tell_x) variant validating the shapes. A
    /// rejected call changes no optimizer state.
    ///
    /// # Errors
    ///
    /// Returns an error if `ys` does not have `popsize` values, if
    /// `xs_decoded` does not have one point per value or if a point does not
    /// have `dim` coordinates.
    pub fn try_tell_x(&mut self, ys: &[f64], xs_decoded: &[Vec<f64>]) -> Result<i32, &'static str> {
        if ys.len() != self.popsize {
            return Err(CMA_BATCH_LENGTH);
        }
        if xs_decoded.len() != ys.len() {
            return Err(CMA_POINTS);
        }
        if xs_decoded.iter().any(|row| row.len() != self.dim) {
            return Err(CMA_POINT_WIDTH);
        }
        let mut decoded = DMatrix::zeros(self.dim, self.popsize);
        for (p, row) in xs_decoded.iter().enumerate() {
            for i in 0..self.dim {
                decoded[(i, p)] = row[i];
            }
        }
        self.pending = false;
        self.asked_x = self.encode_population(&decoded);
        self.population_decoded = decoded;
        // The update takes the z of the supplied points, also after an ask
        // (whose z belong to the asked points).
        self.compute_arz = true;
        std::mem::swap(&mut self.arx, &mut self.asked_x);
        self.tell_generation(ys);
        self.external_evaluations += ys.len() as u64;
        Ok(self.stop)
    }

    /// Current decoded population (rows = individuals).
    pub fn population(&self) -> Vec<Vec<f64>> {
        self.population_decoded
            .column_iter()
            .map(|column| column.as_slice().to_vec())
            .collect()
    }

    /// Result snapshot for the ask/tell interface.
    pub fn result(&self) -> AcmaResult {
        self.make_result(self.external_evaluations)
    }
}

#[cfg(test)]
mod tests {
    use super::{ActiveCmaes as Cmaes, *};

    #[test]
    fn automatic_gap_reuses_a_fresh_basis_once_and_checks_the_diagonal() {
        let dim = 64;
        let mut es = Cmaes::new(
            Fitness::new(dim, 1, vec![], vec![]),
            &vec![0.4; dim],
            &[0.3],
            &CmaesParams::default(),
        );
        es.iterations = 1;
        es.update_bd(0.0);
        assert_eq!(es.last_basis_update, 1);
        es.c[(1, 1)] = 2.0;
        es.iterations = 2;
        es.update_bd(0.0);
        assert_eq!(es.last_basis_update, 1);
        assert_eq!(es.diag_c[1], 1.0);
        es.iterations = 3;
        es.update_bd(0.0);
        assert_eq!(es.last_basis_update, 3);
        assert_eq!(es.diag_c[1], 2.0);
        es.c[(2, 2)] = -0.01;
        es.iterations = 4;
        es.update_bd(0.0);
        assert_eq!(es.last_basis_update, 4);
        assert!(es.diag_d.iter().all(|v| v.is_finite() && *v > 0.0));

        let mut manual = Cmaes::new(
            Fitness::new(dim, 1, vec![], vec![]),
            &vec![0.4; dim],
            &[0.3],
            &CmaesParams {
                update_gap: 0,
                ..Default::default()
            },
        );
        manual.update_bd(0.0);
        manual.iterations = 2;
        manual.update_bd(0.0);
        assert_eq!(manual.last_basis_update, 2);
    }

    #[test]
    fn borrowed_batch_matches_owned_ask_and_replaces_pending_rows() {
        let mut flat = cma(7);
        let mut owned = cma(7);
        for _ in 0..12 {
            assert_eq!(
                flat.ask_flat(),
                owned.ask().into_iter().flatten().collect::<Vec<_>>()
            );
            let rows = owned.ask();
            let scores: Vec<_> = rows.iter().map(|x| rosen(x)).collect();
            assert_eq!(flat.ask_flat(), rows.concat());
            assert_eq!(flat.population(), rows);
            assert_eq!(flat.try_tell(&scores), owned.try_tell(&scores));
            assert_eq!(summary(&flat.result()), summary(&owned.result()));
        }
    }

    #[test]
    fn large_external_population_inverse_checks_the_forward_transform() {
        let dim = 64;
        let mut es = Cmaes::new(
            Fitness::new(dim, 1, vec![], vec![]),
            &vec![0.3; dim],
            &vec![0.2; dim],
            &CmaesParams::default(),
        );
        // Rotate in the first two axes and give them unequal scales.
        let (s, c) = 0.73_f64.sin_cos();
        es.b[(0, 0)] = c;
        es.b[(1, 0)] = s;
        es.b[(0, 1)] = -s;
        es.b[(1, 1)] = c;
        es.diag_d[1] = 0.3;
        es.bd = &es.b * DMatrix::from_diagonal(&es.diag_d);
        let rhs = DMatrix::from_fn(dim, 4, |i, j| (i as f64 * 0.17 + j as f64).cos());
        let z = es.external_standard_coordinates(&rhs).unwrap();
        assert!((&es.bd * z - &rhs).amax() < 1e-12);
        es.b[(0, 0)] += 0.1;
        assert!(es.external_standard_coordinates(&rhs).is_none());
        es.diag_d[0] = 0.0;
        assert!(es.external_standard_coordinates(&rhs).is_none());
    }

    fn run(name: &str, obj: impl Objective, dim: usize, lo: f64, hi: f64, seed: u64) -> f64 {
        let fit = Fitness::bounded(dim, 1, &vec![lo; dim], &vec![hi; dim]);
        let mut fit = fit;
        fit.set_normalize(true);
        let guess = vec![0.5 * (lo + hi); dim];
        let params = CmaesParams {
            popsize: 31,
            max_evaluations: 5000,
            seed,
            ..Default::default()
        };
        let mut opt = Cmaes::new(fit, &guess, &[0.3], &params);
        let r = opt.optimize(&obj, 1);
        assert!(r.evaluations > 0, "{name} made no evaluations");
        r.y
    }

    fn sphere(x: &[f64]) -> f64 {
        x.iter().map(|v| v * v).sum()
    }

    fn rosen(x: &[f64]) -> f64 {
        (0..x.len() - 1)
            .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
            .sum()
    }

    #[test]
    fn minimizes_sphere() {
        let y = run("sphere", sphere as fn(&[f64]) -> f64, 5, -5.0, 5.0, 1);
        assert!(y < 1e-6, "sphere not solved: {y}");
    }

    #[test]
    fn minimizes_rosenbrock() {
        // Median over a few seeds should be small; Rosenbrock is harder.
        let mut vals: Vec<f64> = (0..5)
            .map(|s| run("rosen", rosen as fn(&[f64]) -> f64, 5, -5.0, 5.0, s))
            .collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(vals[2] < 1.0, "rosenbrock median too large: {vals:?}");
    }

    /// Samples moved into the bounds are told at their repaired points, so
    /// the `z` the update uses must reproduce those points:
    /// `x = m + σ · B D z`.
    #[test]
    fn repaired_samples_get_the_z_of_the_repaired_point() {
        let dim = 6;
        let mut fit = Fitness::bounded(dim, 1, &vec![-1.0; dim], &vec![1.0; dim]);
        fit.set_normalize(true);
        let params = CmaesParams {
            popsize: 12,
            seed: 3,
            repair_z: true,
            ..Default::default()
        };
        // A mean near a corner: some samples leave the box, some do not.
        let mut es = Cmaes::new(fit, &vec![0.7; dim], &[0.3], &params);
        let xs = es.ask_all();
        let repaired = es.repaired.iter().filter(|&&r| r).count();
        assert!(repaired > 0 && repaired < 12, "{repaired} samples repaired");
        let distance = |es: &Cmaes, k: usize| {
            let x = &es.xmean + (&es.bd * col(&es.arz, k)) * es.sigma;
            (x - col(&xs, k)).norm()
        };
        let flags = es.repaired.clone();
        for (k, &r) in flags.iter().enumerate() {
            // Before the repair only unrepaired samples agree.
            assert_eq!(distance(&es, k) > 1e-12, r);
        }
        es.arx = xs.clone();
        es.repair_arz();
        for k in 0..12 {
            assert!(distance(&es, k) < 1e-12, "sample {k}");
        }
    }

    /// Half of the optimum of this sphere lies outside the box, so samples
    /// keep being moved onto the bounds. The constrained optimum is 10
    /// (`x_i = 1` for `i < 10`).
    fn sphere_beyond_the_bounds(seed: u64, repair_z: bool) -> AcmaResult {
        let dim = 20;
        let sphere = |x: &[f64]| {
            x.iter()
                .enumerate()
                .map(|(i, v)| (v - if i < 10 { 2.0 } else { 0.3 }).powi(2))
                .sum::<f64>()
        };
        let mut fit = Fitness::bounded(dim, 1, &vec![-1.0; dim], &vec![1.0; dim]);
        fit.set_normalize(true);
        let params = CmaesParams {
            popsize: 16,
            max_evaluations: 20_000,
            seed,
            repair_z,
            ..Default::default()
        };
        let mut es = Cmaes::new(fit, &vec![0.0; dim], &[0.3], &params);
        es.optimize(&sphere, 1)
    }

    /// With the `z` of the evaluated points (`repair_z: true`) the run keeps
    /// improving until it is close to the constrained optimum.
    #[test]
    fn repaired_samples_do_not_inflate_the_step_size() {
        for seed in 1..=5 {
            let r = sphere_beyond_the_bounds(seed, true);
            assert!(r.y < 11.0, "seed {seed}: {} (stop {})", r.y, r.stop);
            assert!(r.evaluations > 2000, "seed {seed}: stopped early");
        }
    }

    /// With the unrepaired `z` (`repair_z: false`, the update of 0.3.0) the
    /// evolution path keeps reporting steps beyond the bounds that the mean
    /// cannot make; the step size grows until the run stops (`stop_tol_upx`)
    /// after about 1000 evaluations, 4 to 6 above the optimum. The thresholds
    /// lie between both settings: with `true` these seeds end below 10.8
    /// after more than 2300 evaluations.
    #[test]
    fn without_repair_z_the_step_size_grows_until_the_run_stops() {
        for seed in 1..=5 {
            let r = sphere_beyond_the_bounds(seed, false);
            assert!(r.y > 12.5, "seed {seed}: {} (stop {})", r.y, r.stop);
            assert!(r.evaluations < 1800, "seed {seed}: {}", r.evaluations);
        }
    }

    /// The default is the update of 0.3.0.
    #[test]
    fn repair_z_is_off_by_default() {
        assert!(!CmaesParams::default().repair_z);
    }

    /// One variable on [0, 1], started at the lower bound: every sample below
    /// the bound is moved onto it, which is the mean, so with
    /// `repair_z: true` its z is zero.
    fn one_variable_from_the_lower_bound(repair_z: bool) -> (Cmaes, AcmaResult) {
        let mut fit = Fitness::bounded(1, 1, &[0.0], &[1.0]);
        fit.set_normalize(true);
        let params = CmaesParams {
            popsize: 31,
            max_evaluations: 3100,
            seed: 3,
            repair_z,
            ..Default::default()
        };
        let mut es = Cmaes::new(fit, &[0.0], &[0.15], &params);
        let r = es.optimize(&|x: &[f64]| (x[0] - 0.3).powi(2), 1);
        (es, r)
    }

    /// A zero step norm among the worst samples used to put NaN into the
    /// covariance through the negative update; the run then stopped after
    /// the first generation (stop code 2, 31 evaluations, 0.022). The guard
    /// skips the negative update for that generation.
    #[test]
    fn a_sample_moved_onto_the_mean_keeps_the_state_finite() {
        for repair_z in [true, false] {
            let (es, r) = one_variable_from_the_lower_bound(repair_z);
            assert!(
                r.iterations > 1,
                "{repair_z}: stopped after {} evaluations",
                r.evaluations
            );
            assert!(es.c.iter().all(|v| v.is_finite()), "{repair_z}: {}", es.c);
            assert!(
                es.sigma.is_finite() && es.sigma > 0.0,
                "{repair_z}: {}",
                es.sigma
            );
            assert!(es.xmean.iter().all(|v| v.is_finite()));
            assert!(r.y < 1e-12, "{repair_z}: {} (stop {})", r.y, r.stop);
            assert!((r.x[0] - 0.3).abs() < 1e-5, "{repair_z}: {:?}", r.x);
        }
    }

    /// Runs whose samples never reach the bounds do not depend on
    /// `repair_z`: no sample is repaired, so `repair_arz` changes nothing.
    #[test]
    fn repair_z_does_not_change_runs_inside_the_bounds() {
        let run = |repair_z: bool| {
            let mut fit = Fitness::bounded(4, 1, &[-1e3; 4], &[1e3; 4]);
            fit.set_normalize(true);
            let params = CmaesParams {
                popsize: 10,
                max_evaluations: 3000,
                seed: 5,
                repair_z,
                ..Default::default()
            };
            let mut es = Cmaes::new(fit, &[1.0, -2.0, 0.5, 3.0], &[1e-3], &params);
            loop {
                let pop = es.ask();
                assert!(es.repaired.iter().all(|&r| !r), "a sample was repaired");
                let ys: Vec<f64> = pop.iter().map(|x| sphere(x)).collect();
                if es.tell(&ys) != 0 {
                    break;
                }
            }
            let r = es.result();
            let bits: Vec<u64> = r.x.iter().map(|v| v.to_bits()).collect();
            (bits, r.y.to_bits(), r.evaluations, r.iterations, r.stop)
        };
        let on = run(true);
        assert!(on.2 > 500, "the run stopped after {} evaluations", on.2);
        assert_eq!(on, run(false));
    }

    #[test]
    fn ask_tell_matches_optimize_shape() {
        let fit = {
            let mut f = Fitness::bounded(3, 1, &[-5.0, -5.0, -5.0], &[5.0, 5.0, 5.0]);
            f.set_normalize(true);
            f
        };
        let params = CmaesParams {
            popsize: 12,
            max_evaluations: 2000,
            seed: 42,
            ..Default::default()
        };
        let mut opt = Cmaes::new(fit, &[0.0, 0.0, 0.0], &[0.3], &params);
        for _ in 0..50 {
            let pop = opt.ask();
            assert_eq!(pop.len(), 12);
            assert_eq!(pop[0].len(), 3);
            let ys: Vec<f64> = pop.iter().map(|x| sphere(x)).collect();
            if opt.tell(&ys) != 0 {
                break;
            }
        }
        assert!(opt.result().y < 1e-3, "ask/tell did not converge");
    }

    fn cma(seed: u64) -> Cmaes {
        let mut fit = Fitness::bounded(3, 1, &[-5.0; 3], &[5.0; 3]);
        fit.set_normalize(true);
        let params = CmaesParams {
            popsize: 12,
            max_evaluations: 2000,
            seed,
            ..Default::default()
        };
        Cmaes::new(fit, &[1.0, -2.0, 0.5], &[0.3], &params)
    }

    fn summary(r: &AcmaResult) -> (Vec<f64>, f64, u64, i32, i32) {
        (r.x.clone(), r.y, r.evaluations, r.iterations, r.stop)
    }

    /// One ask/tell pair is one generation of the `ask_all`/`tell_one`
    /// sequence the interface is built from. (`optimize` restarts the
    /// iteration count at zero and so follows a different path.)
    #[test]
    fn ask_tell_equals_the_generation_reference() {
        let mut reference = cma(7);
        let mut driven = cma(7);
        for _ in 0..40 {
            let encoded = reference.ask_all();
            let decoded = reference.decode_population(&encoded);
            let rows: Vec<Vec<f64>> = (0..12)
                .map(|p| col(&decoded, p).as_slice().to_vec())
                .collect();
            let xs = driven.ask();
            assert_eq!(xs, rows);
            let ys: Vec<f64> = xs.iter().map(|x| rosen(x)).collect();
            reference.told = 0;
            for (p, &y) in ys.iter().enumerate() {
                reference.tell_one(y, &col(&encoded, p));
            }
            assert_eq!(driven.tell(&ys), reference.stop);
        }
        assert_eq!(driven.xmean, reference.xmean);
        assert_eq!(driven.sigma, reference.sigma);
        assert_eq!(
            summary(&driven.result()),
            summary(&reference.make_result(40 * 12))
        );
    }

    /// Rejected tells (none pending, short, long, repeated, mismatched
    /// `tell_x` points) change nothing: the run continues exactly as one
    /// without them.
    #[test]
    fn rejected_tells_leave_the_state_unchanged() {
        let run = |reject: bool| {
            let mut es = cma(9);
            if reject {
                assert_eq!(es.try_tell(&[]), Err(CMA_NOT_PENDING));
                assert_eq!(es.try_tell(&[1.0; 12]), Err(CMA_NOT_PENDING));
            }
            let mut asked = Vec::new();
            for generation in 0..6 {
                let xs = es.ask();
                let ys: Vec<f64> = xs.iter().map(|x| rosen(x)).collect();
                if reject {
                    assert_eq!(es.try_tell(&ys[..11]), Err(CMA_BATCH_LENGTH));
                    let long = [ys.as_slice(), &[0.0]].concat();
                    assert_eq!(es.try_tell(&long), Err(CMA_BATCH_LENGTH));
                    assert_eq!(es.try_tell_x(&ys[..11], &xs[..11]), Err(CMA_BATCH_LENGTH));
                    assert_eq!(es.try_tell_x(&long, &xs), Err(CMA_BATCH_LENGTH));
                    assert_eq!(es.try_tell_x(&ys, &xs[..11]), Err(CMA_POINTS));
                    let wide: Vec<Vec<f64>> =
                        xs.iter().map(|x| [x.as_slice(), &[0.0]].concat()).collect();
                    assert_eq!(es.try_tell_x(&ys, &wide), Err(CMA_POINT_WIDTH));
                }
                if generation % 2 == 0 {
                    assert_eq!(es.try_tell(&ys), Ok(0));
                } else {
                    assert_eq!(es.try_tell_x(&ys, &xs), Ok(0));
                }
                if reject {
                    assert_eq!(es.try_tell(&ys), Err(CMA_NOT_PENDING));
                }
                asked.push(xs);
            }
            asked.push(es.ask());
            (asked, es.population(), summary(&es.result()))
        };
        assert_eq!(run(true), run(false));
    }

    /// `tell_x` updates from the supplied points: a pending ask, whose
    /// samples differ from them, does not change the update.
    #[test]
    fn tell_x_after_an_ask_updates_from_the_supplied_points() {
        let mut asked = cma(5);
        let mut fresh = cma(5);
        let xs: Vec<Vec<f64>> = asked
            .ask()
            .iter()
            .map(|x| x.iter().map(|v| 0.5 * v + 0.1).collect())
            .collect();
        let ys: Vec<f64> = xs.iter().map(|x| rosen(x)).collect();
        asked.tell_x(&ys, &xs);
        fresh.tell_x(&ys, &xs);
        assert_eq!(asked.xmean, fresh.xmean);
        assert_eq!(asked.sigma, fresh.sigma);
        assert_eq!(asked.c, fresh.c);
    }

    #[test]
    #[should_panic(expected = "CMA-ES tell batch length must equal popsize")]
    fn tell_panics_on_a_short_batch() {
        let mut es = cma(1);
        let xs = es.ask();
        es.tell(&vec![0.0; xs.len() - 1]);
    }

    #[test]
    #[should_panic(expected = "CMA-ES tell batch length must equal popsize")]
    fn tell_panics_on_a_long_batch() {
        let mut es = cma(1);
        let xs = es.ask();
        es.tell(&vec![0.0; xs.len() + 1]);
    }

    #[test]
    #[should_panic(expected = "CMA-ES tell called without a pending ask batch")]
    fn tell_panics_without_a_pending_ask() {
        let mut es = cma(1);
        es.tell(&[0.0; 12]);
    }

    #[test]
    #[should_panic(expected = "CMA-ES tell batch length must equal popsize")]
    fn tell_x_panics_on_a_short_batch() {
        let mut es = cma(1);
        let xs = es.ask();
        es.tell_x(&[0.0; 11], &xs[..11]);
    }

    #[test]
    #[should_panic(expected = "CMA-ES tell_x needs one decoded point per value")]
    fn tell_x_panics_on_mismatched_points() {
        let mut es = cma(1);
        let xs = es.ask();
        es.tell_x(&[0.0; 12], &xs[..11]);
    }

    #[test]
    fn external_population_defaults_getters_and_stop_fitness() {
        let mut fit = Fitness::bounded(3, 1, &[-2.0; 3], &[2.0; 3]);
        fit.set_normalize(true);
        let params = CmaesParams {
            popsize: 0,
            stop_fitness: 0.0,
            stop_tol_hist_fun: 0.0,
            update_gap: 0,
            seed: 19,
            ..Default::default()
        };
        let mut optimizer = Cmaes::new(fit, &[0.5; 3], &[0.2, 0.3, 0.4], &params);
        assert_eq!(optimizer.dim(), 3);
        assert!(optimizer.popsize() >= 4);
        assert_eq!(optimizer.stop(), 0);
        let population = vec![vec![0.25; 3]; optimizer.popsize()];
        let values = vec![-1.0; optimizer.popsize()];
        assert_eq!(optimizer.tell_x(&values, &population), 1);
        assert_eq!(optimizer.stop(), 1);
        assert_eq!(optimizer.population(), population);
        assert_eq!(optimizer.result().evaluations, values.len() as u64);
        assert_eq!(optimizer.result().y, -1.0);
    }
}
