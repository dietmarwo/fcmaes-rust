// SPDX-License-Identifier: Apache-2.0
// Copyright 1996, 2003, 2007, 2013 Nikolaus Hansen.
// Rust adaptation of the reference ANSI C CMA-ES, revision 4450d3d.

mod coordinates;
mod eigen;
mod random;

use super::{
    AcmaResult, CMA_BATCH_LENGTH, CMA_NOT_PENDING, CMA_POINT_WIDTH, CMA_POINTS, CmaesParams,
};
use crate::fitness::{Fitness, NAN_REPLACEMENT, Objective};
use coordinates::Coordinates;
#[cfg(any(unix, windows))]
use cpu_time::ProcessTime as Clock;
use random::Random;
#[cfg(not(any(unix, windows)))]
use std::time::Instant as Clock;

struct Parameters {
    weights: Vec<f64>,
    parent_mass: f64,
    sigma_path_rate: f64,
    covariance_path_rate: f64,
    covariance_rate: f64,
    damping: f64,
    gaussian_norm: f64,
    refresh_interval: f64,
    max_evaluations: u64,
    max_generations: f64,
    target: f64,
    tolerance: f64,
    history_tolerance: f64,
}

impl Parameters {
    fn new(dim: usize, population: usize, p: &CmaesParams) -> Self {
        let n = dim as f64;
        let mu = if p.mu > 0 {
            p.mu as usize
        } else {
            population / 2
        };
        assert!(
            mu > 0 && mu <= population,
            "CMA-ES parents must be within the population"
        );
        let mut weights: Vec<_> = (1..=mu)
            .map(|rank| (mu as f64 + 1.0).ln() - (rank as f64).ln())
            .collect();
        let (sum, squares) = weights
            .iter()
            .fold((0.0, 0.0), |(sum, squares), &w| (sum + w, squares + w * w));
        let parent_mass = sum * sum / squares;
        for w in &mut weights {
            *w /= sum;
        }
        let cs = (parent_mass + 2.0) / (n + parent_mass + 3.0);
        let cc = 4.0 / (n + 4.0);
        // The C reference uses the rounded constant in this coefficient.
        #[allow(clippy::approx_constant)]
        let rank_one = 2.0 / ((n + 1.4142) * (n + 1.4142));
        let rank_mu = ((2.0 * parent_mass - 1.0) / ((n + 2.0) * (n + 2.0) + parent_mass)).min(1.0);
        let covariance_rate = (1.0 / parent_mass) * rank_one + (1.0 - 1.0 / parent_mass) * rank_mu;

        // The reference initializes from its strategy horizon, then accepts a runtime cap.
        let horizon = 900.0 * (n + 3.0) * (n + 3.0);
        let generations = horizon / population as f64;
        let damping = (1.0 + 2.0 * (((parent_mass - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0))
            * (1.0 - n / (1e-6 + generations)).max(0.3)
            + cs;
        Self {
            weights,
            parent_mass,
            sigma_path_rate: cs,
            covariance_path_rate: cc,
            covariance_rate,
            damping,
            gaussian_norm: n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
            refresh_interval: if p.update_gap < 0 {
                1.0 / covariance_rate / n / 10.0
            } else {
                p.update_gap as f64
            },
            max_evaluations: if p.max_evaluations == CmaesParams::DEFAULT_EVALUATIONS {
                horizon as u64
            } else {
                p.max_evaluations
            },
            max_generations: generations.ceil(),
            target: p.stop_fitness,
            tolerance: 1e-12 * p.accuracy,
            history_tolerance: if p.stop_tol_hist_fun < 0.0 {
                1e-13 * p.accuracy
            } else {
                p.stop_tol_hist_fun
            },
        }
    }
}

pub(super) struct HansenReferenceCmaes {
    fitness: Fitness,
    coordinates: Coordinates,
    random: Random,
    parameters: Parameters,
    population: usize,
    mean: Vec<f64>,
    previous_mean: Vec<f64>,
    sigma: f64,
    initial_std: Vec<f64>,
    covariance_path: Vec<f64>,
    sigma_path: Vec<f64>,
    mean_step: Vec<f64>,
    work: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    basis: Vec<Vec<f64>>,
    axes: Vec<f64>,
    eigenvalue_range: (f64, f64),
    last_refresh: i32,
    clock: Clock,
    basis_time: f64,
    raw: Vec<f64>,
    decoded: Vec<f64>,
    pending: bool,
    scores: Vec<f64>,
    order: Vec<usize>,
    history: Vec<f64>,
    best: Vec<f64>,
    best_score: f64,
    iterations: i32,
    evaluations: u64,
    stop: i32,
}

impl HansenReferenceCmaes {
    pub(super) fn new(mut fitness: Fitness, guess: &[f64], sigma: &[f64], p: &CmaesParams) -> Self {
        let dim = fitness.dim();
        assert!(
            dim > 0 && guess.len() == dim,
            "fitness dim must match a nonempty guess"
        );
        assert!(
            sigma.len() == 1 || sigma.len() == dim,
            "CMA-ES sigma must have length 1 or dim"
        );
        assert!(
            guess.iter().all(|x| x.is_finite()),
            "CMA-ES guess must be finite"
        );
        assert!(
            sigma.iter().all(|s| s.is_finite() && *s > 0.0),
            "CMA-ES sigma must be positive and finite"
        );
        let population = if p.popsize == CmaesParams::DEFAULT_POPULATION || p.popsize < 2 {
            4 + (3.0 * (dim as f64).ln()) as usize
        } else {
            p.popsize as usize
        };
        let parameters = Parameters::new(dim, population, p);
        let coordinates = Coordinates::new(&fitness);
        let mean = guess
            .iter()
            .enumerate()
            .map(|(i, &x)| coordinates.inverse(i, x))
            .collect();
        // The shared evaluator receives physical coordinates from the box map.
        fitness.set_normalize(false);
        fitness.reset_evaluations();
        let input_std: Vec<_> = (0..dim)
            .map(|i| sigma[if sigma.len() == 1 { 0 } else { i }])
            .collect();
        let trace = input_std.iter().fold(0.0, |sum, &s| sum + s * s);
        assert!(
            trace.is_finite() && trace > 0.0,
            "CMA-ES initial covariance is out of range"
        );
        let sigma = (trace / dim as f64).sqrt();
        let axis_scale = (dim as f64 / trace).sqrt();
        let axes: Vec<_> = input_std.iter().map(|&s| s * axis_scale).collect();
        let mut covariance: Vec<_> = (0..dim).map(|i| vec![0.0; i + 1]).collect();
        let mut basis = vec![vec![0.0; dim]; dim];
        for i in 0..dim {
            covariance[i][i] = axes[i] * axes[i];
            basis[i][i] = 1.0;
        }
        let history_size = 10 + (30.0 * dim as f64 / population as f64).ceil() as usize;
        let (min_axis, max_axis) = bounds(&axes);
        let seed = p.seed.wrapping_add(p.runid as u64) as u32;
        Self {
            fitness,
            coordinates,
            random: Random::new(seed),
            parameters,
            population,
            mean,
            previous_mean: vec![0.0; dim],
            sigma,
            initial_std: input_std,
            covariance_path: vec![0.0; dim],
            sigma_path: vec![0.0; dim],
            mean_step: vec![0.0; dim],
            work: vec![0.0; dim],
            covariance,
            basis,
            axes,
            eigenvalue_range: (min_axis * min_axis, max_axis * max_axis),
            last_refresh: 0,
            clock: Clock::now(),
            basis_time: 0.0,
            raw: vec![0.0; dim * population],
            decoded: vec![0.0; dim * population],
            pending: false,
            scores: vec![0.0; population],
            order: (0..population).collect(),
            history: vec![0.0; history_size],
            best: guess.to_vec(),
            best_score: f64::MAX,
            iterations: 0,
            evaluations: 0,
            stop: 0,
        }
    }

    pub(super) fn dim(&self) -> usize {
        self.mean.len()
    }

    pub(super) fn popsize(&self) -> usize {
        self.population
    }

    pub(super) fn stop(&self) -> i32 {
        self.stop
    }

    fn refresh_basis(&mut self) -> bool {
        if self.last_refresh == self.iterations
            || f64::from(self.iterations)
                < f64::from(self.last_refresh) + self.parameters.refresh_interval
            || (self.basis_time > 0.0002
                && self.basis_time > 0.20 * self.clock.elapsed().as_secs_f64())
        {
            return true;
        }
        let began = Clock::now();
        for (i, row) in self.covariance.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                self.basis[i][j] = value;
                self.basis[j][i] = value;
            }
        }
        if !eigen::decompose(&mut self.basis, &mut self.axes, &mut self.work) {
            self.stop = 6;
            return false;
        }
        self.basis_time += began.elapsed().as_secs_f64();
        self.eigenvalue_range = bounds(&self.axes);
        for axis in &mut self.axes {
            *axis = axis.sqrt();
        }
        self.last_refresh = self.iterations;
        true
    }

    fn sample(&mut self) -> bool {
        if !self.refresh_basis() {
            self.pending = false;
            return false;
        }
        let dim = self.dim();
        // The reference uses the diagonal sampling path on the very first ask.
        let diagonal = self.iterations == 0 && !self.pending;
        for (point, scored) in self
            .raw
            .chunks_exact_mut(dim)
            .zip(self.decoded.chunks_exact_mut(dim))
        {
            if diagonal {
                for (i, x) in point.iter_mut().enumerate() {
                    *x = self.mean[i] + self.sigma * self.axes[i] * self.random.normal();
                }
            } else {
                for (z, &axis) in self.work.iter_mut().zip(&self.axes) {
                    *z = axis * self.random.normal();
                }
                for (i, x) in point.iter_mut().enumerate() {
                    let step = self.basis[i]
                        .iter()
                        .zip(&self.work)
                        .fold(0.0, |sum, (&b, &z)| sum + b * z);
                    *x = self.mean[i] + self.sigma * step;
                }
            }
            for (i, (x, &raw)) in scored.iter_mut().zip(point.iter()).enumerate() {
                *x = self.coordinates.forward(i, raw);
            }
        }
        self.pending = true;
        true
    }

    pub(super) fn ask_flat(&mut self) -> &[f64] {
        self.sample();
        &self.decoded
    }

    pub(super) fn population(&self) -> Vec<Vec<f64>> {
        self.decoded
            .chunks_exact(self.dim())
            .map(<[f64]>::to_vec)
            .collect()
    }

    pub(super) fn try_tell(&mut self, ys: &[f64]) -> Result<i32, &'static str> {
        if !self.pending {
            return Err(CMA_NOT_PENDING);
        }
        if ys.len() != self.population {
            return Err(CMA_BATCH_LENGTH);
        }
        self.update(ys);
        Ok(self.stop)
    }

    pub(super) fn try_tell_x(&mut self, ys: &[f64], xs: &[Vec<f64>]) -> Result<i32, &'static str> {
        if ys.len() != self.population {
            return Err(CMA_BATCH_LENGTH);
        }
        if xs.len() != ys.len() {
            return Err(CMA_POINTS);
        }
        let dim = self.dim();
        if xs.iter().any(|row| row.len() != dim) {
            return Err(CMA_POINT_WIDTH);
        }
        if xs.iter().any(|row| {
            row.iter()
                .enumerate()
                .any(|(i, &x)| !self.coordinates.contains(i, x))
        }) {
            return Err("Hansen reference CMA-ES tell_x requires finite, feasible points");
        }
        if !self.pending && !self.refresh_basis() {
            return Ok(self.stop);
        }
        for (row, coordinates) in xs.iter().enumerate() {
            for (i, &point) in coordinates.iter().enumerate() {
                let index = row * dim + i;
                // Keep the actual genotype of an unchanged asked coordinate,
                // including when the smooth transform reflected it.
                if !self.pending || point != self.decoded[index] {
                    self.raw[index] = self.coordinates.inverse(i, point);
                }
                self.decoded[index] = point;
            }
        }
        self.update(ys);
        Ok(self.stop)
    }

    fn update(&mut self, ys: &[f64]) {
        self.pending = false;
        self.iterations += 1;
        self.evaluations += self.population as u64;
        for (score, &value) in self.scores.iter_mut().zip(ys) {
            *score = if value.is_finite() {
                value
            } else {
                NAN_REPLACEMENT
            };
        }
        // Hansen's insertion sort orders equal scores by descending proposal index.
        for (i, rank) in self.order.iter_mut().enumerate() {
            *rank = i;
        }
        self.order.sort_unstable_by(|&a, &b| {
            self.scores[a]
                .partial_cmp(&self.scores[b])
                .unwrap()
                .then_with(|| b.cmp(&a))
        });
        let winner = self.order[0];
        let value = self.scores[winner];
        let cs = self.parameters.sigma_path_rate;
        if value == self.scores[self.order[self.population / 2]] {
            self.sigma *= (0.2 + cs / self.parameters.damping).exp();
        }
        self.history.rotate_right(1);
        self.history[0] = value;
        let dim = self.dim();
        if self.iterations == 1 || value < self.best_score {
            self.best_score = value;
            self.best
                .copy_from_slice(&self.decoded[winner * dim..(winner + 1) * dim]);
        }
        let norm_sq = self.update_paths();
        let hsig = norm_sq.sqrt()
            / (1.0 - (1.0 - cs).powf(2.0 * f64::from(self.iterations))).sqrt()
            / self.parameters.gaussian_norm
            < 1.4 + 2.0 / (dim as f64 + 1.0);
        self.update_covariance(hsig);
        self.sigma *= (((norm_sq.sqrt() / self.parameters.gaussian_norm) - 1.0) * cs
            / self.parameters.damping)
            .exp();
        self.stop = self.termination();
    }

    fn update_paths(&mut self) -> f64 {
        let dim = self.dim();
        for i in 0..dim {
            self.previous_mean[i] = self.mean[i];
            let mean = self
                .parameters
                .weights
                .iter()
                .zip(&self.order)
                .fold(0.0, |sum, (&w, &rank)| sum + w * self.raw[rank * dim + i]);
            self.mean[i] = mean;
            self.mean_step[i] =
                self.parameters.parent_mass.sqrt() * (mean - self.previous_mean[i]) / self.sigma;
        }
        for (i, work) in self.work.iter_mut().enumerate() {
            let step = self
                .basis
                .iter()
                .zip(&self.mean_step)
                .fold(0.0, |sum, (row, &x)| sum + row[i] * x);
            *work = step / self.axes[i];
        }
        let cs = self.parameters.sigma_path_rate;
        for (row, path) in self.basis.iter().zip(&mut self.sigma_path) {
            let whitened = row
                .iter()
                .zip(&self.work)
                .fold(0.0, |sum, (&b, &x)| sum + b * x);
            *path = (1.0 - cs) * *path + (cs * (2.0 - cs)).sqrt() * whitened;
        }
        self.sigma_path.iter().fold(0.0, |sum, &p| sum + p * p)
    }

    fn update_covariance(&mut self, hsig: bool) {
        let dim = self.dim();
        let cc = self.parameters.covariance_path_rate;
        let enabled = f64::from(hsig);
        for (p, &step) in self.covariance_path.iter_mut().zip(&self.mean_step) {
            *p = (1.0 - cc) * *p + enabled * (cc * (2.0 - cc)).sqrt() * step;
        }
        let rate = self.parameters.covariance_rate;
        let inverse_mass = 1.0 / self.parameters.parent_mass;
        let c1 = (rate * inverse_mass).min(1.0);
        let cmu = (rate * (1.0 - inverse_mass)).min(1.0 - c1);
        let sigma_sq = self.sigma * self.sigma;
        for (i, row) in self.covariance.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = (1.0 - c1 - cmu) * *value
                    + c1 * (self.covariance_path[i] * self.covariance_path[j]
                        + (1.0 - enabled) * cc * (2.0 - cc) * *value);
                for (&weight, &parent) in self.parameters.weights.iter().zip(&self.order) {
                    let start = parent * dim;
                    *value += cmu
                        * weight
                        * (self.raw[start + i] - self.previous_mean[i])
                        * (self.raw[start + j] - self.previous_mean[j])
                        / sigma_sq;
                }
            }
        }
    }

    fn termination(&self) -> i32 {
        let p = &self.parameters;
        if self.scores[self.order[0]] <= p.target {
            return 1;
        }
        let (min, max) =
            bounds(&self.history[..(self.iterations as usize).min(self.history.len())]);
        let (pop_min, pop_max) = bounds(&self.scores);
        if max.max(pop_max) - min.min(pop_min) <= p.tolerance {
            return 4;
        }
        if self.iterations as usize > self.history.len() && max - min <= p.history_tolerance {
            return 5;
        }
        if self
            .covariance
            .iter()
            .enumerate()
            .any(|(i, row)| self.sigma * row[i].sqrt() > 1e3 * self.initial_std[i])
        {
            return 3;
        }
        let (min_eigenvalue, max_eigenvalue) = self.eigenvalue_range;
        if !self.sigma.is_finite()
            || self.sigma <= 0.0
            || max_eigenvalue >= min_eigenvalue * (2.0 / f64::EPSILON / 1000.0)
        {
            return 6;
        }
        let no_axis_effect = self.axes.iter().enumerate().any(|(i, &axis)| {
            let step = 0.1 * self.sigma * axis;
            self.mean
                .iter()
                .zip(&self.basis)
                .all(|(&x, row)| x == x + step * row[i])
        });
        let no_coordinate_effect = self
            .covariance
            .iter()
            .zip(&self.mean)
            .enumerate()
            .any(|(i, (row, &x))| x == x + 0.2 * self.sigma * row[i].sqrt());
        if no_axis_effect || no_coordinate_effect {
            2
        } else {
            0
        }
    }

    pub(super) fn optimize_until(
        &mut self,
        objective: &impl Objective,
        workers: i32,
        stop: &dyn Fn() -> bool,
    ) -> AcmaResult {
        while self.stop == 0
            && self.evaluations < self.parameters.max_evaluations
            && f64::from(self.iterations) < self.parameters.max_generations
            && !self.fitness.terminate()
        {
            if stop() || !self.sample() {
                break;
            }
            let dim = self.dim();
            let ys =
                self.fitness
                    .eval_population_scalar_flat(&self.decoded, dim, objective, workers);
            self.update(&ys);
        }
        self.result()
    }

    pub(super) fn result(&self) -> AcmaResult {
        AcmaResult {
            x: self.best.clone(),
            y: self.best_score,
            iterations: self.iterations,
            evaluations: self.evaluations,
            stop: self.stop,
        }
    }
}

fn bounds(xs: &[f64]) -> (f64, f64) {
    xs.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &x| {
            (min.min(x), max.max(x))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hansen_reference_uses_its_default_horizon_to_initialize_damping() {
        let p = CmaesParams {
            hansen_reference: true,
            seed: 9,
            ..Default::default()
        };
        let fit = Fitness::new(162, 1, vec![], vec![]);
        let default = HansenReferenceCmaes::new(fit.clone(), &[0.0; 162], &[0.025], &p);
        assert_eq!(default.popsize(), 19);
        assert_eq!(default.parameters.weights.len(), 9);
        assert_eq!(default.parameters.max_evaluations, 24_502_500);
        assert!((default.parameters.damping - 1.044_689_360_228_099_8).abs() < 1e-15);
        let capped = HansenReferenceCmaes::new(
            fit,
            &[0.0; 162],
            &[0.025],
            &CmaesParams {
                max_evaluations: 4960,
                ..p
            },
        );
        assert_eq!(capped.parameters.max_evaluations, 4960);
        assert_eq!(capped.parameters.damping, default.parameters.damping);
    }
}
