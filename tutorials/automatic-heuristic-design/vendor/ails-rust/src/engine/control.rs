use std::time::Instant;

use super::{Budget, EngineConfig};

#[derive(Default)]
struct Mean {
    value: f64,
    count: u64,
}

impl Mean {
    fn push(&mut self, value: f64, gamma: u64) {
        self.count += 1;
        if self.count < gamma {
            self.value = (self.value * (self.count - 1) as f64 + value) / self.count as f64;
        } else {
            let weight = 1.0 / gamma as f64;
            self.value = self.value * (1.0 - weight) + value * weight;
        }
    }
}

pub(super) struct Omega {
    value: f64,
    mean_distance: Mean,
    count: u64,
    maximum: f64,
}

impl Omega {
    pub(super) fn new(ideal: f64, dimension: usize) -> Self {
        Self {
            value: ideal,
            mean_distance: Mean::default(),
            count: 0,
            maximum: dimension.saturating_sub(2) as f64,
        }
    }

    pub(super) fn actual(&self) -> f64 {
        self.value.max(1.0).min(self.maximum)
    }

    pub(super) fn update(&mut self, distance: usize, ideal: f64, gamma: u64) {
        self.mean_distance.push(distance as f64, gamma);
        self.count += 1;
        if self.count == gamma {
            if self.maximum == 0.0 {
                self.value = 0.0;
            } else {
                self.value += self.value / self.mean_distance.value * ideal - self.value;
                self.value = self.actual();
            }
            self.count = 0;
        }
    }
}

pub(super) struct Control<'a> {
    pub(super) ideal: f64,
    pub(super) eta: f64,
    pub(super) threshold: i32,
    distance_clock: Option<Instant>,
    acceptance_clock: Option<Instant>,
    acceptance_count: u64,
    upper: f64,
    updated_upper: f64,
    mean_cost: Mean,
    eta_alpha: f64,
    config: &'a EngineConfig,
}

impl<'a> Control<'a> {
    pub(super) fn new(config: &'a EngineConfig) -> Self {
        Self {
            ideal: config.d_max,
            eta: config.eta_max,
            threshold: 0,
            distance_clock: None,
            acceptance_clock: None,
            acceptance_count: 0,
            upper: i32::MAX as f64,
            updated_upper: i32::MAX as f64,
            mean_cost: Mean::default(),
            eta_alpha: 1.0,
            config,
        }
    }

    fn exponent(budget: Budget, clock: &mut Option<Instant>, iteration: u64) -> f64 {
        match budget {
            Budget::Iterations(limit) => 1.0 / limit as f64,
            Budget::Time(limit) => {
                let elapsed = clock.get_or_insert_with(Instant::now).elapsed();
                let percentage = (elapsed.as_millis() as f64 / 1000.0) / limit.as_secs_f64();
                1.0 / (iteration as f64 / percentage)
            }
        }
    }

    pub(super) fn update_distance(&mut self, iteration: u64) {
        let exponent = Self::exponent(self.config.budget, &mut self.distance_clock, iteration);
        let alpha = (self.config.d_min / self.config.d_max).powf(exponent);
        self.ideal = (self.ideal * alpha).clamp(self.config.d_min, self.config.d_max);
    }

    pub(super) fn accept(&mut self, cost: f64) -> bool {
        self.acceptance_clock.get_or_insert_with(Instant::now);
        self.mean_cost.push(cost, self.config.gamma);
        self.acceptance_count += 1;
        let update = self.acceptance_count.is_multiple_of(self.config.gamma);
        if update {
            self.upper = self.updated_upper;
            self.updated_upper = i32::MAX as f64;
        }
        self.updated_upper = self.updated_upper.min(cost);
        self.upper = self.upper.min(cost);
        if update {
            let exponent = Self::exponent(
                self.config.budget,
                &mut self.acceptance_clock,
                self.acceptance_count,
            );
            self.eta_alpha = (self.config.eta_min / self.config.eta_max).powf(exponent);
        }
        self.eta = (self.eta * self.eta_alpha).max(self.config.eta_min);
        self.threshold = (self.upper + self.eta * (self.mean_cost.value - self.upper)) as i32;
        cost <= self.threshold as f64
    }
}
