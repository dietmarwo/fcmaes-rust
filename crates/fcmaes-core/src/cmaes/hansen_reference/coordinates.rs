// SPDX-License-Identifier: Apache-2.0
// Rust adaptation of Nikolaus Hansen's c-cmaes boundary transformation.

use crate::fitness::Fitness;

pub(super) struct Coordinates {
    axes: Vec<Axis>,
}

struct Axis {
    lower: f64,
    upper: f64,
    map_lower: f64,
    map_upper: f64,
    margin_lower: f64,
    margin_upper: f64,
    normalize: bool,
}

impl Coordinates {
    pub(super) fn new(fitness: &Fitness) -> Self {
        let axes = fitness
            .lower()
            .iter()
            .zip(fitness.upper())
            .map(|(&lower, &upper)| Axis::new(lower, upper, fitness.normalize()))
            .collect();
        Self { axes }
    }

    pub(super) fn forward(&self, i: usize, raw: f64) -> f64 {
        self.axes.get(i).map_or(raw, |axis| axis.forward(raw))
    }

    pub(super) fn inverse(&self, i: usize, value: f64) -> f64 {
        self.axes.get(i).map_or(value, |axis| axis.inverse(value))
    }

    pub(super) fn contains(&self, i: usize, value: f64) -> bool {
        value.is_finite()
            && self
                .axes
                .get(i)
                .is_none_or(|axis| value >= axis.lower && value <= axis.upper)
    }
}

impl Axis {
    fn new(lower: f64, upper: f64, normalize: bool) -> Self {
        assert!(
            lower.is_finite() && upper.is_finite() && lower <= upper,
            "invalid CMA-ES box"
        );
        let (map_lower, map_upper) = if normalize {
            (-1.0, 1.0)
        } else {
            (lower, upper)
        };
        let half_width = (map_upper - map_lower) / 2.0;
        Self {
            lower,
            upper,
            map_lower,
            map_upper,
            margin_lower: half_width.min((1.0 + map_lower.abs()) / 20.0),
            margin_upper: half_width.min((1.0 + map_upper.abs()) / 20.0),
            normalize,
        }
    }

    fn forward(&self, mut x: f64) -> f64 {
        if self.lower == self.upper {
            return self.lower;
        }
        let lo = self.map_lower;
        let hi = self.map_upper;
        let a = self.margin_lower;
        let b = self.margin_upper;
        // Translate by full periods, then reflect at the ends of a single period.
        let period = 2.0 * (hi - lo + a + b);
        let left = lo - 2.0 * a - (hi - lo) / 2.0;
        let right = hi + 2.0 * b + (hi - lo) / 2.0;
        if x < left {
            x += period * (1.0 + ((left - x) / period).trunc());
        }
        if x > right {
            x -= period * (1.0 + ((x - right) / period).trunc());
        }
        if x < lo - a {
            x += 2.0 * (lo - a - x);
        }
        if x > hi + b {
            x -= 2.0 * (x - hi - b);
        }
        // Join the interior identity to each bound with a quadratic.
        if x < lo + a {
            let d = x - (lo - a);
            x = lo + d * d / 4.0 / a;
        } else if x > hi - b {
            let d = x - (hi + b);
            x = hi - d * d / 4.0 / b;
        }
        if self.normalize {
            x = self.lower + (0.5 * (x + 1.0)) * (self.upper - self.lower);
        }
        x.clamp(self.lower, self.upper)
    }

    fn inverse(&self, x: f64) -> f64 {
        if self.lower == self.upper {
            return if self.normalize { 0.0 } else { self.lower };
        }
        let x = x.clamp(self.lower, self.upper);
        let x = if self.normalize {
            let midpoint = 0.5 * (self.lower + self.upper);
            2.0 * (x - midpoint) / (self.upper - self.lower)
        } else {
            x
        }
        .clamp(self.map_lower, self.map_upper);
        if x < self.map_lower + self.margin_lower {
            self.map_lower - self.margin_lower
                + 2.0 * (self.margin_lower * (x - self.map_lower)).sqrt()
        } else if x > self.map_upper - self.margin_upper {
            self.map_upper + self.margin_upper
                - 2.0 * (self.margin_upper * (self.map_upper - x)).sqrt()
        } else {
            x
        }
    }
}
