//! Shared inputs and the serializable boundary between tuning and deployment.
use ails_rust::instance::Instance;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Trial {
    pub id: String,
    pub customers: usize,
    pub fleet: usize,
    pub seed: u64,
    pub warm: bool,
    pub instance: Arc<Instance>,
    pub prior: Vec<Vec<i64>>,
    pub prior_cost: u64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    Baseline,
    Seed,
    Pfd,
    Ddd,
    En,
    Designed,
    /// Occupied-shell accounting. First coordinate is the exponent.
    Tuned([f64; 5]),
    Code(usize),
    Hybrid([f64; 4]),
}
pub const DDD_BOUNDS: [(f64, f64); 5] = [(-1., 6.), (0.8, 1.), (0., 64.), (0., 3.), (0.1, 64.)];
pub const DDD_DEFAULT: [f64; 5] = [0., 0.9, 1., 1., 1.];
pub const HYBRID_BOUNDS: [(f64, f64); 4] = [(0., 2.), (0., 2.), (0., 0.5), (0., 0.3)];
pub const HYBRID_DEFAULT: [f64; 4] = [1., 0.9, 0.12, 0.06];
impl Policy {
    /// Decode physical coordinates emitted by the bounded native optimizers.
    ///
    /// For input from a user or a file, use [Self::try_tuned] instead.
    pub fn tuned(x: &[f64]) -> Self {
        Self::try_tuned(x).expect("search must supply five bounded DDD coordinates")
    }

    /// Reject out-of-range exponents before rounding. DDD accepts eight steps.
    pub fn try_tuned(x: &[f64]) -> Result<Self, String> {
        let mut v: [f64; 5] = x.try_into().map_err(|_| "expected five DDD coordinates")?;
        for (index, (&value, (lo, hi))) in v.iter().zip(DDD_BOUNDS).enumerate() {
            if !(lo..=hi).contains(&value) {
                return Err(format!("DDD coordinate {index} must be in [{lo}, {hi}]"));
            }
        }
        v[0] = v[0].round();
        Ok(Self::Tuned(v))
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub cost: Option<u64>,
    pub calls: u64,
    pub fallbacks: u64,
    pub error: Option<String>,
    /// Ordered tours in external customer IDs, without depot nodes.
    pub routes: Vec<Vec<i64>>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    pub score: f64,
    pub observations: Vec<Observation>,
    pub behavior: [f64; 2],
}
impl Evaluation {
    pub fn descriptor(&self) -> [f64; 2] {
        self.behavior
    }
    pub fn misses(&self) -> usize {
        self.observations
            .iter()
            .filter(|o| o.cost.is_none())
            .count()
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub name: String,
    pub policy: Policy,
    pub selection: Evaluation,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Portfolio {
    pub fallback: Policy,
    pub contexts: BTreeMap<String, Policy>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoder_validates_raw_inputs_and_handles_plateaus() {
        assert!(Policy::try_tuned(&[1.; 4]).is_err());
        let make = |e| Policy::try_tuned(&[e, 0.9, 1., 1., 1.]);
        assert!(make(f64::NAN).is_err());
        assert!(make(-1.01).is_err());
        assert!(make(6.01).is_err());
        assert_eq!(make(-1.), make(-0.5));
        assert_eq!(make(2.51), make(3.49));
        assert_ne!(make(3.49), make(3.5));
        assert_eq!(make(6.), make(5.5));
    }
}
