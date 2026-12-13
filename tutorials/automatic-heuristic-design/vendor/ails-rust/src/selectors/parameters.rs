use std::collections::BTreeSet;

pub(super) const PROPOSAL_COUNT: usize = 32;
pub(super) const HYBRID_PROPOSAL: usize = 30;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DesignParameters {
    Proposal(usize),
    Hybrid([f64; 4]),
}

/// Solve-local configuration for the selector identified by `base`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectorParameters {
    pub(crate) base: &'static str,
    pub(crate) walk_threshold: f64,
    pub(crate) initial_frequency: f64,
    pub(crate) rank_decay: f64,
    pub(crate) frequency_decay: f64,
    pub(crate) shell_step: f64,
    pub(crate) shell_decay: f64,
    pub(crate) demand_weight: f64,
    pub(crate) noise_weight: f64,
    pub(crate) distance_offset: f64,
    pub(super) occupied_shells: bool,
    pub(super) design: Option<DesignParameters>,
}

impl SelectorParameters {
    pub fn defaults(base: &str) -> Option<Self> {
        let base = match base {
            "seed" => "seed",
            "pfd" => "pfd",
            "ddd" => "ddd",
            "en" => "en",
            _ => return None,
        };
        Some(Self::for_base(base))
    }

    fn for_base(base: &'static str) -> Self {
        Self {
            base,
            walk_threshold: if base == "pfd" { 0.8 } else { 0.5 },
            initial_frequency: 0.5,
            rank_decay: 1.0,
            frequency_decay: 0.95,
            shell_step: if base == "en" { 2.0 } else { 1.0 },
            shell_decay: 0.9,
            demand_weight: 1.0,
            noise_weight: 1.0,
            distance_offset: 1.0,
            occupied_shells: false,
            design: None,
        }
    }

    pub fn base(&self) -> &'static str {
        self.base
    }

    /// Charge DDD for occupied shells and the actual scan, draws and removals.
    pub fn occupied_shells(mut self) -> Self {
        self.occupied_shells = self.base == "ddd";
        self
    }

    /// Use the frozen Designed rule (0) or an archived proposal (1–31)
    /// with `Selector::Designed`.
    pub fn proposal(index: usize) -> Result<Self, String> {
        if index >= PROPOSAL_COUNT {
            return Err(format!(
                "proposal index {index} is outside 0..{PROPOSAL_COUNT}"
            ));
        }
        Ok(Self {
            design: Some(DesignParameters::Proposal(index)),
            ..Self::for_base("designed")
        })
    }

    /// Tune proposal 30's negative proximity, saving, demand and noise weights
    /// with `Selector::Designed`. The archived weights are `[1.0, 0.9, 0.12, 0.06]`.
    pub fn hybrid(weights: [f64; 4]) -> Result<Self, String> {
        for (index, (&weight, limit)) in weights.iter().zip([2.0, 2.0, 0.5, 0.3]).enumerate() {
            if !(0.0..=limit).contains(&weight) {
                return Err(format!("hybrid weight {index} is outside [0, {limit}]"));
            }
        }
        Ok(Self {
            design: Some(DesignParameters::Hybrid(weights)),
            ..Self::for_base("designed")
        })
    }

    pub fn parse<'a>(
        base: &str,
        assignments: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<Self, String> {
        let mut parameters =
            Self::defaults(base).ok_or("parameters require a published selector")?;
        let mut seen = BTreeSet::new();
        for (name, value) in assignments {
            if !seen.insert(name) {
                return Err(format!("duplicate parameter {name}"));
            }
            let value: f64 = value
                .parse()
                .map_err(|_| format!("invalid number for {name}"))?;
            let (field, valid) = match (base, name) {
                ("seed" | "pfd", "walk_threshold") => {
                    (&mut parameters.walk_threshold, (0.0..=1.0).contains(&value))
                }
                ("pfd", "initial_frequency") => (
                    &mut parameters.initial_frequency,
                    (value as f32) > 0.0 && value <= 16.0,
                ),
                ("pfd", "rank_decay") => (&mut parameters.rank_decay, value > 0.0 && value <= 16.0),
                ("pfd", "frequency_decay") => (
                    &mut parameters.frequency_decay,
                    value > 0.0 && value <= 16.0,
                ),
                ("ddd" | "en", "shell_step") => (
                    &mut parameters.shell_step,
                    [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0].contains(&value),
                ),
                ("ddd", "shell_decay") => {
                    (&mut parameters.shell_decay, value > 0.0 && value <= 1.0)
                }
                ("ddd", "demand_weight") => {
                    (&mut parameters.demand_weight, (0.0..=64.0).contains(&value))
                }
                ("ddd", "noise_weight") => {
                    (&mut parameters.noise_weight, (0.0..=64.0).contains(&value))
                }
                ("ddd", "distance_offset") => (
                    &mut parameters.distance_offset,
                    (value as f32) > 0.0 && value <= 64.0,
                ),
                _ => return Err(format!("unknown {base} parameter {name}")),
            };
            if !valid {
                return Err(format!("{name} is outside its allowed range"));
            }
            *field = value;
        }
        Ok(parameters)
    }
}
