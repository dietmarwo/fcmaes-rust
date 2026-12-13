//! Published and compiled candidate selectors for the native AILS-II engine.
pub mod candidate;
mod parameters;

pub use parameters::SelectorParameters;

use std::{cmp::Ordering, fmt, str::FromStr};

use crate::{instance::Instance, solution::Solution};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selector {
    Seed,
    Pfd,
    Ddd,
    En,
    Designed,
    Tuned,
}

impl Selector {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "seed" => Some(Self::Seed),
            "pfd" => Some(Self::Pfd),
            "ddd" => Some(Self::Ddd),
            "en" => Some(Self::En),
            "designed" => Some(Self::Designed),
            "tuned" => Some(Self::Tuned),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Pfd => "pfd",
            Self::Ddd => "ddd",
            Self::En => "en",
            Self::Designed => "designed",
            Self::Tuned => "tuned",
        }
    }

    pub fn is_available(self) -> bool {
        match self {
            Self::Designed | Self::Tuned => candidate::digest(self).is_some(),
            _ => true,
        }
    }
}

impl fmt::Display for Selector {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.name())
    }
}

impl FromStr for Selector {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::from_name(name).ok_or("expected seed, pfd, ddd, en, designed or tuned")
    }
}

/// A snapshot of the appendix features in internal ID order, with depot 0.
pub trait FeatureView {
    fn size(&self) -> usize;
    fn distance(&self, from: usize, to: usize) -> f32;
    fn demand(&self, id: usize) -> f32;
    fn neighbor(&self, anchor: usize, rank: usize) -> Option<i32>;
    /// Follow the route successor, stepping past its depot sentinel if needed.
    fn successor(&self, id: usize) -> usize;
    /// Route membership for designed selector features.
    fn route(&self, _id: usize) -> Option<usize> {
        None
    }
    /// True predecessor and successor IDs, with a depot sentinel mapped to 0.
    fn route_neighbors(&self, _id: usize) -> Option<(usize, usize)> {
        None
    }
}

/// High-level draw sites. Bounded integers have an exclusive upper bound.
pub trait DrawSource {
    fn next_int(&mut self, origin: usize, bound: usize) -> usize;
    fn next_float(&mut self) -> f32;
    fn next_double(&mut self) -> f64;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SelectorDraw {
    Index {
        origin: usize,
        bound: usize,
        value: usize,
    },
    Float(f32),
    Double(f64),
}

/// Java Random's appendix draw methods. The origin/bound method uses the low
/// bits of a full 32-bit draw for power-of-two widths.
pub struct SelectorRandom {
    state: u64,
    draws: u64,
    records: Option<Vec<SelectorDraw>>,
}

impl SelectorRandom {
    const MULTIPLIER: u64 = 0x5deece66d;
    const MASK: u64 = (1 << 48) - 1;

    pub fn new(seed: u64) -> Self {
        Self {
            state: (seed ^ Self::MULTIPLIER) & Self::MASK,
            draws: 0,
            records: None,
        }
    }

    pub fn draw_count(&self) -> u64 {
        self.draws
    }

    pub fn set_record_draws(&mut self, enabled: bool) {
        self.records = enabled.then(Vec::new);
    }

    pub fn take_draws(&mut self) -> Vec<SelectorDraw> {
        self.records
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    fn record(&mut self, draw: SelectorDraw) {
        if let Some(records) = &mut self.records {
            records.push(draw);
        }
    }

    fn next_bits(&mut self, count: u32) -> u32 {
        self.state = self.state.wrapping_mul(Self::MULTIPLIER).wrapping_add(11) & Self::MASK;
        (self.state >> (48 - count)) as u32
    }
}

impl DrawSource for SelectorRandom {
    fn next_int(&mut self, origin: usize, bound: usize) -> usize {
        assert!(origin < bound && bound <= i32::MAX as usize);
        self.draws += 1;
        let width = (bound - origin) as u32;
        let raw = self.next_bits(32);
        let value = if width.is_power_of_two() {
            origin + (raw & (width - 1)) as usize
        } else {
            let mut bits = raw >> 1;
            loop {
                let value = bits % width;
                if bits + (width - 1) - value <= i32::MAX as u32 {
                    break origin + value as usize;
                }
                bits = self.next_bits(32) >> 1;
            }
        };
        self.record(SelectorDraw::Index {
            origin,
            bound,
            value,
        });
        value
    }

    fn next_float(&mut self) -> f32 {
        self.draws += 1;
        let value = self.next_bits(24) as f32 * (1.0 / (1 << 24) as f32);
        self.record(SelectorDraw::Float(value));
        value
    }

    fn next_double(&mut self) -> f64 {
        self.draws += 1;
        let high = u64::from(self.next_bits(26));
        let low = u64::from(self.next_bits(27));
        let value = ((high << 27) | low) as f64 * (1.0 / (1_u64 << 53) as f64);
        self.record(SelectorDraw::Double(value));
        value
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawFailure {
    WorkLimit,
    NegativeQuota,
    InvalidAnchorRange,
    KnnIndex,
    InsufficientEligible,
    InvalidFeature,
    NonfiniteScore,
    CandidateUnavailable,
    InvalidOutput,
    Interrupted,
}

impl RawFailure {
    pub const fn name(self) -> &'static str {
        match self {
            Self::WorkLimit => "work_limit",
            Self::NegativeQuota => "negative_quota",
            Self::InvalidAnchorRange => "invalid_anchor_range",
            Self::KnnIndex => "knn_index",
            Self::InsufficientEligible => "insufficient_eligible",
            Self::InvalidFeature => "invalid_feature",
            Self::NonfiniteScore => "nonfinite_score",
            Self::CandidateUnavailable => "candidate_unavailable",
            Self::InvalidOutput => "invalid_output",
            Self::Interrupted => "interrupted",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anomaly {
    OutOfRange(i32),
    Depot,
    Ineligible(usize),
    Duplicate(usize),
    WrongCount { actual: usize, quota: usize },
    MaskMismatch(usize),
}

#[derive(Debug)]
pub struct RawSelection {
    pub order: Result<Vec<i32>, RawFailure>,
    pub mask_after: Vec<bool>,
    pub work: usize,
    /// Repeated writes are retained. Empty when write tracing is disabled.
    pub mask_writes: Vec<usize>,
    pub anomalies: Vec<Anomaly>,
}

struct Replay<'a, V, R> {
    view: &'a V,
    rng: &'a mut R,
    budget: usize,
    work: usize,
    mask: Vec<bool>,
    writes: Option<Vec<usize>>,
}

impl<V: FeatureView, R: DrawSource> Replay<'_, V, R> {
    fn spend(&mut self, work: usize) -> Result<(), RawFailure> {
        if work > self.budget - self.work {
            self.work = self.budget;
            return Err(RawFailure::WorkLimit);
        }
        self.work += work;
        Ok(())
    }

    fn random_customer(&mut self) -> Result<usize, RawFailure> {
        self.spend(1)?;
        if self.view.size() <= 1 {
            return Err(RawFailure::InvalidAnchorRange);
        }
        Ok(self.rng.next_int(1, self.view.size()))
    }

    fn random_eligible_customer(
        &mut self,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<usize, RawFailure> {
        loop {
            if stop() {
                return Err(RawFailure::Interrupted);
            }
            let candidate = self.random_customer()?;
            if self.mask[candidate] {
                return Ok(candidate);
            }
        }
    }

    fn random_float(&mut self) -> Result<f32, RawFailure> {
        self.spend(1)?;
        Ok(self.rng.next_float())
    }

    fn mark(&mut self, id: usize) {
        self.mask[id] = false;
        if let Some(writes) = &mut self.writes {
            writes.push(id);
        }
    }

    fn walk(&mut self, limit: usize, order: &mut Vec<i32>) -> Result<(), RawFailure> {
        let start = self.random_eligible_customer(&mut || false)?;
        let mut id = start;
        for _ in 0..limit {
            id = self.view.successor(id);
            order.push(id as i32);
            self.mark(id);
            if id == start {
                break;
            }
        }
        Ok(())
    }

    fn seed(&mut self, quota: usize, params: SelectorParameters) -> Result<Vec<i32>, RawFailure> {
        self.spend(1)?;
        let mut order = Vec::new();
        if self.rng.next_double() > params.walk_threshold {
            while order.len() < quota {
                self.spend(1)?;
                self.walk(
                    (quota - order.len()).min(self.view.size().saturating_sub(1).max(1)),
                    &mut order,
                )?;
            }
        } else {
            let anchor = self.random_customer()?;
            for rank in 0..quota {
                order.push(
                    self.view
                        .neighbor(anchor, rank)
                        .ok_or(RawFailure::KnnIndex)?,
                );
            }
        }
        Ok(order)
    }

    fn pfd(&mut self, quota: usize, params: SelectorParameters) -> Result<Vec<i32>, RawFailure> {
        let mut order = Vec::new();
        let mut frequency = vec![params.initial_frequency as f32; self.view.size()];
        while order.len() < quota {
            self.spend(1)?;
            if f64::from(self.random_float()?) > params.walk_threshold {
                self.walk((quota - order.len()).min(self.view.size()), &mut order)?;
            } else {
                let anchor = self.random_customer()?;
                for rank in 0..quota {
                    if order.len() == quota {
                        break;
                    }
                    let id = self
                        .view
                        .neighbor(anchor, rank)
                        .ok_or(RawFailure::KnnIndex)?;
                    let index = id as usize;
                    if *self.mask.get(index).ok_or(RawFailure::KnnIndex)? {
                        let threshold = 1.0
                            / (f64::from(frequency[index])
                                + (-(rank as f64) * params.rank_decay).exp());
                        if f64::from(self.random_float()?) < threshold {
                            order.push(id);
                            self.mark(index);
                            frequency[index] =
                                (f64::from(frequency[index]) * params.frequency_decay) as f32;
                        }
                    }
                }
            }
        }
        Ok(order)
    }

    fn shells(
        &mut self,
        quota: usize,
        ddd: bool,
        params: SelectorParameters,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<i32>, RawFailure> {
        let occupied_only = params.occupied_shells;
        let anchor = self.random_eligible_customer(&mut || occupied_only && stop())?;
        let mut order = Vec::new();
        if quota == 0 {
            return Ok(order);
        }

        // The radius starts at zero with a step that is a power of two.
        // Float addition stagnates after 2^24 steps.
        // Sort by first eligible shell then by ID (the original scan order).
        let step = params.shell_step as f32;
        let mut admissions = Vec::new();
        for id in 1..self.view.size() {
            if occupied_only {
                if stop() {
                    return Err(RawFailure::Interrupted);
                }
                self.spend(1)?;
            }
            if self.mask[id] {
                let distance = self.view.distance(anchor, id);
                if distance <= step * (1 << 24) as f32 {
                    let shell = (f64::from(distance) / f64::from(step)).ceil().max(1.0) as usize;
                    admissions.push((shell, id));
                }
            }
        }
        admissions.sort_unstable();

        let mut previous_shell = 0;
        for members in admissions.chunk_by(|a, b| a.0 == b.0) {
            let shell = members[0].0;
            if occupied_only && stop() {
                return Err(RawFailure::Interrupted);
            }
            self.spend(if occupied_only {
                1
            } else {
                shell - previous_shell
            })?;
            previous_shell = shell;
            if ddd {
                let radius = shell as f32 * step;
                let decay = params.shell_decay.powf(f64::from(radius)) as f32;
                let mut queue = JavaQueue::default();
                for &(_, id) in members {
                    if occupied_only && stop() {
                        return Err(RawFailure::Interrupted);
                    }
                    let score = self.view.demand(id) * decay * params.demand_weight as f32
                        / (self.view.distance(anchor, id) + params.distance_offset as f32)
                        + self.random_float()? * params.noise_weight as f32;
                    queue.add((id, -(f64::from(score))));
                }
                while order.len() < quota {
                    let Some(id) = queue.poll() else { break };
                    if occupied_only {
                        if stop() {
                            return Err(RawFailure::Interrupted);
                        }
                        self.spend(1)?;
                    }
                    order.push(id as i32);
                    self.mark(id);
                }
            } else {
                for &(_, id) in members.iter().take(quota - order.len()) {
                    order.push(id as i32);
                    self.mark(id);
                }
            }
            if order.len() == quota {
                return Ok(order);
            }
        }

        if occupied_only {
            return Err(RawFailure::InsufficientEligible);
        }
        // A remaining quota with no admissible nodes loops until the cap.
        self.work = self.budget;
        Err(RawFailure::WorkLimit)
    }
}

/// Minimal Java PriorityQueue ordering, including its non-FIFO equal keys.
#[derive(Default)]
struct JavaQueue(Vec<(usize, f64)>);

fn key_cmp(left: f64, right: f64) -> Ordering {
    match (left.is_nan(), right.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => left.total_cmp(&right),
    }
}

impl JavaQueue {
    fn add(&mut self, item: (usize, f64)) {
        let mut index = self.0.len();
        self.0.push(item);
        while index > 0 {
            let parent = (index - 1) / 2;
            if key_cmp(item.1, self.0[parent].1) != Ordering::Less {
                break;
            }
            self.0[index] = self.0[parent];
            index = parent;
        }
        self.0[index] = item;
    }

    fn poll(&mut self) -> Option<usize> {
        let first = *self.0.first()?;
        let last = self.0.pop().expect("nonempty queue");
        if !self.0.is_empty() {
            let mut index = 0;
            while index < self.0.len() / 2 {
                let mut child = 2 * index + 1;
                let right = child + 1;
                if right < self.0.len()
                    && key_cmp(self.0[child].1, self.0[right].1) == Ordering::Greater
                {
                    child = right;
                }
                if key_cmp(last.1, self.0[child].1) != Ordering::Greater {
                    break;
                }
                self.0[index] = self.0[child];
                index = child;
            }
            self.0[index] = last;
        }
        Some(first.0)
    }
}

pub fn replay_raw(
    selector: Selector,
    view: &impl FeatureView,
    mask: &[bool],
    quota: i32,
    budget: usize,
    rng: &mut impl DrawSource,
) -> RawSelection {
    replay(
        selector,
        view,
        mask,
        quota,
        rng,
        ReplayOptions {
            budget,
            capture_writes: true,
            parameters: None,
        },
        &mut || false,
    )
}

#[derive(Clone, Copy)]
struct ReplayOptions {
    budget: usize,
    capture_writes: bool,
    parameters: Option<SelectorParameters>,
}

fn replay(
    selector: Selector,
    view: &impl FeatureView,
    mask: &[bool],
    quota: i32,
    rng: &mut impl DrawSource,
    settings: ReplayOptions,
    stop: &mut dyn FnMut() -> bool,
) -> RawSelection {
    assert_eq!(view.size(), mask.len());
    let mut state = Replay {
        view,
        rng,
        budget: settings.budget,
        work: 0,
        mask: mask.to_vec(),
        writes: settings.capture_writes.then(Vec::new),
    };
    let order = match usize::try_from(quota) {
        Err(_) => Err(RawFailure::NegativeQuota),
        Ok(quota) if selector == Selector::Designed => {
            state.designed(quota, settings.parameters, stop)
        }
        Ok(quota) => {
            let parameters = if selector == Selector::Tuned {
                candidate::tuned_parameters()
            } else {
                settings
                    .parameters
                    .or_else(|| SelectorParameters::defaults(selector.name()))
            };
            match parameters {
                None => Err(RawFailure::CandidateUnavailable),
                Some(params) => match params.base() {
                    "seed" => state.seed(quota, params),
                    "pfd" => state.pfd(quota, params),
                    "ddd" => state.shells(quota, true, params, stop),
                    "en" => state.shells(quota, false, params, stop),
                    _ => unreachable!("published selector parameter base was validated"),
                },
            }
        }
    };
    let mut anomalies = Vec::new();
    if let Ok(ids) = &order {
        let mut seen = vec![false; view.size()];
        if selector == Selector::Designed && ids.len() != quota as usize {
            anomalies.push(Anomaly::WrongCount {
                actual: ids.len(),
                quota: quota as usize,
            });
        }
        for &id in ids {
            let index = id as usize;
            let Some(&eligible) = mask.get(index) else {
                anomalies.push(Anomaly::OutOfRange(id));
                continue;
            };
            if id == 0 {
                anomalies.push(Anomaly::Depot);
            }
            if !eligible {
                anomalies.push(Anomaly::Ineligible(index));
            }
            if seen[index] {
                anomalies.push(Anomaly::Duplicate(index));
            }
            seen[index] = true;
        }
        if selector == Selector::Designed {
            for id in 0..mask.len() {
                if state.mask[id] != (mask[id] && !seen[id]) {
                    anomalies.push(Anomaly::MaskMismatch(id));
                }
            }
        }
    }
    RawSelection {
        order,
        mask_after: state.mask,
        work: state.work,
        mask_writes: state.writes.unwrap_or_default(),
        anomalies,
    }
}

struct RouteFeatures<'a>(&'a Instance, &'a Solution);

impl FeatureView for RouteFeatures<'_> {
    fn size(&self) -> usize {
        self.0.size()
    }

    fn distance(&self, from: usize, to: usize) -> f32 {
        self.0.dist(from, to) as f32
    }

    fn demand(&self, id: usize) -> f32 {
        self.0.demand[id] as f32
    }

    fn neighbor(&self, anchor: usize, rank: usize) -> Option<i32> {
        self.0.knn[anchor].get(rank).map(|id| *id as i32)
    }

    fn successor(&self, id: usize) -> usize {
        let next = self.1.next(id);
        if self.1.id(next) == 0 {
            self.1.next(next)
        } else {
            next
        }
    }

    fn route(&self, id: usize) -> Option<usize> {
        let route = self.1.route_of(id);
        (route != usize::MAX).then_some(route)
    }

    fn route_neighbors(&self, id: usize) -> Option<(usize, usize)> {
        Some((self.1.id(self.1.prev(id)), self.1.id(self.1.next(id))))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectionError {
    QuotaExceedsCustomerCount,
    Failed(RawFailure),
    InvalidOutput {
        raw: Vec<i32>,
        anomalies: Vec<Anomaly>,
    },
}

impl SelectionError {
    pub fn name(&self) -> &'static str {
        match self {
            Self::QuotaExceedsCustomerCount => "invalid_quota",
            Self::Failed(failure) => failure.name(),
            Self::InvalidOutput { .. } => "invalid_output",
        }
    }
}

/// Select on a fully linked solution. The caller owns unlinking and may
/// complete a rejected perturbation using a deterministic policy.
pub fn select_for_perturbation(
    selector: Selector,
    instance: &Instance,
    solution: &Solution,
    quota: usize,
    rng: &mut SelectorRandom,
) -> Result<Vec<usize>, SelectionError> {
    select_for_perturbation_until(selector, instance, solution, quota, rng, None, &mut || {
        false
    })
}

pub(crate) fn select_for_perturbation_until(
    selector: Selector,
    instance: &Instance,
    solution: &Solution,
    quota: usize,
    rng: &mut SelectorRandom,
    parameters: Option<SelectorParameters>,
    stop: &mut dyn FnMut() -> bool,
) -> Result<Vec<usize>, SelectionError> {
    let n = instance.size();
    if quota > n.saturating_sub(1) || quota > i32::MAX as usize {
        return Err(SelectionError::QuotaExceedsCustomerCount);
    }
    if quota == 0 {
        return Ok(Vec::new());
    }
    let limit = 64_usize
        .saturating_mul(n)
        .saturating_add(4_usize.saturating_mul(quota))
        .max(1024);
    let mut mask = vec![true; n];
    if selector == Selector::Designed {
        mask[0] = false;
    }
    let result = replay(
        selector,
        &RouteFeatures(instance, solution),
        &mask,
        quota as i32,
        rng,
        ReplayOptions {
            budget: limit,
            capture_writes: false,
            parameters,
        },
        stop,
    );
    let order = result.order.map_err(SelectionError::Failed)?;
    if !result.anomalies.is_empty() {
        return Err(SelectionError::InvalidOutput {
            raw: order,
            anomalies: result.anomalies,
        });
    }
    Ok(order.into_iter().map(|id| id as usize).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_selector_rejects_bad_quota_and_depot_without_editing_routes() {
        let instance =
            Instance::from_matrix(1, vec![0, 1], vec![vec![0, 1], vec![1, 0]], 1).unwrap();
        let solution = Solution::from_routes(2, vec![vec![1]], &instance);
        let mut rng = SelectorRandom::new(4096);
        assert_eq!(
            select_for_perturbation(Selector::Seed, &instance, &solution, 2, &mut rng),
            Err(SelectionError::QuotaExceedsCustomerCount)
        );
        assert_eq!(
            select_for_perturbation(Selector::Seed, &instance, &solution, 0, &mut rng),
            Ok(Vec::new())
        );
        assert_eq!(rng.draw_count(), 0);
        assert_eq!(
            select_for_perturbation(Selector::Seed, &instance, &solution, 1, &mut rng),
            Err(SelectionError::InvalidOutput {
                raw: vec![0],
                anomalies: vec![Anomaly::Depot],
            })
        );
        assert_eq!(rng.draw_count(), 2);
        assert_eq!(solution.routes, [vec![1]]);
        assert_eq!(solution.f, 2.0);
    }

    #[test]
    fn expanding_radius_stagnates_at_the_first_unrepresentable_shell() {
        let size = 3;
        let threshold = 1 << 24;
        let budget = 1 << 26;
        let instance = Instance::from_matrix(
            2,
            vec![0, 1, 1],
            vec![
                vec![0, 1, 1],
                vec![1, 0, threshold + 2],
                vec![1, threshold + 2, 0],
            ],
            2,
        )
        .unwrap();
        let solution = Solution::from_routes(size, vec![vec![1, 2]], &instance);
        let view = RouteFeatures(&instance, &solution);
        let mut ddd_rng = SelectorRandom::new(0);
        let ddd = replay_raw(Selector::Ddd, &view, &[true; 3], 2, budget, &mut ddd_rng);
        assert_eq!(ddd.order, Err(RawFailure::WorkLimit));
        assert_eq!(ddd.mask_writes.len(), 1);
        assert_eq!(ddd.work, budget);
        assert_eq!(ddd_rng.draw_count(), 2);

        let mut en_rng = SelectorRandom::new(0);
        let en = replay_raw(Selector::En, &view, &[true; 3], 2, budget, &mut en_rng);
        assert_eq!(en.order.unwrap().len(), 2);
        assert_eq!(en.work, 1 + (threshold as usize + 2) / 2);
        assert_eq!(en_rng.draw_count(), 1);
    }

    #[test]
    fn occupied_shells_skip_empty_radius_charges_without_changing_draws() {
        let distance = 1_000_000;
        let instance = Instance::from_matrix(
            2,
            vec![0, 1, 1],
            vec![vec![0, 1, 1], vec![1, 0, distance], vec![1, distance, 0]],
            2,
        )
        .unwrap();
        let solution = Solution::from_routes(3, vec![vec![1, 2]], &instance);
        let view = RouteFeatures(&instance, &solution);
        let parameters = SelectorParameters::defaults("ddd").unwrap();
        let run = |parameters, budget, stop: &mut dyn FnMut() -> bool| {
            let mut rng = SelectorRandom::new(0);
            rng.set_record_draws(true);
            let result = replay(
                Selector::Ddd,
                &view,
                &[true; 3],
                2,
                &mut rng,
                ReplayOptions {
                    budget,
                    capture_writes: true,
                    parameters: Some(parameters),
                },
                stop,
            );
            (result, rng.take_draws())
        };

        let (legacy, legacy_draws) = run(parameters, 2_000_000, &mut || false);
        assert_eq!(legacy.work, distance as usize + 3);
        let (capped, _) = run(parameters, 9, &mut || false);
        assert_eq!(capped.order, Err(RawFailure::WorkLimit));

        let (occupied, occupied_draws) = run(parameters.occupied_shells(), 9, &mut || false);
        assert_eq!(occupied.work, 9);
        assert!(occupied.anomalies.is_empty());
        assert_eq!(occupied.order, legacy.order);
        assert_eq!(occupied.mask_after, legacy.mask_after);
        assert_eq!(occupied.mask_writes, legacy.mask_writes);
        assert_eq!(occupied_draws, legacy_draws);

        let (stopped, draws) = run(parameters.occupied_shells(), 9, &mut || true);
        assert_eq!(stopped.order, Err(RawFailure::Interrupted));
        assert!(draws.is_empty());
    }
}
