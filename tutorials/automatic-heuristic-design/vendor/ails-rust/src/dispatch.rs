use std::collections::HashSet;
use std::fmt;
use std::time::{Duration, Instant};

use crate::{
    checker::{CheckError, Cost, Fleet, check_routes},
    engine::{Budget, EngineConfig, SearchStats, SolveError, improve_dispatch, validate_config},
    improvement::{RepairOutcome, make_feasible_until},
    instance::Instance,
    solution::Solution,
};

#[derive(Clone, Debug)]
pub struct DispatchConfig {
    pub engine: EngineConfig,
    pub fleet: Fleet,
    /// Number of additional fresh constructions after the first one.
    pub max_restarts: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectedStart {
    /// Stable external customer IDs in the previous routes' order. Empty slots are preserved.
    pub routes: Vec<Vec<i64>>,
    /// Current customers absent from the previous routes, in instance order.
    pub unassigned: Vec<i64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarmStartStatus {
    NotProvided,
    Accepted,
    Repaired,
    Rejected,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InfeasibilityProof {
    NoVehicles {
        customers: usize,
    },
    NotEnoughCustomers {
        customers: usize,
        required_routes: usize,
    },
    CustomerDemand {
        customer: i64,
        demand: i64,
        capacity: i64,
    },
    TotalDemand {
        demand: i128,
        fleet_capacity: i128,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DispatchStatus {
    Feasible,
    NoFeasibleFound,
    ProvenInfeasible(InfeasibilityProof),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DispatchTimings {
    /// Configuration validation, basic infeasibility checks and start projection.
    pub setup: Duration,
    /// Elapsed time from entry through the first successful independent check.
    pub first_checked_feasible: Option<Duration>,
    /// Elapsed time after setup through initialization, repair and search.
    pub search: Duration,
    pub end_to_end: Duration,
}

#[derive(Clone, Debug)]
pub struct Incumbent {
    pub solution: Solution,
    pub cost: Cost,
    pub iteration: u64,
}

pub struct DispatchResult {
    pub status: DispatchStatus,
    pub best: Option<Incumbent>,
    pub warm_start: WarmStartStatus,
    pub projected_start: Option<ProjectedStart>,
    pub timings: DispatchTimings,
    pub stats: SearchStats,
    pub restarts: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionError {
    DuplicateCustomer(i64),
    DepotInRoute(i64),
}

impl fmt::Display for ProjectionError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateCustomer(id) => write!(out, "previous plan repeats customer {id}"),
            Self::DepotInRoute(id) => write!(out, "previous plan contains depot {id} in a route"),
        }
    }
}

impl std::error::Error for ProjectionError {}

#[derive(Debug)]
pub enum DispatchError {
    Engine(SolveError),
    Checker(CheckError),
}

impl fmt::Display for DispatchError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(error) => write!(out, "{error}"),
            Self::Checker(error) => {
                write!(out, "dispatch incumbent failed independent check: {error}")
            }
        }
    }
}

impl std::error::Error for DispatchError {}

impl From<SolveError> for DispatchError {
    fn from(error: SolveError) -> Self {
        Self::Engine(error)
    }
}

impl From<CheckError> for DispatchError {
    fn from(error: CheckError) -> Self {
        Self::Checker(error)
    }
}

/// Project a previous plan without assigning current customers to routes.
pub fn project_previous(
    instance: &Instance,
    previous_routes: &[Vec<i64>],
) -> Result<ProjectedStart, ProjectionError> {
    project_previous_until(instance, previous_routes, &mut || false)
        .map(|projected| projected.expect("projection cannot be interrupted"))
}

fn project_previous_until(
    instance: &Instance,
    previous_routes: &[Vec<i64>],
    stop: &mut dyn FnMut() -> bool,
) -> Result<Option<ProjectedStart>, ProjectionError> {
    let mut seen = HashSet::new();
    let mut routes = Vec::with_capacity(previous_routes.len());
    for previous in previous_routes {
        if stop() {
            return Ok(None);
        }
        let mut route = Vec::new();
        for &id in previous {
            if stop() {
                return Ok(None);
            }
            if !seen.insert(id) {
                return Err(ProjectionError::DuplicateCustomer(id));
            }
            match instance.internal_id(id) {
                Some(0) => return Err(ProjectionError::DepotInRoute(id)),
                Some(_) => route.push(id),
                None => {}
            }
        }
        routes.push(route);
    }
    let mut unassigned = Vec::new();
    for node in 1..instance.size() {
        if stop() {
            return Ok(None);
        }
        let id = instance.external_id(node).expect("customer ID exists");
        if !seen.contains(&id) {
            unassigned.push(id);
        }
    }
    Ok(Some(ProjectedStart { routes, unassigned }))
}

/// Solve within a single fleet and budget, emitting each independently checked incumbent.
pub fn solve_dispatch(
    instance: &Instance,
    config: &DispatchConfig,
    previous_routes: Option<&[Vec<i64>]>,
    mut on_incumbent: impl FnMut(&Incumbent),
) -> Result<DispatchResult, DispatchError> {
    let start = Instant::now();
    validate_config(instance, &config.engine)?;
    let mut stop = || expired(config.engine.budget, start);
    let projected_start = previous_routes.and_then(|routes| {
        project_previous_until(instance, routes, &mut stop)
            .ok()
            .flatten()
    });
    let proof = infeasibility_proof(instance, config.fleet);
    let mut timings = DispatchTimings {
        setup: start.elapsed(),
        ..DispatchTimings::default()
    };
    let mut warm_start = if previous_routes.is_some() {
        WarmStartStatus::Rejected
    } else {
        WarmStartStatus::NotProvided
    };
    let mut stats = SearchStats::default();
    let mut restarts = 0;
    let mut best = None;

    let status = if let Some(proof) = proof {
        DispatchStatus::ProvenInfeasible(proof)
    } else {
        let mut initial = None;
        if let Some(projected) = &projected_start
            && let Some(mut candidate) = warm_solution(instance, config.fleet, projected, &mut stop)
        {
            let report = if warm_uses_admissible_fleet(instance, config.fleet, &candidate) {
                candidate.remove_empty(instance);
                RepairOutcome::Feasible
            } else {
                repair(instance, config, &mut candidate, &mut stats, &mut stop)
            };
            if report == RepairOutcome::Feasible {
                let identical = previous_routes
                    .is_some_and(|previous| previous == projected.routes)
                    && projected.unassigned.is_empty()
                    && candidate
                        .routes
                        .iter()
                        .filter(|route| !route.is_empty())
                        .map(|route| {
                            route
                                .iter()
                                .map(|&node| instance.external_id(node).unwrap())
                                .collect::<Vec<_>>()
                        })
                        .eq(projected
                            .routes
                            .iter()
                            .filter(|route| !route.is_empty())
                            .cloned());
                warm_start = if identical {
                    WarmStartStatus::Accepted
                } else {
                    WarmStartStatus::Repaired
                };
                initial = Some(candidate);
            }
        }
        if initial.is_none() {
            let mut rng = ConstructionRng(config.engine.seed);
            for attempt in 0..=config.max_restarts {
                if stop() {
                    break;
                }
                restarts = attempt;
                let Some(mut candidate) =
                    fresh_solution(instance, config.fleet, attempt, &mut rng, &mut stop)
                else {
                    break;
                };
                match repair(instance, config, &mut candidate, &mut stats, &mut stop) {
                    RepairOutcome::Feasible => {
                        initial = Some(candidate);
                        break;
                    }
                    RepairOutcome::Interrupted => break,
                    RepairOutcome::Stalled => {}
                }
            }
        }
        if let Some((initial, checked)) = initial
            .filter(|_| !stop())
            .map(|state| {
                checked_incumbent(instance, config.fleet, 0, &state).map(|checked| (state, checked))
            })
            .transpose()?
            .filter(|_| !stop())
        {
            best = Some(checked);
            timings.first_checked_feasible = Some(start.elapsed());
            let mut best_time = timings.first_checked_feasible;
            on_incumbent(best.as_ref().unwrap());

            if !stop() {
                let mut check_error = None;
                let mut emit = |iteration, state: &Solution| {
                    if expired(config.engine.budget, start) {
                        return;
                    }
                    let checked = match checked_incumbent(instance, config.fleet, iteration, state)
                    {
                        Ok(checked) => checked,
                        Err(error) => {
                            check_error = Some(error);
                            return;
                        }
                    };
                    if !expired(config.engine.budget, start)
                        && best
                            .as_ref()
                            .is_none_or(|old| strictly_better(checked.cost, old.cost))
                    {
                        best_time = Some(start.elapsed());
                        on_incumbent(&checked);
                        best = Some(checked);
                    }
                };
                let search = improve_dispatch(
                    instance,
                    &config.engine,
                    initial,
                    config.fleet,
                    &mut stop,
                    &mut emit,
                )?;
                if let Some(error) = check_error {
                    return Err(error.into());
                }
                stats.merge(search);
            }
            stats.best_iteration = best.as_ref().unwrap().iteration;
            stats.first_feasible_time = timings.first_checked_feasible;
            stats.best_time = best_time;
            DispatchStatus::Feasible
        } else {
            if previous_routes.is_some() {
                warm_start = WarmStartStatus::Rejected;
            }
            DispatchStatus::NoFeasibleFound
        }
    };
    timings.end_to_end = start.elapsed();
    timings.search = timings.end_to_end - timings.setup;
    stats.search_time = timings.search;
    Ok(DispatchResult {
        status,
        best,
        warm_start,
        projected_start,
        timings,
        stats,
        restarts,
    })
}

fn checked_incumbent(
    instance: &Instance,
    fleet: Fleet,
    iteration: u64,
    state: &Solution,
) -> Result<Incumbent, CheckError> {
    let claimed = (!instance.has_integer_costs()).then_some(Cost::Floating(state.f));
    let checked = check_routes(instance, &state.routes, fleet, claimed)?;
    if let Cost::Integer(objective) = checked.cost
        && state.f != objective as f64
    {
        return Err(CheckError::ObjectiveMismatch {
            computed: checked.cost,
            claimed: Cost::Floating(state.f),
        });
    }
    Ok(Incumbent {
        solution: state.clone(),
        cost: checked.cost,
        iteration,
    })
}

fn strictly_better(current: Cost, best: Cost) -> bool {
    match (current, best) {
        (Cost::Integer(current), Cost::Integer(best)) => current < best,
        (Cost::Floating(current), Cost::Floating(best)) => current < best,
        _ => unreachable!("one objective type per instance"),
    }
}

fn fleet_limit(fleet: Fleet) -> usize {
    match fleet {
        Fleet::AtMost(limit) | Fleet::Exactly(limit) => limit,
    }
}

fn expired(budget: Budget, start: Instant) -> bool {
    matches!(budget, Budget::Time(limit) if start.elapsed() >= limit)
}

fn infeasibility_proof(instance: &Instance, fleet: Fleet) -> Option<InfeasibilityProof> {
    let customers = instance.size() - 1;
    let limit = fleet_limit(fleet);
    if limit == 0 && customers > 0 {
        return Some(InfeasibilityProof::NoVehicles { customers });
    }
    if matches!(fleet, Fleet::Exactly(_)) && customers < limit {
        return Some(InfeasibilityProof::NotEnoughCustomers {
            customers,
            required_routes: limit,
        });
    }
    for (node, &demand) in instance.demand.iter().enumerate().skip(1) {
        if demand > instance.capacity {
            return Some(InfeasibilityProof::CustomerDemand {
                customer: instance.external_id(node).unwrap(),
                demand,
                capacity: instance.capacity,
            });
        }
    }
    let demand = instance.demand.iter().map(|&value| i128::from(value)).sum();
    let fleet_capacity = i128::from(instance.capacity) * limit as i128;
    (demand > fleet_capacity).then_some(InfeasibilityProof::TotalDemand {
        demand,
        fleet_capacity,
    })
}

fn repair(
    instance: &Instance,
    config: &DispatchConfig,
    candidate: &mut Solution,
    stats: &mut SearchStats,
    stop: &mut dyn FnMut() -> bool,
) -> RepairOutcome {
    let report = make_feasible_until(
        candidate,
        instance,
        config.engine.varphi,
        config.fleet,
        config.engine.epsilon,
        stop,
    );
    stats.repair_calls += 1;
    stats.accepted_moves += report.moves;
    if report.outcome != RepairOutcome::Feasible {
        stats.failed_repairs += 1;
    }
    report.outcome
}

fn warm_solution(
    instance: &Instance,
    fleet: Fleet,
    projected: &ProjectedStart,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Solution> {
    let limit = fleet_limit(fleet).min(instance.size() - 1);
    let mut routes: Vec<_> = projected
        .routes
        .iter()
        .filter(|route| !route.is_empty())
        .map(|route| {
            route
                .iter()
                .map(|&id| instance.internal_id(id).unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    if routes.len() > limit || stop() {
        return None;
    }
    let slots = match fleet {
        Fleet::Exactly(limit) => limit,
        Fleet::AtMost(_) => routes
            .len()
            .max(instance.min_number_routes())
            .max(usize::from(limit > 0)),
    };
    routes.resize_with(slots, Vec::new);
    let mut candidate = Solution::from_routes(instance.size(), routes, instance);
    mark_dirty(&mut candidate);
    let mut pending: Vec<_> = projected
        .unassigned
        .iter()
        .map(|&id| instance.internal_id(id).unwrap())
        .collect();
    pending.sort_by_key(|&node| std::cmp::Reverse(instance.demand[node]));
    for node in pending {
        if !insert_best_fit(instance, &mut candidate, node, stop) {
            return None;
        }
    }
    Some(candidate)
}

fn warm_uses_admissible_fleet(instance: &Instance, fleet: Fleet, candidate: &Solution) -> bool {
    let active = candidate
        .routes
        .iter()
        .filter(|route| !route.is_empty())
        .count();
    let fleet_valid = match fleet {
        Fleet::AtMost(limit) => active <= limit,
        Fleet::Exactly(limit) => active == limit,
    };
    fleet_valid
        && (0..candidate.routes.len()).all(|route| candidate.load(route) <= instance.capacity)
}

fn fresh_solution(
    instance: &Instance,
    fleet: Fleet,
    attempt: usize,
    rng: &mut ConstructionRng,
    stop: &mut dyn FnMut() -> bool,
) -> Option<Solution> {
    let customers = instance.size() - 1;
    let min_routes = instance.min_number_routes().max(usize::from(customers > 0));
    let max_routes = fleet_limit(fleet).min(customers);
    let slots = match fleet {
        Fleet::Exactly(limit) => limit,
        Fleet::AtMost(_) if attempt == 0 => min_routes,
        Fleet::AtMost(_) => max_routes,
    };
    let mut solution = Solution::new(instance.size(), slots);
    let mut pending: Vec<_> = (1..instance.size()).collect();
    if attempt > 0 {
        for end in (1..pending.len()).rev() {
            let index = (rng.next() % (end as u64 + 1)) as usize;
            pending.swap(index, end);
        }
    }
    if attempt.is_multiple_of(2) {
        pending.sort_by_key(|&node| std::cmp::Reverse(instance.demand[node]));
    }
    for node in pending {
        if !insert_best_fit(instance, &mut solution, node, stop) {
            return None;
        }
    }
    mark_dirty(&mut solution);
    Some(solution)
}

/// Prefer least spare capacity among fitting routes, then lowest insertion cost.
/// If a customer fits nowhere, leave the least excess for the bounded repair.
fn insert_best_fit(
    instance: &Instance,
    solution: &mut Solution,
    node: usize,
    stop: &mut dyn FnMut() -> bool,
) -> bool {
    let demand = instance.demand[node];
    let mut best = None;
    for route in 0..solution.routes.len() {
        let slack = instance.capacity - solution.load(route) - demand;
        let rank = (slack < 0, slack.unsigned_abs());
        if best.is_some_and(|(best_rank, _, _)| rank > best_rank) {
            continue;
        }
        let depot = solution.depot(route);
        let mut after = depot;
        loop {
            if stop() {
                return false;
            }
            let a = solution.id(after);
            let b = solution.id(solution.next(after));
            let delta = instance.dist(a, node) + instance.dist(node, b) - instance.dist(a, b);
            if best.is_none_or(|(best_rank, best_delta, _)| {
                rank < best_rank || (rank == best_rank && delta < best_delta)
            }) {
                best = Some((rank, delta, after));
            }
            after = solution.next(after);
            if after == depot {
                break;
            }
        }
    }
    if let Some((_, _, after)) = best {
        solution.insert_after(node, after, instance);
        true
    } else {
        false
    }
}

fn mark_dirty(solution: &mut Solution) {
    solution.modified.fill(true);
    solution.node_modified.fill(true);
}

struct ConstructionRng(u64);

impl ConstructionRng {
    fn next(&mut self) -> u64 {
        // SplitMix64 keeps construction restarts reproducible independently of perturbation.
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^ (value >> 31)
    }
}
