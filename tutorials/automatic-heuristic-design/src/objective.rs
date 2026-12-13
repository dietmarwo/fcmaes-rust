//! Fixed-work dispatch, independent scoring, and observable route behavior.
use crate::model::{DDD_BOUNDS, Evaluation, HYBRID_BOUNDS, Observation, Policy, Trial};
use crate::validation::{CheckedPlan, check_plan, check_prior};
use ails_rust::checker::{Cost, Fleet};
use ails_rust::dispatch::{DispatchConfig, DispatchResult, DispatchStatus, solve_dispatch};
use ails_rust::engine::{Budget, EngineConfig};
use ails_rust::selectors::{Selector, SelectorParameters};
use rayon::prelude::*;
use std::collections::HashMap;

const MAX_RESTARTS: usize = 8;
const MISS_FLOOR: f64 = 1_000_000.0;
type SelectorConfig = (Option<Selector>, Option<SelectorParameters>);
type TrialResult = (Observation, [f64; 2]);

/// Solve the whole block with one fixed policy.
pub fn evaluate(policy: &Policy, trials: &[Trial], iterations: u64) -> Evaluation {
    let selector = decode(policy);
    let results = trials
        .par_iter()
        .map(|trial| evaluate_trial(trial, selector.clone(), iterations))
        .collect();
    aggregate(trials, results)
}

/// Solve a block with one frozen policy per trial, in matching input order.
pub fn evaluate_many(policies: &[Policy], trials: &[Trial], iterations: u64) -> Evaluation {
    assert_eq!(
        policies.len(),
        trials.len(),
        "expected one policy per trial"
    );
    let results = trials
        .par_iter()
        .zip(policies.par_iter())
        .map(|(trial, policy)| evaluate_trial(trial, decode(policy), iterations))
        .collect();
    aggregate(trials, results)
}

fn decode(policy: &Policy) -> Result<SelectorConfig, String> {
    let (selector, parameters) = match policy {
        Policy::Baseline => (None, None),
        Policy::Seed => (Some(Selector::Seed), None),
        Policy::Pfd => (Some(Selector::Pfd), None),
        Policy::Ddd => (Some(Selector::Ddd), None),
        Policy::En => (Some(Selector::En), None),
        Policy::Designed => (Some(Selector::Designed), None),
        Policy::Tuned(x) => {
            check_bounds(x, &DDD_BOUNDS, "DDD")?;
            let fields = [
                ("shell_step", 2_f64.powi(x[0].round() as i32)),
                ("shell_decay", x[1]),
                ("demand_weight", x[2]),
                ("noise_weight", x[3]),
                ("distance_offset", x[4]),
            ];
            let values = fields.map(|(_, value)| value.to_string());
            let assignments = fields
                .iter()
                .zip(&values)
                .map(|(&(name, _), value)| (name, value.as_str()));
            let parameters = SelectorParameters::parse("ddd", assignments)?.occupied_shells();
            (Some(Selector::Ddd), Some(parameters))
        }
        Policy::Code(index) => (
            Some(Selector::Designed),
            Some(SelectorParameters::proposal(*index)?),
        ),
        Policy::Hybrid(weights) => {
            check_bounds(weights, &HYBRID_BOUNDS, "hybrid")?;
            (
                Some(Selector::Designed),
                Some(SelectorParameters::hybrid(*weights)?),
            )
        }
    };
    Ok((selector, parameters))
}

fn check_bounds<const N: usize>(
    point: &[f64; N],
    bounds: &[(f64, f64); N],
    label: &str,
) -> Result<(), String> {
    for (index, (&value, &(lower, upper))) in point.iter().zip(bounds).enumerate() {
        if !(lower..=upper).contains(&value) {
            return Err(format!(
                "{label} coordinate {} ({value}) is outside [{lower}, {upper}]",
                index + 1
            ));
        }
    }
    Ok(())
}

fn evaluate_trial(
    trial: &Trial,
    selector: Result<SelectorConfig, String>,
    iterations: u64,
) -> TrialResult {
    if let Err(error) = check_prior(trial) {
        return miss(format!("invalid prior: {error}"), 0, 0);
    }
    let (selector, selector_parameters) = match selector {
        Ok(settings) => settings,
        Err(error) => return miss(format!("invalid policy: {error}"), 0, 0),
    };
    let config = DispatchConfig {
        engine: EngineConfig {
            seed: trial.seed,
            budget: Budget::Iterations(iterations),
            selector,
            selector_parameters,
            ..EngineConfig::default()
        },
        fleet: Fleet::Exactly(trial.fleet),
        max_restarts: MAX_RESTARTS,
    };
    let previous = trial.warm.then_some(trial.prior.as_slice());
    let result = match solve_dispatch(&trial.instance, &config, previous, |_| {}) {
        Ok(result) => result,
        Err(error) => return miss(format!("dispatch error: {error}"), 0, 0),
    };
    let calls = result.stats.selector_calls;
    let fallbacks = result.stats.selector_fallbacks;
    match checked_result(trial, result, iterations) {
        Ok((routes, checked)) => {
            let behavior = route_behavior(trial, &routes, &checked.loads);
            (
                Observation {
                    cost: Some(checked.cost),
                    calls,
                    fallbacks,
                    error: None,
                    routes,
                },
                behavior,
            )
        }
        Err(error) => miss(error, calls, fallbacks),
    }
}

fn checked_result(
    trial: &Trial,
    result: DispatchResult,
    iterations: u64,
) -> Result<(Vec<Vec<i64>>, CheckedPlan), String> {
    if let Some(error) = result.stats.selector_failure {
        return Err(format!("selector failure: {}", error.name()));
    }
    match result.status {
        DispatchStatus::Feasible => {}
        DispatchStatus::NoFeasibleFound => return Err("dispatch found no feasible plan".into()),
        DispatchStatus::ProvenInfeasible(proof) => {
            return Err(format!("dispatch proved infeasibility: {proof:?}"));
        }
    }
    if result.stats.iterations != iterations {
        return Err(format!(
            "expected {iterations} iterations, got {}",
            result.stats.iterations
        ));
    }
    if trial.warm && result.warm_start != ails_rust::dispatch::WarmStartStatus::Accepted {
        return Err("solver did not accept the common repriced prior".into());
    }
    let incumbent = result.best.ok_or("dispatch returned no incumbent")?;
    let cost = match incumbent.cost {
        Cost::Integer(cost) => u64::try_from(cost).map_err(|_| "solver cost exceeds u64")?,
        Cost::Floating(_) => return Err("solver cost is not an integer".into()),
    };
    let routes: Vec<Vec<i64>> = incumbent
        .solution
        .routes
        .iter()
        .map(|route| {
            route
                .iter()
                .map(|&node| {
                    trial
                        .instance
                        .external_id(node)
                        .ok_or_else(|| format!("invalid solver node {node}"))
                })
                .collect()
        })
        .collect::<Result<_, _>>()?;
    let checked = check_plan(&trial.instance, &routes, trial.fleet, Some(cost))
        .map_err(|error| format!("invalid final route plan: {error}"))?;
    if trial.warm && checked.cost > trial.prior_cost {
        return Err("warm search lost the feasible prior".into());
    }
    Ok((routes, checked))
}

fn miss(error: String, calls: u64, fallbacks: u64) -> TrialResult {
    (
        Observation {
            cost: None,
            calls,
            fallbacks,
            error: Some(error),
            routes: Vec::new(),
        },
        [0.0, 0.0],
    )
}

pub(crate) fn trial_loss(trial: &Trial, observation: &Observation) -> f64 {
    let prior = trial.prior_cost.max(1) as f64;
    if let Some(cost) = observation.cost {
        return 100.0 * cost as f64 / prior;
    }
    // A nonempty tour has one more leg than customers. Twice the customer
    // count therefore bounds the total legs of every feasible plan.
    let legs = 2.0 * (trial.instance.size() - 1) as f64;
    let upper_bound = 100.0 * legs * trial.instance.largest_dist / prior;
    MISS_FLOOR.max(100.0 + upper_bound)
}

fn aggregate(trials: &[Trial], results: Vec<TrialResult>) -> Evaluation {
    let mut score = 0.0;
    let mut behavior = [0.0; 2];
    let mut checked = 0_usize;
    let mut observations = Vec::with_capacity(trials.len());
    // Indexed collection and serial reduction keep even the floating-point
    // additions in the same order, independent of the worker count.
    for (trial, (observation, descriptor)) in trials.iter().zip(results) {
        score += trial_loss(trial, &observation);
        if observation.cost.is_some() {
            checked += 1;
            for (sum, value) in behavior.iter_mut().zip(descriptor) {
                *sum += value;
            }
        }
        observations.push(observation);
    }
    Evaluation {
        score: if trials.is_empty() {
            MISS_FLOOR
        } else {
            score / trials.len() as f64
        },
        observations,
        behavior: behavior.map(|sum| sum / checked.max(1) as f64),
    }
}

fn route_behavior(trial: &Trial, routes: &[Vec<i64>], loads: &[i64]) -> [f64; 2] {
    let depot = trial.instance.external_id(0).expect("depot ID exists");
    let mut remaining = HashMap::<_, usize>::new();
    for leg in undirected_legs(&trial.prior, depot) {
        *remaining.entry(leg).or_default() += 1;
    }
    let total: usize = remaining.values().sum();
    for leg in undirected_legs(routes, depot) {
        if let Some(count) = remaining.get_mut(&leg) {
            *count = count.saturating_sub(1);
        }
    }
    let removed: usize = remaining.values().sum();
    let load_range = loads
        .iter()
        .min()
        .zip(loads.iter().max())
        .map_or(0, |(&min, &max)| max - min);
    [
        removed as f64 / total.max(1) as f64,
        load_range as f64 / trial.instance.capacity as f64,
    ]
}

fn undirected_legs(routes: &[Vec<i64>], depot: i64) -> impl Iterator<Item = (i64, i64)> + '_ {
    routes.iter().flat_map(move |route| {
        let from = std::iter::once(depot).chain(route.iter().copied());
        let to = route.iter().copied().chain(std::iter::once(depot));
        from.zip(to).map(|(a, b)| (a.min(b), a.max(b)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DDD_DEFAULT, HYBRID_DEFAULT};
    use ails_rust::instance::Instance;
    use std::sync::Arc;

    fn trial(warm: bool) -> Trial {
        let points = (0..=40)
            .map(|n| (((61 * n) % 253) as f64, ((19 * n + n * n) % 149) as f64))
            .collect();
        let demand = std::iter::once(0)
            .chain(std::iter::repeat_n(1, 40))
            .collect();
        let instance = Arc::new(Instance::from_euclidean(12, demand, points, true, 40).unwrap());
        // Four routes of ten consecutive customer IDs, 2 through 41.
        let prior: Vec<Vec<i64>> = (0..4_i64)
            .map(|route| (2 + 10 * route..12 + 10 * route).collect())
            .collect();
        let prior_cost = check_plan(&instance, &prior, 4, None).unwrap().cost;
        Trial {
            id: format!("fixture-{warm}"),
            customers: 40,
            fleet: 4,
            seed: 81283,
            warm,
            instance,
            prior,
            prior_cost,
        }
    }

    #[test]
    fn decodes_radius_and_rejects_outside_search_bounds() {
        let occupied = |step: &str| {
            Some(
                SelectorParameters::parse("ddd", [("shell_step", step)])
                    .unwrap()
                    .occupied_shells(),
            )
        };
        for (exponent, expected) in [(-1.0, "0.5"), (-0.4, "1"), (0.5, "2"), (6.0, "64")] {
            let mut point = DDD_DEFAULT;
            point[0] = exponent;
            assert_eq!(
                decode(&Policy::Tuned(point)),
                Ok((Some(Selector::Ddd), occupied(expected)))
            );
        }
        assert_eq!(decode(&Policy::Ddd), Ok((Some(Selector::Ddd), None)));
        for (axis, out_of_bounds) in [
            (0, -1.01),
            (0, 6.01),
            (1, 0.79),
            (2, f64::NAN),
            (3, 3.01),
            (4, f64::INFINITY),
        ] {
            let mut point = DDD_DEFAULT;
            point[axis] = out_of_bounds;
            assert!(decode(&Policy::Tuned(point)).is_err(), "axis {axis}");
        }
        assert!(decode(&Policy::Code(32)).is_err());
        assert!(decode(&Policy::Hybrid([2.01, 0.9, 0.12, 0.06])).is_err());
    }

    #[test]
    fn controls_match_upstream_dispatch_counters_routes_and_cost() {
        let cases = [
            (Policy::Baseline, None),
            (Policy::Seed, Some(Selector::Seed)),
            (Policy::Pfd, Some(Selector::Pfd)),
            (Policy::Ddd, Some(Selector::Ddd)),
            (Policy::En, Some(Selector::En)),
            (Policy::Designed, Some(Selector::Designed)),
        ];
        for warm in [false, true] {
            let trial = trial(warm);
            for (policy, selector) in &cases {
                let config = DispatchConfig {
                    engine: EngineConfig {
                        seed: trial.seed,
                        budget: Budget::Iterations(5),
                        selector: *selector,
                        ..EngineConfig::default()
                    },
                    fleet: Fleet::Exactly(4),
                    max_restarts: 8,
                };
                let expected = solve_dispatch(
                    &trial.instance,
                    &config,
                    trial.warm.then_some(trial.prior.as_slice()),
                    |_| {},
                )
                .unwrap();
                let result = evaluate(policy, std::slice::from_ref(&trial), 5);
                let observed = &result.observations[0];
                assert_eq!(observed.calls, expected.stats.selector_calls);
                assert_eq!(observed.fallbacks, expected.stats.selector_fallbacks);
                if let Some(error) = expected.stats.selector_failure {
                    assert_eq!(observed.cost, None);
                    assert_eq!(
                        observed.error.as_deref(),
                        Some(format!("selector failure: {}", error.name()).as_str())
                    );
                    continue;
                }
                let best = expected.best.unwrap();
                let routes = best
                    .solution
                    .routes
                    .iter()
                    .map(|route| {
                        route
                            .iter()
                            .map(|&node| trial.instance.external_id(node).unwrap())
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let Cost::Integer(cost) = best.cost else {
                    panic!("expected integer cost")
                };
                assert_eq!(observed.cost, Some(cost.try_into().unwrap()));
                assert_eq!(observed.routes, routes);
                assert_eq!(result.score, 100.0 * cost as f64 / trial.prior_cost as f64);
                if warm {
                    assert!(observed.cost.unwrap() <= trial.prior_cost);
                }
            }
        }
    }

    #[test]
    fn malformed_inputs_and_dispatch_errors_are_misses() {
        let valid = trial(true);
        let mut bad_prior = valid.clone();
        bad_prior.prior_cost += 1;

        let instance = Arc::new(
            Instance::from_matrix(1, vec![0, 1], vec![vec![0, 1], vec![2, 0]], 1).unwrap(),
        );
        let unsupported = Trial {
            id: "asymmetric".into(),
            customers: 1,
            fleet: 1,
            seed: 1,
            warm: false,
            instance,
            prior: vec![vec![2]],
            prior_cost: 3,
        };
        check_prior(&unsupported).unwrap();

        let trials = [valid.clone(), valid, bad_prior, unsupported];
        let policies = [
            Policy::Baseline,
            Policy::Code(32),
            Policy::Ddd,
            Policy::Baseline,
        ];
        let result = evaluate_many(&policies, &trials, 3);
        assert_eq!(result.misses(), 3);
        assert!(result.observations[0].cost.is_some());
        for (observation, expected) in result.observations[1..].iter().zip([
            "invalid policy",
            "invalid prior",
            "dispatch error",
        ]) {
            assert_eq!(observation.calls, 0);
            assert_eq!(observation.fallbacks, 0);
            assert!(observation.error.as_deref().unwrap().starts_with(expected));
        }
        assert_eq!(
            result.score,
            (trial_loss(&trials[0], &result.observations[0]) + 3.0 * MISS_FLOOR) / 4.0,
        );
    }

    #[test]
    fn portfolio_dispatch_is_ordered_and_isolated() {
        let trials = [trial(false), trial(true), trial(false), trial(true)];
        let policies = [
            Policy::Ddd,
            Policy::Tuned(DDD_DEFAULT),
            Policy::Code(30),
            Policy::Hybrid(HYBRID_DEFAULT),
        ];
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let serial = one.install(|| evaluate_many(&policies, &trials, 5));
        let parallel = four.install(|| evaluate_many(&policies, &trials, 5));
        assert_eq!(serial, parallel);
        for ((trial, policy), observation) in trials.iter().zip(policies).zip(parallel.observations)
        {
            let result = evaluate(&policy, std::slice::from_ref(trial), 5);
            assert_eq!(observation, result.observations[0]);
        }
        let trial = std::slice::from_ref(&trials[0]);
        assert_eq!(
            evaluate(&Policy::Code(0), trial, 5),
            evaluate(&Policy::Designed, trial, 5)
        );
        assert_eq!(
            evaluate(&Policy::Code(30), trial, 5),
            evaluate(&Policy::Hybrid(HYBRID_DEFAULT), trial, 5)
        );
    }

    #[test]
    fn descriptors_count_depot_edges_with_multiplicity_and_ignore_tour_orientation() {
        let mut trial = trial(true);
        trial.prior = vec![vec![2], vec![3, 4]];
        assert_eq!(
            route_behavior(&trial, &[vec![4, 3], vec![2]], &[2, 1]),
            [0.0, 1.0 / 12.0]
        );
        assert_eq!(
            route_behavior(&trial, &[vec![2, 4], vec![3]], &[2, 1]),
            [0.4, 1.0 / 12.0]
        );
    }
}
