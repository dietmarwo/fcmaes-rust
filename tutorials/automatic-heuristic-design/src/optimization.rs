//! Seeded, equal-budget scalar searches for removal-rule coefficients.

use fcmaes_core::{BiteOpt, BiteParams, Cmaes, CmaesParams, De, DeParams, Fitness, Rng};
use fcmaes_surrogate::{Config, Observation, Round, Space, StrategyState, Value, propose};

const POPULATION: i32 = 6;
const GP_INITIAL_POINTS: usize = 4;

/// Evaluate exactly `budget` proposals from the named method, in proposal order.
/// All methods search the unit box; the callback receives physical coordinates.
/// The caller accounts for any separately evaluated starting configuration.
pub fn search<F: FnMut(&[f64]) -> f64>(
    method: &str,
    bounds: &[(f64, f64)],
    budget: usize,
    seed: u64,
    mut objective: F,
) -> Result<(), String> {
    if !(7..=31).contains(&budget) {
        return Err("search budget must be between 7 and 31 evaluations".into());
    }
    let dim = bounds.len();
    if !(1..=fcmaes_surrogate::MAX_DIMENSION).contains(&dim) {
        return Err("search needs between 1 and 32 coordinates".into());
    }
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo >= hi || !(hi - lo).is_finite() {
            return Err(format!("invalid search interval at coordinate {i}"));
        }
    }

    let mut point = vec![0.0; dim];
    let mut evaluate = |unit: &[f64]| {
        for ((value, &u), &(lo, hi)) in point.iter_mut().zip(unit).zip(bounds) {
            *value = (lo + u * (hi - lo)).clamp(lo, hi);
        }
        let loss = objective(&point);
        if loss.is_finite() {
            loss
        } else {
            fcmaes_core::NAN_REPLACEMENT
        }
    };

    let lower = vec![0.0; dim];
    let upper = vec![1.0; dim];
    match method {
        "random" => {
            let mut rng = Rng::new(seed);
            for _ in 0..budget {
                evaluate(&rng.uniform_vec(dim));
            }
        }
        "biteopt" => {
            let params = BiteParams {
                popsize: POPULATION,
                max_evaluations: budget as u64,
                seed,
                ..BiteParams::default()
            };
            let mut bite = BiteOpt::new(&lower, &upper, None, &params);
            let result = bite.optimize_batch(1, |rows| rows.iter().map(|x| evaluate(x)).collect());
            if result.evaluations != budget as u64 {
                return Err("BiteOpt stopped before its evaluation budget".into());
            }
        }
        "de" => {
            let params = DeParams {
                popsize: POPULATION,
                max_evaluations: budget as u64,
                seed,
                ..DeParams::default()
            };
            let fitness = Fitness::new(dim, 1, lower, upper);
            let mut de = De::new(fitness, &[], &[], None, &params);
            let remaining =
                evaluate_populations(&mut de, De::ask, De::try_tell, budget, &mut evaluate)?;
            if remaining != 0 {
                return Err("DE stopped before its evaluation budget".into());
            }
        }
        "cma" => {
            let mut params = CmaesParams {
                popsize: POPULATION,
                max_evaluations: budget as u64,
                seed,
                ..CmaesParams::default()
            };
            let fitness = Fitness::new(dim, 1, lower, upper);
            let midpoint = vec![0.5; dim];
            let mut restart_rng = Rng::new(seed);
            let mut remaining = budget;
            while remaining > 0 {
                let mut cma = Cmaes::new(fitness.clone(), &midpoint, &[0.25], &params);
                remaining = evaluate_populations(
                    &mut cma,
                    Cmaes::ask,
                    Cmaes::try_tell,
                    remaining,
                    &mut evaluate,
                )?;
                // Honor any numerical stop with another seeded CMA-ES run.
                params.seed = restart_rng.next_u64();
            }
        }
        "gp" => {
            let space = Space::new(lower, upper, vec![false; dim]).map_err(|e| e.to_string())?;
            gaussian_process(&space, budget, seed, &mut evaluate)?;
        }
        _ => return Err(format!("unknown search method {method:?}")),
    }
    Ok(())
}

fn evaluate_populations<O>(
    optimizer: &mut O,
    ask: impl Fn(&mut O) -> Vec<Vec<f64>>,
    tell: impl Fn(&mut O, &[f64]) -> Result<i32, &'static str>,
    mut remaining: usize,
    evaluate: &mut impl FnMut(&[f64]) -> f64,
) -> Result<usize, String> {
    while remaining > 0 {
        let rows = ask(optimizer);
        let scores: Vec<_> = rows.iter().take(remaining).map(|x| evaluate(x)).collect();
        remaining -= scores.len();
        // A final incomplete population supplies real evaluations to the caller's
        // ledger. The optimizer's distribution takes only full batches.
        if scores.len() < rows.len() || tell(optimizer, &scores)? != 0 {
            break;
        }
    }
    Ok(remaining)
}

fn gaussian_process(
    space: &Space,
    budget: usize,
    seed: u64,
    evaluate: &mut impl FnMut(&[f64]) -> f64,
) -> Result<(), String> {
    let config = Config {
        initial_points: GP_INITIAL_POINTS,
        candidates: 96,
        fit_restarts: 1,
        fit_iterations: 16,
        ..Config::default()
    };
    // The surrogate uses the current Rayon pool for fitting and acquisition.
    // Restrict it to one thread. Routing trials run outside this pool.
    let proposal_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| e.to_string())?;
    let mut history = Vec::with_capacity(budget);
    let mut state = StrategyState::default();
    for id in 0..budget {
        let proposal = proposal_pool
            .install(|| {
                propose(
                    &Round {
                        space,
                        history: &history,
                        pending: &[],
                        state: &state,
                        config: &config,
                        seed,
                        count: 1,
                    },
                    &|| false,
                )
            })
            .map_err(|e| e.to_string())?;
        let x = proposal
            .points
            .into_iter()
            .next()
            .ok_or("empty GP proposal")?;
        let loss = evaluate(&x);
        let value = if loss.abs() < config.failure_threshold {
            Value::Finite(loss)
        } else {
            Value::Failed("objective outside GP's finite scoring range".into())
        };
        history.push(Observation {
            id: id as u64,
            x,
            value,
        });
        state = proposal.state;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: [(f64, f64); 5] = [(-1., 6.), (0.8, 1.), (0., 64.), (0., 3.), (0.1, 64.)];
    const METHODS: [&str; 5] = ["random", "biteopt", "de", "cma", "gp"];

    fn trace(
        method: &str,
        bounds: &[(f64, f64)],
        budget: usize,
        seed: u64,
        score: impl Fn(&[f64]) -> f64,
    ) -> Vec<Vec<f64>> {
        let mut points = Vec::new();
        search(method, bounds, budget, seed, |x| {
            assert_eq!(x.len(), bounds.len());
            for (&value, &(lo, hi)) in x.iter().zip(bounds) {
                assert!((lo..=hi).contains(&value));
            }
            points.push(x.to_vec());
            score(x)
        })
        .unwrap();
        assert_eq!(points.len(), budget);
        points
    }

    #[test]
    fn bounded_and_repeatable_with_partial_populations() {
        for method in METHODS {
            for budget in [7, 15, 31] {
                let score = |x: &[f64]| x.iter().map(|v| v * v).sum();
                let first = trace(method, &BOUNDS, budget, 42, score);
                assert_eq!(first, trace(method, &BOUNDS, budget, 42, score), "{method}");
            }
        }
    }

    #[test]
    fn optimizers_use_feedback_at_smoke_budget() {
        for method in ["biteopt", "de", "cma", "gp"] {
            let low = trace(method, &BOUNDS, 7, 42, |x| x[0]);
            let high = trace(method, &BOUNDS, 7, 42, |x| -x[0]);
            let initial = if method == "gp" {
                GP_INITIAL_POINTS
            } else {
                POPULATION as usize
            };
            assert_eq!(&low[..initial], &high[..initial], "{method}");
            assert_ne!(&low[initial..], &high[initial..], "{method}");
        }
    }

    #[test]
    fn flat_and_nonfinite_losses_preserve_budget() {
        for method in METHODS {
            trace(method, &BOUNDS, 31, 123, |_| 100.0);
            trace(method, &BOUNDS, 7, 123, |_| f64::NAN);
        }
    }

    #[test]
    fn biteopt_uses_hybrid_bounds() {
        let hybrid_bounds = [(0., 2.), (0., 2.), (0., 0.5), (0., 0.3)];
        trace("biteopt", &hybrid_bounds, 7, 42, |x| x[3]);
    }

    #[test]
    fn invalid_inputs_never_call_objective() {
        let fail = |_: &[f64]| panic!("objective called for invalid search");
        assert!(search("unknown", &BOUNDS, 7, 10, fail).is_err());
        assert!(search("random", &[], 7, 10, fail).is_err());
        assert!(search("random", &[(1.0, 1.0)], 7, 10, fail).is_err());
        assert!(search("random", &[(0.0, f64::INFINITY)], 7, 10, fail).is_err());
        assert!(search("random", &BOUNDS, 6, 10, fail).is_err());
        assert!(search("random", &BOUNDS, 32, 10, fail).is_err());
    }
}
