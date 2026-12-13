//! Behavior-diverse training finalists and selection-only dispatch policies.

use crate::model::{Candidate, Policy, Portfolio, Trial};
use crate::objective::trial_loss;
use fcmaes_core::{Archive, MapElitesParams, Rng, map_elites};
use std::collections::BTreeMap;

const ARCHIVE_CELLS: usize = 9;

#[derive(Clone, Copy)]
enum BehaviorAxis {
    Tertiles(f64, f64),
    Split(f64),
    Constant(f64),
}

impl BehaviorAxis {
    fn fit(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        values.dedup();
        // Use the first value of each upper band as its inclusive boundary.
        match values.as_slice() {
            [] => Self::Tertiles(1.0 / 3.0, 2.0 / 3.0),
            &[value] => Self::Constant(value),
            &[_, upper] => Self::Split(upper),
            values => Self::Tertiles(values[values.len() / 3], values[2 * values.len() / 3]),
        }
    }

    fn cell_center(self, value: f64) -> f64 {
        let cell = match self {
            Self::Tertiles(lower, upper) => u8::from(value >= lower) + u8::from(value >= upper),
            Self::Split(upper) => 2 * u8::from(value >= upper),
            Self::Constant(reference) => u8::from(value >= reference) + u8::from(value > reference),
        };
        (f64::from(cell) + 0.5) / 3.0
    }
}

/// Run a serial MAP-Elites search in a 3×3 behavior grid calibrated from its
/// initial uniform training evaluations. Return the original objective-call
/// indices for the surviving niches, ordered by increasing loss.
pub fn illuminate<F: FnMut(&[f64]) -> (f64, [f64; 2])>(
    bounds: &[(f64, f64)],
    budget: usize,
    seed: u64,
    mut objective: F,
) -> Result<Vec<usize>, String> {
    if !(7..=31).contains(&budget) {
        return Err("MAP-Elites budget must be between 7 and 31".into());
    }
    if bounds.is_empty()
        || bounds
            .iter()
            .any(|&(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo >= hi)
    {
        return Err("MAP-Elites requires a nonempty box with finite, increasing bounds".into());
    }

    // Work in a unit box to give the mutation the same relative scale in
    // each coordinate. The objective sees the original units.
    let dim = bounds.len();
    let lower = vec![0.0; dim];
    let upper = vec![1.0; dim];
    let mut rng = Rng::new(seed);
    let mut archive = Archive::new(dim, &[0.0; 2], &[1.0; 2], ARCHIVE_CELLS, 0, &mut rng);
    archive.seed_uniform(&lower, &upper, &mut rng);
    let initial_calls = (budget / 2).min(ARCHIVE_CELLS);
    let initial = archive.xs()[..initial_calls].to_vec();
    let mut evaluate = |unit: &[f64]| {
        let point: Vec<_> = unit
            .iter()
            .zip(bounds)
            .map(|(&x, &(lo, hi))| ((1.0 - x) * lo + x * hi).clamp(lo, hi))
            .collect();
        let (mut loss, descriptor) = objective(&point);
        if descriptor.iter().any(|d| !(0.0..=1.0).contains(d)) {
            loss = f64::INFINITY;
        }
        (loss, descriptor)
    };

    let seed_evaluations = initial.iter().map(|x| evaluate(x)).collect::<Vec<_>>();
    let fit_axis = |axis| {
        BehaviorAxis::fit(
            seed_evaluations
                .iter()
                .filter(|(loss, _)| loss.is_finite())
                .map(|(_, raw)| raw[axis])
                .collect(),
        )
    };
    let axes = [fit_axis(0), fit_axis(1)];
    let map_behavior =
        |raw: [f64; 2]| [axes[0].cell_center(raw[0]), axes[1].cell_center(raw[1])].to_vec();
    let seed_evaluations = seed_evaluations
        .into_iter()
        .map(|(loss, raw)| (loss, map_behavior(raw)))
        .collect::<Vec<_>>();
    archive.update_evaluated(&initial, &seed_evaluations)?;
    archive.argsort();
    let mut ledger = Vec::with_capacity(budget);
    ledger.extend(
        initial
            .into_iter()
            .zip(seed_evaluations)
            .map(|(point, (loss, behavior))| (point, loss, behavior)),
    );
    {
        let mut fitness = |unit: &[f64]| {
            let (loss, raw) = evaluate(unit);
            let descriptor = map_behavior(raw);
            ledger.push((unit.to_vec(), loss, descriptor.clone()));
            (loss, descriptor)
        };
        map_elites(
            &mut archive,
            &mut fitness,
            &lower,
            &upper,
            &MapElitesParams {
                generations: budget - initial_calls,
                chunk_size: 1,
                use_sbx: false,
                iso_sigma: 0.1,
                ..Default::default()
            },
            &mut rng,
        );
    }
    if ledger.len() != budget {
        return Err(format!(
            "MAP-Elites made {} objective calls for budget {budget}",
            ledger.len()
        ));
    }

    let mut indices = Vec::with_capacity(archive.occupied());
    for (x, loss, descriptor) in archive.occupied_data() {
        // The archive keeps the first result on ties. Compare the complete
        // tuple to recover the correct observation even at a repeated point.
        let index = ledger
            .iter()
            .position(|(point, score, behavior)| {
                *point == x && *score == loss && *behavior == descriptor
            })
            .ok_or("MAP-Elites archive entry has no recorded evaluation")?;
        indices.push(index);
    }
    indices.sort_by(|&a, &b| ledger[a].1.total_cmp(&ledger[b].1).then(a.cmp(&b)));
    Ok(indices)
}

/// Depend only on customer count and whether a previous plan is available.
fn context(trial: &Trial) -> String {
    let size = match trial.customers {
        0..=40 => "1-40",
        41..=80 => "41-80",
        81..=160 => "81-160",
        _ => "161+",
    };
    let start = if trial.warm { "warm" } else { "cold" };
    format!("{size}/{start}")
}

/// Fit one policy per observed selection context, ranking by misses, loss
/// and then overall rank. Overall rank uses selection misses, score and input
/// order. The best overall candidate is the fallback for unseen contexts.
pub fn fit(candidates: &[Candidate], selection: &[Trial]) -> Result<Portfolio, String> {
    if candidates.is_empty() || selection.is_empty() {
        return Err("portfolio fitting requires candidates and selection trials".into());
    }
    for candidate in candidates {
        if candidate.selection.observations.len() != selection.len() {
            return Err(format!(
                "candidate {} has {} observations for {} selection trials",
                candidate.name,
                candidate.selection.observations.len(),
                selection.len()
            ));
        }
        if !candidate.selection.score.is_finite() {
            return Err(format!(
                "candidate {} has a nonfinite selection score",
                candidate.name
            ));
        }
    }

    let mut ranked = candidates
        .iter()
        .map(|candidate| (candidate, candidate.selection.misses()))
        .collect::<Vec<_>>();
    ranked.sort_by(|(a, misses_a), (b, misses_b)| {
        misses_a
            .cmp(misses_b)
            .then_with(|| a.selection.score.total_cmp(&b.selection.score))
    });
    let mut contexts = BTreeMap::<_, Vec<usize>>::new();
    for (index, trial) in selection.iter().enumerate() {
        contexts.entry(context(trial)).or_default().push(index);
    }
    let policies = contexts
        .into_iter()
        .map(|(key, indices)| {
            let (winner, _, _) = ranked
                .iter()
                .map(|&(candidate, _)| {
                    let mut loss = 0.0;
                    let mut misses = 0;
                    for &i in &indices {
                        let observation = &candidate.selection.observations[i];
                        misses += usize::from(observation.cost.is_none());
                        loss += trial_loss(&selection[i], observation);
                    }
                    (candidate, misses, loss)
                })
                .min_by(|(_, misses_a, loss_a), (_, misses_b, loss_b)| {
                    misses_a
                        .cmp(misses_b)
                        .then_with(|| loss_a.total_cmp(loss_b))
                })
                .unwrap();
            (key, winner.policy.clone())
        })
        .collect();
    Ok(Portfolio {
        fallback: ranked[0].0.policy.clone(),
        contexts: policies,
    })
}

/// Apply a frozen selection-time assignment using only pre-dispatch inputs.
pub fn choose<'a>(portfolio: &'a Portfolio, t: &Trial) -> &'a Policy {
    portfolio
        .contexts
        .get(&context(t))
        .unwrap_or(&portfolio.fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Evaluation, Observation};
    use ails_rust::instance::Instance;
    use std::sync::Arc;

    #[test]
    fn archive_survivors_are_first_best_in_each_niche_for_every_budget() {
        for budget in 7..=31 {
            let run = || {
                let mut trace = Vec::new();
                let indices = illuminate(&[(-2.0, 3.0), (10.0, 20.0)], budget, 44, |x| {
                    assert!((-2.0..=3.0).contains(&x[0]));
                    assert!((10.0..=20.0).contains(&x[1]));
                    let i = trace.len();
                    let group = i % 3;
                    let loss = 10.0 - (i / 6) as f64 + group as f64 / 10.0;
                    let descriptor = [group as f64 / 2.0; 2];
                    trace.push((x.to_vec(), loss, group));
                    (loss, descriptor)
                })
                .unwrap();
                assert_eq!(trace.len(), budget);
                let mut expected = (0..3)
                    .map(|group| {
                        (0..budget)
                            .filter(|&i| trace[i].2 == group)
                            .min_by(|&a, &b| trace[a].1.total_cmp(&trace[b].1))
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                expected.sort_by(|&a, &b| trace[a].1.total_cmp(&trace[b].1));
                assert_eq!(indices, expected);
                trace
            };
            assert_eq!(run(), run());
        }
    }

    #[test]
    fn narrow_descriptors_use_frozen_initial_bands_and_seed_points_are_scored_once() {
        let observations = [
            (4.0, 0.740),
            (5.0, 0.750),
            (6.0, 0.760),
            (3.0, 0.720),
            (1.0, 0.751),
            (1.0, 0.755),
            (2.0, 0.775),
        ];
        let seed = 63;
        let mut rng = Rng::new(seed);
        let expected_initial: Vec<_> = (0..3).map(|_| rng.uniform_vec(2)).collect();
        let mut calls = 0;
        let indices = illuminate(&[(0.0, 1.0); 2], 7, seed, |x| {
            if let Some(expected) = expected_initial.get(calls) {
                assert_eq!(x, expected);
            } else {
                assert!(!expected_initial.iter().any(|initial| initial == x));
            }
            let (loss, first) = observations[calls];
            calls += 1;
            (loss, [first, 0.44])
        })
        .unwrap();
        assert_eq!(calls, 7);
        // The middle cell keeps call 4 on the tie. Moving the calibration
        // boundary to include later descriptors would place call 5 above it.
        assert_eq!(indices, [4, 6, 3]);
    }

    #[test]
    fn band_calibration_handles_repeated_constant_and_missing_seed_descriptors() {
        let low = 1.0 / 6.0;
        let mid = 0.5;
        let high = 5.0 / 6.0;
        let triples = BehaviorAxis::fit(vec![0.75, 0.74, 0.74, 0.74, 0.76, 0.76]);
        assert_eq!(triples.cell_center(0.74), low);
        assert_eq!(triples.cell_center(0.75), mid);
        assert_eq!(triples.cell_center(0.76), high);
        let split = BehaviorAxis::fit(vec![0.74, 0.74, 0.76, 0.76]);
        assert_eq!(split.cell_center(0.74), low);
        assert_eq!(split.cell_center(0.76), high);
        let constant = BehaviorAxis::fit(vec![0.75; 3]);
        assert_eq!(constant.cell_center(0.74), low);
        assert_eq!(constant.cell_center(0.75), mid);
        assert_eq!(constant.cell_center(0.76), high);
        let empty = BehaviorAxis::fit(vec![]);
        assert_eq!(empty.cell_center(0.0), low);
        assert_eq!(empty.cell_center(0.5), mid);
        assert_eq!(empty.cell_center(1.0), high);
    }

    #[test]
    fn invalid_arguments_make_no_calls_and_invalid_results_spend_budget() {
        let never = |_: &[f64]| panic!("invalid arguments reached the objective");
        assert!(illuminate(&[], 7, 0, never).is_err());
        assert!(illuminate(&[(1.0, 0.0)], 7, 0, never).is_err());
        assert!(illuminate(&[(0.0, f64::INFINITY)], 7, 0, never).is_err());
        assert!(illuminate(&[(0.0, 1.0)], 6, 0, never).is_err());
        assert!(illuminate(&[(0.0, 1.0)], 32, 0, never).is_err());
        let mut calls = 0;
        let indices = illuminate(&[(0.0, 1.0)], 7, 0, |_| {
            calls += 1;
            match calls {
                1 => (50.0, [0.5, 0.5]),
                2 => (0.0, [f64::NAN, 0.5]),
                3 => (0.0, [1.5, 0.5]),
                _ => (f64::NEG_INFINITY, [0.5, 0.5]),
            }
        })
        .unwrap();
        assert_eq!(calls, 7);
        assert_eq!(indices, vec![0]);
    }

    fn trial(customers: usize, warm: bool) -> Trial {
        let mut demand = vec![1; customers + 1];
        demand[0] = 0;
        let coordinates = (0..=customers).map(|i| (i as f64, 0.0)).collect();
        let instance =
            Instance::from_euclidean(customers as i64, demand, coordinates, true, 1).unwrap();
        Trial {
            id: format!("{customers}/{warm}"),
            customers,
            fleet: 1,
            seed: 1,
            warm,
            instance: Arc::new(instance),
            prior: vec![(2..=customers as i64 + 1).collect()],
            prior_cost: 2 * customers as u64,
        }
    }

    fn candidate(policy: Policy, trials: &[Trial], costs: &[Option<u64>]) -> Candidate {
        let observations = costs
            .iter()
            .map(|&cost| Observation {
                cost,
                calls: 0,
                fallbacks: 0,
                error: cost.is_none().then(|| "miss".into()),
                routes: Vec::new(),
            })
            .collect::<Vec<_>>();
        let score = trials
            .iter()
            .zip(&observations)
            .map(|(trial, observation)| trial_loss(trial, observation))
            .sum::<f64>()
            / trials.len() as f64;
        Candidate {
            name: format!("{policy:?}"),
            policy,
            selection: Evaluation {
                score,
                observations,
                behavior: [0.0; 2],
            },
        }
    }

    #[test]
    fn assignment_uses_size_and_warm_start_and_unseen_contexts_use_fallback() {
        let selection = [
            trial(20, false),
            trial(40, false),
            trial(40, true),
            trial(41, false),
        ];
        let candidates = [
            candidate(
                Policy::Ddd,
                &selection,
                &[Some(40), Some(100), Some(90), Some(82)],
            ),
            candidate(
                Policy::Seed,
                &selection,
                &[Some(55), Some(80), Some(80), None],
            ),
        ];
        let fitted = fit(&candidates, &selection).unwrap();
        assert_eq!(&fitted.fallback, &Policy::Ddd);
        // The small cold winner has a higher raw total cost but a lower
        // mean normalized by the corresponding trial priors.
        assert_eq!(choose(&fitted, &selection[1]), &Policy::Ddd);
        assert_eq!(choose(&fitted, &selection[2]), &Policy::Seed);
        assert_eq!(choose(&fitted, &selection[3]), &Policy::Ddd);
        let unseen = trial(41, true);
        assert!(!fitted.contexts.contains_key(&context(&unseen)));
        assert_eq!(choose(&fitted, &unseen), &Policy::Ddd);
        let mut repeat_context = trial(30, true);
        repeat_context.seed = 9876;
        assert_eq!(choose(&fitted, &repeat_context), &Policy::Seed);
        assert!(fit(&candidates, &selection[..2]).is_err());
    }
}
