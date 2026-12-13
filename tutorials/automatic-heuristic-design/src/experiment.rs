//! Run training, selection, and held-out replay as separate stages.

use crate::data;
use crate::model::{
    Candidate, DDD_BOUNDS, DDD_DEFAULT, Evaluation, HYBRID_BOUNDS, HYBRID_DEFAULT, Policy,
    Portfolio, Trial,
};
use crate::objective::{evaluate, evaluate_many};
use crate::validation::check_plan;
use crate::{optimization, portfolio};
use rayon::ThreadPoolBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

const SCHEMA_VERSION: u32 = 1;
const FINALISTS_PER_TRACK: usize = 4;
const TRACKS: [&str; 8] = [
    "random",
    "biteopt",
    "de",
    "cma",
    "gp",
    "code",
    "hybrid",
    "map_elites",
];
const CONTROLS: [(&str, Policy); 8] = [
    ("baseline", Policy::Baseline),
    ("seed", Policy::Seed),
    ("pfd", Policy::Pfd),
    ("ddd", Policy::Ddd),
    ("en", Policy::En),
    ("designed", Policy::Designed),
    ("ddd_occupied", Policy::Tuned(DDD_DEFAULT)),
    ("code30", Policy::Code(30)),
];
const TRAINING_FILE: &str = "training.json";
const SELECTION_FILE: &str = "selection.json";
const FROZEN_FILE: &str = "frozen.json";
const TEST_FILE: &str = "test.json";
const SUMMARY_FILE: &str = "summary.csv";
const TIMINGS_FILE: &str = "timings.json";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Plan {
    profile: String,
    optimizer_seed: u64,
    iterations: u64,
    objective_budget_per_track: usize,
    max_finalists_per_track: usize,
}

impl Plan {
    fn new(profile: &str, optimizer_seed: u64) -> Result<Self, String> {
        let (objective_budget_per_track, iterations) = match profile {
            "smoke" => (8, 5),
            "quick" => (16, 30),
            "study" => (32, 120),
            _ => {
                return Err(format!(
                    "unknown profile {profile:?}; choose smoke, quick, or study"
                ));
            }
        };

        Ok(Self {
            profile: profile.to_owned(),
            optimizer_seed,
            iterations,
            objective_budget_per_track,
            max_finalists_per_track: FINALISTS_PER_TRACK,
        })
    }
}

/// A schedule entry binds a solve to its instance, exact fleet, solver seed and scored prior.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ScheduledTrial {
    id: String,
    instance_name: String,
    instance_sha256: String,
    prior_sha256: String,
    customers: usize,
    fleet: usize,
    seed: u64,
    warm: bool,
    prior_cost: u64,
}

#[derive(Serialize, Deserialize)]
struct TrainingReport {
    plan: Plan,
    trials: Vec<ScheduledTrial>,
    tracks: Vec<TrainingTrack>,
    objective_calls: usize,
    trial_solves: usize,
}

#[derive(Serialize, Deserialize)]
struct TrainingTrack {
    name: String,
    objective_calls: usize,
    trial_solves: usize,
    duplicate_phenotypes: usize,
    /// Zero-based indices into evaluations. Present for the MAP-Elites track.
    archive_indices: Option<Vec<usize>>,
    evaluations: Vec<TrainingAttempt>,
}

#[derive(Serialize, Deserialize)]
struct TrainingAttempt {
    /// Continuous optimizer coordinates before radius rounding.
    coordinates: Option<Vec<f64>>,
    policy: Policy,
    training: Evaluation,
}

#[derive(Serialize, Deserialize)]
struct SelectionReport {
    trials: Vec<ScheduledTrial>,
    controls: Vec<Candidate>,
    tracks: Vec<SelectionTrack>,
    objective_calls: usize,
    trial_solves: usize,
}

#[derive(Serialize, Deserialize)]
struct SelectionTrack {
    name: String,
    finalists: Vec<Finalist>,
}

#[derive(Serialize, Deserialize)]
struct Finalist {
    train_index: usize,
    candidate: Candidate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct NamedPolicy {
    name: String,
    policy: Policy,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Frozen {
    schema_version: u32,
    plan: Plan,
    training_sha256: String,
    selection_sha256: String,
    selected_single_source: String,
    fixed_policies: Vec<NamedPolicy>,
    portfolio: Portfolio,
}

#[derive(PartialEq, Serialize, Deserialize)]
struct TestReport {
    frozen_sha256: String,
    trials: Vec<ScheduledTrial>,
    results: Vec<TestResult>,
    objective_calls: usize,
    trial_solves: usize,
}

#[derive(PartialEq, Serialize, Deserialize)]
struct TestResult {
    name: String,
    applied_policies: Vec<Policy>,
    evaluation: Evaluation,
    paired_change_pct: Vec<Option<f64>>,
    paired: Paired,
}

#[derive(PartialEq, Serialize, Deserialize)]
struct Paired {
    matched: usize,
    wins: usize,
    ties: usize,
    losses: usize,
    mean_change_pct: Option<f64>,
    median_change_pct: Option<f64>,
    sample_sd_pct: Option<f64>,
}

#[derive(Serialize)]
struct Timings {
    threads: usize,
    training: Vec<TrackTiming>,
    selection_seconds: f64,
    test_seconds: f64,
}

#[derive(Serialize)]
struct TrackTiming {
    name: String,
    seconds: f64,
}

pub fn run(profile: &str, seed: u64, threads: usize, out: &Path) -> Result<(), String> {
    let plan = Plan::new(profile, seed)?;
    let pool = make_pool(threads)?;
    prepare_output_directory(out)?;

    pool.install(|| {
        let train = data::load("train", profile)?;
        let selection = data::load("selection", profile)?;
        let train_schedule = describe_trials(&train)?;
        let selection_schedule = describe_trials(&selection)?;
        require_disjoint("train", &train_schedule, "selection", &selection_schedule)?;

        let (training_report, train_timings) = train_tracks(&plan, &train, train_schedule)?;
        let training_sha256 = save_json(out, TRAINING_FILE, &training_report)?;

        eprintln!("Selecting on {} trials", selection.len());
        let start = Instant::now();
        let selection_report =
            select_finalists(&plan, &training_report, &selection, selection_schedule)?;
        let selection_seconds = start.elapsed().as_secs_f64();
        let selection_sha256 = save_json(out, SELECTION_FILE, &selection_report)?;
        let frozen = freeze(
            &plan,
            training_sha256,
            selection_sha256,
            &selection_report,
            &selection,
        )?;
        // Persist choices before opening the test split.
        let frozen_sha256 = save_json(out, FROZEN_FILE, &frozen)?;

        let test = data::load("test", profile)?;
        let test_schedule = describe_trials(&test)?;
        require_disjoint("train", &training_report.trials, "test", &test_schedule)?;
        require_disjoint(
            "selection",
            &selection_report.trials,
            "test",
            &test_schedule,
        )?;
        eprintln!("Testing frozen policies on {} trials", test.len());
        let start = Instant::now();
        let test_report = test_frozen(&frozen, frozen_sha256, &test, test_schedule);
        let test_seconds = start.elapsed().as_secs_f64();
        save_json(out, TEST_FILE, &test_report)?;
        save_new(out, SUMMARY_FILE, summary_csv(&test_report).as_bytes())?;
        save_json(
            out,
            TIMINGS_FILE,
            &Timings {
                threads,
                training: train_timings,
                selection_seconds,
                test_seconds,
            },
        )?;

        println!(
            "Saved {} train, {} selection and {} test block evaluations to {}",
            training_report.objective_calls,
            selection_report.objective_calls,
            test_report.objective_calls,
            out.display(),
        );
        println!(
            "Single policy selected from {}",
            frozen.selected_single_source
        );
        Ok(())
    })
}

pub fn verify(out: &Path, threads: usize) -> Result<(), String> {
    let (frozen, frozen_sha256): (Frozen, _) = read_json(out, FROZEN_FILE)?;
    let plan = &frozen.plan;
    if frozen.schema_version != SCHEMA_VERSION
        || *plan != Plan::new(&plan.profile, plan.optimizer_seed)?
    {
        return Err("unrecognized frozen experiment plan".into());
    }
    let (training, training_sha256): (TrainingReport, _) = read_json(out, TRAINING_FILE)?;
    let (selection, selection_sha256): (SelectionReport, _) = read_json(out, SELECTION_FILE)?;
    if training_sha256 != frozen.training_sha256 || selection_sha256 != frozen.selection_sha256 {
        return Err("training or selection ledger differs from the frozen record".into());
    }

    let train_trials = data::load("train", &plan.profile)?;
    if training.plan != *plan || training.trials != describe_trials(&train_trials)? {
        return Err("training plan or schedule differs from the saved schedule".into());
    }
    let selection_trials = data::load("selection", &plan.profile)?;
    if selection.trials != describe_trials(&selection_trials)? {
        return Err("selection schedule differs from the saved schedule".into());
    }
    require_disjoint("train", &training.trials, "selection", &selection.trials)?;
    let rebuilt = freeze(
        plan,
        training_sha256,
        selection_sha256,
        &selection,
        &selection_trials,
    )?;
    if frozen != rebuilt {
        return Err("recorded policies differ from the selection result".into());
    }
    let (saved, _): (TestReport, _) = read_json(out, TEST_FILE)?;
    let test = data::load("test", &plan.profile)?;
    let test_schedule = describe_trials(&test)?;
    require_disjoint("train", &training.trials, "test", &test_schedule)?;
    require_disjoint("selection", &selection.trials, "test", &test_schedule)?;
    if saved.frozen_sha256 != frozen_sha256 || saved.trials != test_schedule {
        return Err(
            "saved test report refers to a different frozen policy or trial schedule".into(),
        );
    }

    check_saved_plans(&saved.results, &test)?;
    let pool = make_pool(threads)?;
    let replayed = pool.install(|| test_frozen(&frozen, frozen_sha256, &test, test_schedule));
    if replayed != saved {
        if let Some((actual, expected)) = replayed
            .results
            .iter()
            .zip(&saved.results)
            .find(|(actual, expected)| actual != expected)
        {
            return Err(format!(
                "replay differs for policy {} (saved label {})",
                actual.name, expected.name
            ));
        }
        return Err("replay accounting differs from the saved test report".into());
    }
    if summary_csv(&replayed).as_bytes() != read_bytes(out, SUMMARY_FILE)? {
        return Err("summary.csv differs from the replayed results".into());
    }
    println!(
        "Verified {} policy evaluations and {} trial solves against {}",
        replayed.objective_calls,
        replayed.trial_solves,
        out.display(),
    );
    Ok(())
}

fn train_tracks(
    plan: &Plan,
    trials: &[Trial],
    schedule: Vec<ScheduledTrial>,
) -> Result<(TrainingReport, Vec<TrackTiming>), String> {
    let mut tracks = Vec::new();
    let mut timings = Vec::new();
    for method in TRACKS {
        eprintln!(
            "Training {method} with {} evaluations on {} trials",
            plan.objective_budget_per_track,
            trials.len()
        );
        let start = Instant::now();
        tracks.push(train_track(method, plan, trials)?);
        timings.push(TrackTiming {
            name: method.to_owned(),
            seconds: start.elapsed().as_secs_f64(),
        });
    }
    let objective_calls = tracks.iter().map(|track| track.objective_calls).sum();
    Ok((
        TrainingReport {
            plan: plan.clone(),
            trials: schedule,
            tracks,
            objective_calls,
            trial_solves: objective_calls * trials.len(),
        },
        timings,
    ))
}

fn train_track(method: &str, plan: &Plan, trials: &[Trial]) -> Result<TrainingTrack, String> {
    let mut evaluations = Vec::new();
    let mut record = |policy: Policy, coordinates: Option<&[f64]>| {
        let training = without_routes(evaluate(&policy, trials, plan.iterations));
        let result = (training.score, training.descriptor());
        evaluations.push(TrainingAttempt {
            coordinates: coordinates.map(<[f64]>::to_vec),
            policy,
            training,
        });
        result
    };
    let budget = plan.objective_budget_per_track - 1;
    let seed = plan.optimizer_seed;

    let archive_indices = match method {
        "code" => {
            record(Policy::Designed, None);
            for index in 1..=budget {
                record(Policy::Code(index), None);
            }
            None
        }
        "hybrid" => {
            record(Policy::Hybrid(HYBRID_DEFAULT), Some(&HYBRID_DEFAULT));
            optimization::search("biteopt", &HYBRID_BOUNDS, budget, seed, |x| {
                let weights = x.try_into().expect("BiteOpt emits four hybrid weights");
                record(Policy::Hybrid(weights), Some(x)).0
            })?;
            None
        }
        "map_elites" => {
            record(Policy::Tuned(DDD_DEFAULT), Some(&DDD_DEFAULT));
            let indices = portfolio::illuminate(&DDD_BOUNDS, budget, seed, |x| {
                record(Policy::tuned(x), Some(x))
            })?;
            // The archive sees the post-bootstrap samples. Translate its indices to ledger indices.
            Some(indices.into_iter().map(|index| index + 1).collect())
        }
        _ => {
            record(Policy::Tuned(DDD_DEFAULT), Some(&DDD_DEFAULT));
            optimization::search(method, &DDD_BOUNDS, budget, seed, |x| {
                record(Policy::tuned(x), Some(x)).0
            })?;
            None
        }
    };
    if evaluations.len() != plan.objective_budget_per_track {
        return Err(format!(
            "{method} evaluated {} candidates with a budget of {}",
            evaluations.len(),
            plan.objective_budget_per_track
        ));
    }
    let duplicate_phenotypes = evaluations
        .iter()
        .enumerate()
        .filter(|(index, attempt)| {
            evaluations[..*index]
                .iter()
                .any(|earlier| earlier.policy == attempt.policy)
        })
        .count();
    Ok(TrainingTrack {
        name: method.to_owned(),
        objective_calls: evaluations.len(),
        trial_solves: evaluations.len() * trials.len(),
        duplicate_phenotypes,
        archive_indices,
        evaluations,
    })
}

fn select_finalists(
    plan: &Plan,
    training: &TrainingReport,
    selection: &[Trial],
    schedule: Vec<ScheduledTrial>,
) -> Result<SelectionReport, String> {
    let assess = |name, policy: Policy| Candidate {
        name,
        selection: without_routes(evaluate(&policy, selection, plan.iterations)),
        policy,
    };
    let controls = CONTROLS
        .into_iter()
        .map(|(name, policy)| assess(name.to_owned(), policy))
        .collect::<Vec<_>>();
    let mut tracks = Vec::new();
    for track in &training.tracks {
        let finalists = ranked_train_indices(track, plan.max_finalists_per_track)?
            .into_iter()
            .map(|train_index| Finalist {
                train_index,
                candidate: assess(
                    format!("{}-{train_index}", track.name),
                    track.evaluations[train_index].policy.clone(),
                ),
            })
            .collect();
        tracks.push(SelectionTrack {
            name: track.name.clone(),
            finalists,
        });
    }
    let objective_calls = controls.len()
        + tracks
            .iter()
            .map(|track| track.finalists.len())
            .sum::<usize>();
    Ok(SelectionReport {
        trials: schedule,
        controls,
        tracks,
        objective_calls,
        trial_solves: objective_calls * selection.len(),
    })
}

fn ranked_train_indices(track: &TrainingTrack, max_finalists: usize) -> Result<Vec<usize>, String> {
    let mut indices = match &track.archive_indices {
        Some(indices) => indices.clone(),
        None => (0..track.evaluations.len()).collect(),
    };
    if indices
        .iter()
        .any(|&index| index >= track.evaluations.len())
    {
        return Err(format!("{} returned an invalid archive index", track.name));
    }
    indices.sort_by(|&a, &b| {
        compare_scores(
            &track.evaluations[a].training,
            &track.evaluations[b].training,
        )
        .then(a.cmp(&b))
    });
    let mut finalists: Vec<usize> = Vec::new();
    for index in indices {
        let policy = &track.evaluations[index].policy;
        if finalists
            .iter()
            .all(|&other| policy != &track.evaluations[other].policy)
        {
            finalists.push(index);
            if finalists.len() == max_finalists {
                break;
            }
        }
    }
    if finalists.is_empty() {
        return Err(format!("{} has no training finalists", track.name));
    }
    Ok(finalists)
}

fn freeze(
    plan: &Plan,
    training_sha256: String,
    selection_sha256: String,
    report: &SelectionReport,
    selection: &[Trial],
) -> Result<Frozen, String> {
    if report
        .controls
        .first()
        .is_none_or(|control| control.name != "baseline" || control.policy != Policy::Baseline)
    {
        return Err("selection ledger is missing the baseline control".into());
    }
    let mut winners = report
        .controls
        .iter()
        .map(|control| (control.name.as_str(), control))
        .collect::<Vec<_>>();
    for track in &report.tracks {
        let winner = track
            .finalists
            .iter()
            .map(|finalist| &finalist.candidate)
            .min_by(|a, b| compare_scores(&a.selection, &b.selection))
            .ok_or_else(|| format!("{} has no selection finalists", track.name))?;
        winners.push((track.name.as_str(), winner));
    }
    let (source, best) = winners
        .iter()
        .min_by(|(_, a), (_, b)| compare_scores(&a.selection, &b.selection))
        .expect("baseline checked above");
    let mut fixed_policies: Vec<_> = winners
        .iter()
        .map(|(name, candidate)| NamedPolicy {
            name: (*name).to_owned(),
            policy: candidate.policy.clone(),
        })
        .collect();
    fixed_policies.push(NamedPolicy {
        name: "selected_single".to_owned(),
        policy: best.policy.clone(),
    });

    let map_candidates: Vec<_> = report
        .tracks
        .iter()
        .find(|track| track.name == "map_elites")
        .ok_or_else(|| "missing MAP-Elites track".to_owned())?
        .finalists
        .iter()
        .map(|finalist| finalist.candidate.clone())
        .collect();
    Ok(Frozen {
        schema_version: SCHEMA_VERSION,
        plan: plan.clone(),
        training_sha256,
        selection_sha256,
        selected_single_source: (*source).to_owned(),
        fixed_policies,
        portfolio: portfolio::fit(&map_candidates, selection)?,
    })
}

fn test_frozen(
    frozen: &Frozen,
    frozen_sha256: String,
    trials: &[Trial],
    schedule: Vec<ScheduledTrial>,
) -> TestReport {
    let iterations = frozen.plan.iterations;
    let baseline = evaluate(&Policy::Baseline, trials, iterations);
    let mut results = Vec::new();
    // The baseline is always first. Reuse its observed plans for all paired comparisons.
    results.push(paired_result(
        "baseline",
        vec![Policy::Baseline; trials.len()],
        baseline.clone(),
        &baseline,
    ));
    for fixed in &frozen.fixed_policies[1..] {
        let evaluation = evaluate(&fixed.policy, trials, iterations);
        results.push(paired_result(
            &fixed.name,
            vec![fixed.policy.clone(); trials.len()],
            evaluation,
            &baseline,
        ));
    }
    let applied = trials
        .iter()
        .map(|trial| portfolio::choose(&frozen.portfolio, trial).clone())
        .collect::<Vec<_>>();
    let evaluated = evaluate_many(&applied, trials, iterations);
    results.push(paired_result(
        "map_portfolio",
        applied,
        evaluated,
        &baseline,
    ));
    TestReport {
        frozen_sha256,
        trials: schedule,
        objective_calls: results.len(),
        trial_solves: results.len() * trials.len(),
        results,
    }
}

fn check_saved_plans(results: &[TestResult], trials: &[Trial]) -> Result<(), String> {
    for result in results {
        if result.evaluation.observations.len() != trials.len() {
            return Err(format!(
                "wrong observation count for saved policy {}",
                result.name
            ));
        }
        for (observation, trial) in result.evaluation.observations.iter().zip(trials) {
            if let Some(cost) = observation.cost {
                check_plan(
                    &trial.instance,
                    &observation.routes,
                    trial.fleet,
                    Some(cost),
                )
                .map_err(|error| {
                    format!(
                        "invalid saved plan for {} on {}: {error}",
                        result.name, trial.id
                    )
                })?;
            }
        }
    }
    Ok(())
}

fn paired_result(
    name: &str,
    applied_policies: Vec<Policy>,
    evaluation: Evaluation,
    baseline: &Evaluation,
) -> TestResult {
    let mut wins = 0;
    let mut ties = 0;
    let mut losses = 0;
    let paired_change_pct: Vec<_> = evaluation
        .observations
        .iter()
        .zip(&baseline.observations)
        .map(|(candidate, reference)| {
            // A percentage change requires a nonzero checked reference cost.
            let (candidate, reference) = (candidate.cost?, reference.cost.filter(|&c| c > 0)?);
            match candidate.cmp(&reference) {
                std::cmp::Ordering::Less => wins += 1,
                std::cmp::Ordering::Equal => ties += 1,
                std::cmp::Ordering::Greater => losses += 1,
            }
            Some(100.0 * (candidate as f64 / reference as f64 - 1.0))
        })
        .collect();
    let mut changes: Vec<_> = paired_change_pct.iter().flatten().copied().collect();
    changes.sort_by(f64::total_cmp);
    let matched = changes.len();
    let mean_change_pct = (matched > 0).then(|| changes.iter().sum::<f64>() / matched as f64);
    let median_change_pct = (matched > 0).then(|| {
        let middle = matched / 2;
        if matched.is_multiple_of(2) {
            (changes[middle - 1] + changes[middle]) / 2.0
        } else {
            changes[middle]
        }
    });
    let sample_sd_pct = (matched > 1).then(|| {
        let mean = mean_change_pct.expect("at least two paired changes");
        let sum_squared = changes
            .iter()
            .map(|change| (change - mean).powi(2))
            .sum::<f64>();
        (sum_squared / (matched - 1) as f64).sqrt()
    });
    TestResult {
        name: name.to_owned(),
        applied_policies,
        evaluation,
        paired_change_pct,
        paired: Paired {
            matched,
            wins,
            ties,
            losses,
            mean_change_pct,
            median_change_pct,
            sample_sd_pct,
        },
    }
}

fn compare_scores(a: &Evaluation, b: &Evaluation) -> std::cmp::Ordering {
    a.misses()
        .cmp(&b.misses())
        .then_with(|| a.score.total_cmp(&b.score))
}

fn without_routes(mut evaluation: Evaluation) -> Evaluation {
    for observation in &mut evaluation.observations {
        observation.routes.clear();
    }
    evaluation
}

fn describe_trials(trials: &[Trial]) -> Result<Vec<ScheduledTrial>, String> {
    if trials.is_empty() {
        return Err("each experiment split must contain at least one trial".into());
    }
    let mut ids = BTreeSet::new();
    trials
        .iter()
        .map(|trial| {
            if !ids.insert(&trial.id) {
                return Err(format!("duplicate trial ID {}", trial.id));
            }
            let instance = &trial.instance;
            let mut hash = Sha256::new();
            hash.update((instance.size() as u64).to_le_bytes());
            hash.update(instance.capacity.to_le_bytes());
            for i in 0..instance.size() {
                let external = instance.external_id(i).ok_or("missing external node ID")?;
                hash.update(external.to_le_bytes());
                hash.update(instance.demand[i].to_le_bytes());
                for j in 0..instance.size() {
                    let distance = instance
                        .integer_dist(i, j)
                        .ok_or("trial instances must have integer distances")?;
                    hash.update(distance.to_le_bytes());
                }
            }
            Ok(ScheduledTrial {
                id: trial.id.clone(),
                instance_name: instance.name.clone(),
                instance_sha256: format!("{:x}", hash.finalize()),
                prior_sha256: sha256(&serde_json::to_vec(&trial.prior).map_err(|e| e.to_string())?),
                customers: trial.customers,
                fleet: trial.fleet,
                seed: trial.seed,
                warm: trial.warm,
                prior_cost: trial.prior_cost,
            })
        })
        .collect()
}

fn require_disjoint(
    left_name: &str,
    left: &[ScheduledTrial],
    right_name: &str,
    right: &[ScheduledTrial],
) -> Result<(), String> {
    let instances: BTreeSet<_> = left.iter().map(|trial| &trial.instance_sha256).collect();
    let ids: BTreeSet<_> = left.iter().map(|trial| &trial.id).collect();
    if let Some(shared) = right
        .iter()
        .find(|trial| instances.contains(&trial.instance_sha256) || ids.contains(&trial.id))
    {
        return Err(format!(
            "trial {} overlaps {left_name} and {right_name}",
            shared.id
        ));
    }
    Ok(())
}

fn make_pool(threads: usize) -> Result<rayon::ThreadPool, String> {
    if threads == 0 {
        return Err("thread count must be at least one".to_owned());
    }
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|error| error.to_string())
}

fn prepare_output_directory(out: &Path) -> Result<(), String> {
    fs::create_dir_all(out).map_err(|error| format!("{}: {error}", out.display()))?;
    let mut entries = fs::read_dir(out).map_err(|error| format!("{}: {error}", out.display()))?;
    if entries.next().is_some() {
        return Err(format!("output directory {} must be empty", out.display()));
    }
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn save_json(out: &Path, filename: &str, report: &impl Serialize) -> Result<String, String> {
    let mut json =
        serde_json::to_vec_pretty(report).map_err(|error| format!("{filename}: {error}"))?;
    json.push(b'\n');
    save_new(out, filename, &json)?;
    Ok(sha256(&json))
}

fn save_new(out: &Path, filename: &str, bytes: &[u8]) -> Result<(), String> {
    let path = out.join(filename);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .and_then(|mut file| file.write_all(bytes))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn read_json<T: for<'a> Deserialize<'a>>(
    out: &Path,
    filename: &str,
) -> Result<(T, String), String> {
    let bytes = read_bytes(out, filename)?;
    let report = serde_json::from_slice(&bytes).map_err(|error| format!("{filename}: {error}"))?;
    Ok((report, sha256(&bytes)))
}

fn read_bytes(out: &Path, filename: &str) -> Result<Vec<u8>, String> {
    let path = out.join(filename);
    fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
}

fn summary_csv(report: &TestReport) -> String {
    let mut csv = String::from(
        "policy,score,misses,selector_calls,fallbacks,matched,wins,ties,losses,mean_change_pct,median_change_pct,sample_sd_pct\n",
    );
    for result in &report.results {
        let calls: u64 = result.evaluation.observations.iter().map(|o| o.calls).sum();
        let fallbacks: u64 = result
            .evaluation
            .observations
            .iter()
            .map(|o| o.fallbacks)
            .sum();
        let paired = &result.paired;
        let number = |value: Option<f64>| value.map(|v| format!("{v:.6}")).unwrap_or_default();
        writeln!(
            csv,
            "{},{:.6},{},{calls},{fallbacks},{},{},{},{},{},{},{}",
            result.name,
            result.evaluation.score,
            result.evaluation.misses(),
            paired.matched,
            paired.wins,
            paired.ties,
            paired.losses,
            number(paired.mean_change_pct),
            number(paired.median_change_pct),
            number(paired.sample_sd_pct),
        )
        .expect("writing to a string cannot fail");
    }
    csv
}
