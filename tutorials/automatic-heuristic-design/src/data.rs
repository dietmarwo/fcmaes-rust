//! Assemble stable trial schedules from the frozen synthetic dispatch inputs.
use crate::model::Trial;
use crate::validation::check_plan;
use ails_rust::instance::Instance;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

// Matches the archived dispatch executable's neighborhood limit.
const KNN_LIMIT: usize = 100;

#[derive(Clone, Copy, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum Tier {
    Smoke,
    Quick,
    Study,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Start {
    Cold,
    Warm,
}

#[derive(Deserialize)]
struct Bundle {
    partition: String,
    days: Vec<Day>,
    schedule: Vec<ScheduledTrial>,
}

#[derive(Deserialize)]
struct Day {
    id: String,
    customers: usize,
    fleet: usize,
    capacity: i64,
    depot: i64,
    prior_cost: u64,
    instance_sha256: String,
    prior_sha256: String,
    instance: String,
    prior: String,
}

#[derive(Deserialize)]
struct ScheduledTrial {
    case_id: String,
    seed: u64,
    start: Start,
    tier: Tier,
}

struct CheckedDay {
    instance: Arc<Instance>,
    prior: Vec<Vec<i64>>,
}

impl Day {
    fn check(&self) -> Result<CheckedDay, String> {
        for (kind, contents, expected) in [
            ("instance", &self.instance, &self.instance_sha256),
            ("prior", &self.prior, &self.prior_sha256),
        ] {
            if format!("{:x}", Sha256::digest(contents)) != *expected {
                return Err(format!("{kind} SHA-256 mismatch"));
            }
        }

        let instance =
            Instance::parse(&self.instance, true, KNN_LIMIT).map_err(|e| e.to_string())?;
        if instance.name != self.id
            || instance.size() - 1 != self.customers
            || instance.capacity != self.capacity
            || instance.external_id(0) != Some(self.depot)
            || !instance.has_integer_costs()
        {
            return Err("instance metadata or distance type mismatch".into());
        }

        let (prior, claimed_cost) = parse_prior(&self.prior)?;
        if claimed_cost == 0 || claimed_cost != self.prior_cost {
            return Err("repriced prior cost differs from bundle metadata or is zero".into());
        }
        check_plan(&instance, &prior, self.fleet, Some(claimed_cost))?;
        Ok(CheckedDay {
            instance: Arc::new(instance),
            prior,
        })
    }
}

/// AILS-ROUTES v1 lists consecutive vehicle numbers, external customer IDs and the cost.
fn parse_prior(text: &str) -> Result<(Vec<Vec<i64>>, u64), String> {
    let mut lines = text.lines();
    if lines.next() != Some("AILS-ROUTES 1 external-ids") {
        return Err("expected version 1 external-ID route header".into());
    }
    let mut routes = Vec::new();
    while let Some(line) = lines.next() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("route") => {
                let vehicle = words
                    .next()
                    .and_then(|word| word.parse::<usize>().ok())
                    .ok_or("invalid route label")?;
                if vehicle != routes.len() + 1 {
                    return Err("route labels must be consecutive".into());
                }
                routes.push(
                    words
                        .map(|word| {
                            word.parse()
                                .map_err(|_| format!("invalid customer ID {word}"))
                        })
                        .collect::<Result<_, _>>()?,
                );
            }
            Some("cost") => {
                let cost = words
                    .next()
                    .and_then(|word| word.parse().ok())
                    .ok_or("invalid prior cost")?;
                if words.next().is_some() || lines.next().is_some() {
                    return Err("unexpected data after prior cost".into());
                }
                return Ok((routes, cost));
            }
            _ => return Err(format!("invalid prior row {line}")),
        }
    }
    Err("missing prior cost".into())
}

/// Load a named partition in schedule order. Each trial ID names its day, start and seed.
pub fn load(split: &str, profile: &str) -> Result<Vec<Trial>, String> {
    let contents = match split {
        "train" => include_str!("../instances/train.json"),
        "selection" => include_str!("../instances/selection.json"),
        "test" => include_str!("../instances/test.json"),
        _ => return Err(format!("unknown split {split}")),
    };
    let tier = match profile {
        "smoke" => Tier::Smoke,
        "quick" => Tier::Quick,
        "study" => Tier::Study,
        _ => return Err(format!("unknown profile {profile}")),
    };
    let bundle: Bundle =
        serde_json::from_str(contents).map_err(|e| format!("{split} data: {e}"))?;
    if bundle.partition != split {
        return Err(format!("requested {split}, bundle is {}", bundle.partition));
    }
    let mut days = BTreeMap::new();
    let prefix = format!("{split}-");
    for day in &bundle.days {
        if !day.id.starts_with(&prefix) || days.insert(day.id.as_str(), day).is_some() {
            return Err(format!("invalid or repeated day ID {}", day.id));
        }
    }

    let mut ids = BTreeSet::new();
    let mut checked_days = BTreeMap::new();
    let mut trials = Vec::new();
    for row in bundle.schedule.iter().filter(|row| row.tier <= tier) {
        let day = days
            .get(row.case_id.as_str())
            .ok_or_else(|| format!("unknown day {} in {split} schedule", row.case_id))?;
        let checked = match checked_days.entry(day.id.as_str()) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(day.check().map_err(|e| format!("{}: {e}", day.id))?)
            }
        };
        let (start, warm) = match row.start {
            Start::Cold => ("cold", false),
            Start::Warm => ("warm", true),
        };
        let id = format!("{}-{start}-{}", day.id, row.seed);
        if !ids.insert(id.clone()) {
            return Err(format!("repeated trial ID {id}"));
        }
        trials.push(Trial {
            id,
            customers: day.customers,
            fleet: day.fleet,
            seed: row.seed,
            warm,
            instance: Arc::clone(&checked.instance),
            prior: checked.prior.clone(),
            prior_cost: day.prior_cost,
        });
    }
    if trials.is_empty() {
        return Err(format!("empty {split} schedule for {profile}"));
    }
    Ok(trials)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_profiles_preserve_order_and_cover_expected_contexts() {
        let mut partition_ids = BTreeSet::new();
        for (split, planned) in [
            ("train", [2, 8, 72]),
            ("selection", [2, 8, 120]),
            ("test", [2, 12, 24]),
        ] {
            let study = load(split, "study").unwrap();
            assert!(
                study
                    .iter()
                    .all(|trial| partition_ids.insert(trial.id.clone()))
            );

            let mut profile_ids = BTreeSet::new();
            for (profile, count) in ["smoke", "quick", "study"].into_iter().zip(planned) {
                let trials = load(split, profile).unwrap();
                assert_eq!(trials.len(), count);
                assert_eq!(trials.iter().filter(|trial| trial.warm).count(), count / 2);
                for size in match profile {
                    "smoke" => &[40][..],
                    "quick" => &[40, 80, 160],
                    _ => &[40, 80, 160, 320],
                } {
                    for warm in [false, true] {
                        assert!(
                            trials
                                .iter()
                                .any(|trial| trial.customers == *size && trial.warm == warm)
                        );
                    }
                }
                let ids: BTreeSet<_> = trials.iter().map(|trial| trial.id.clone()).collect();
                assert!(profile_ids.is_subset(&ids));
                assert_eq!(
                    trials.iter().map(|trial| &trial.id).collect::<Vec<_>>(),
                    study
                        .iter()
                        .filter(|trial| ids.contains(&trial.id))
                        .map(|trial| &trial.id)
                        .collect::<Vec<_>>()
                );
                profile_ids = ids;
            }
        }
        assert!(load("held-out", "study").is_err());
        assert!(load("test", "unknown").is_err());
    }
}
