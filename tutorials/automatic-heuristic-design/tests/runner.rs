#![forbid(unsafe_code)]

use automatic_heuristic_design::experiment;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempOutput(PathBuf);

impl TempOutput {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self(
            std::env::temp_dir().join(format!("routing-experiment-{}-{stamp}", std::process::id())),
        )
    }
}

impl Drop for TempOutput {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_json(out: &Path, filename: &str) -> Value {
    serde_json::from_slice(&fs::read(out.join(filename)).unwrap()).unwrap()
}

#[test]
fn smoke_charges_each_bootstrap_and_replays_held_out_routes() {
    let output = TempOutput::new();
    let out = &output.0;
    experiment::run("smoke", 42, 1, out).unwrap();

    let training = read_json(out, "training.json");
    assert_eq!(training["plan"]["objective_budget_per_track"], 8);
    assert_eq!(training["plan"]["optimizer_seed"], 42);
    assert_eq!(training["objective_calls"], 64);
    for track in training["tracks"].as_array().unwrap() {
        let expected = match track["name"].as_str().unwrap() {
            "code" => serde_json::json!("designed"),
            "hybrid" => serde_json::json!({"hybrid": [1.0, 0.9, 0.12, 0.06]}),
            _ => serde_json::json!({"tuned": [0.0, 0.9, 1.0, 1.0, 1.0]}),
        };
        assert_eq!(track["objective_calls"], 8);
        assert_eq!(track["evaluations"].as_array().unwrap().len(), 8);
        assert_eq!(track["evaluations"][0]["policy"], expected);
    }
    let selection = read_json(out, "selection.json");
    for track in selection["tracks"].as_array().unwrap() {
        let finalists = track["finalists"].as_array().unwrap();
        assert!((1..=4).contains(&finalists.len()));
        for (index, finalist) in finalists.iter().enumerate() {
            assert!(
                finalists[..index].iter().all(
                    |earlier| earlier["candidate"]["policy"] != finalist["candidate"]["policy"]
                )
            );
        }
    }

    assert!(
        experiment::run("smoke", 42, 1, out)
            .unwrap_err()
            .contains("must be empty")
    );
    experiment::verify(out, 2).unwrap();

    let mut test = read_json(out, "test.json");
    let observation = &mut test["results"][0]["evaluation"]["observations"][0];
    assert!(
        observation["cost"].is_u64(),
        "smoke baseline should produce a checked plan"
    );
    observation["routes"] = serde_json::json!([]);
    fs::write(out.join("test.json"), serde_json::to_vec(&test).unwrap()).unwrap();
    assert!(
        experiment::verify(out, 2)
            .unwrap_err()
            .contains("invalid saved plan for baseline")
    );
}
