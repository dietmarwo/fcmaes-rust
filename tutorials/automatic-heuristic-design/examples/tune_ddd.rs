//! A minimal outer optimization. For a fair comparison use the full runner.
#![forbid(unsafe_code)]
use automatic_heuristic_design::{
    data::load,
    model::{DDD_BOUNDS, DDD_DEFAULT, Policy},
    objective::evaluate,
    optimization::search,
};

fn main() -> Result<(), String> {
    let train = load("train", "quick")?;
    let method = std::env::args().nth(1).unwrap_or_else(|| "biteopt".into());
    let control = Policy::Tuned(DDD_DEFAULT);
    let initial = evaluate(&control, &train, 30);
    let mut best = (initial.score, control.clone());
    println!("initial training score {:.6}", best.0);

    // One callback runs all eight trials. Every proposal sees the same seeds.
    search(&method, &DDD_BOUNDS, 15, 42, |x| {
        let policy = Policy::tuned(x);
        let result = evaluate(&policy, &train, 30);
        if result.misses() == 0 && result.score < best.0 {
            println!("new training score {:.6} for {policy:?}", result.score);
            best = (result.score, policy);
        }
        result.score
    })?;

    // Check transfer on different days. The tutorial test split stays closed.
    let selection = load("selection", "quick")?;
    for (name, policy) in [("default", control), ("training winner", best.1)] {
        let result = evaluate(&policy, &selection, 30);
        println!(
            "{name:16} selection score {:.6}, {} misses",
            result.score,
            result.misses()
        );
    }
    Ok(())
}
