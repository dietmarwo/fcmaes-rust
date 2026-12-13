//! Compare the same dispatch days before and after a single change of radius.
#![forbid(unsafe_code)]
use automatic_heuristic_design::{
    data::load,
    model::{DDD_DEFAULT, Policy},
    objective::evaluate,
};

fn main() -> Result<(), String> {
    let days = load("train", "quick")?;
    let mut wider = DDD_DEFAULT;
    wider[0] = 4.0; // 2^4 = 16 distance units per shell.
    for (name, policy) in [
        ("reference", Policy::Baseline),
        ("original DDD", Policy::Ddd),
        ("occupied DDD", Policy::try_tuned(&DDD_DEFAULT)?),
        ("wider DDD", Policy::try_tuned(&wider)?),
    ] {
        let result = evaluate(&policy, &days, 30);
        let calls: u64 = result.observations.iter().map(|o| o.calls).sum();
        let fallback: u64 = result.observations.iter().map(|o| o.fallbacks).sum();
        println!(
            "{name:16} score={:.6}  misses={}  fallbacks={fallback}/{calls}",
            result.score,
            result.misses()
        );
    }
    Ok(())
}
