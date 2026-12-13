//! Frozen output from unmodified vrp-craft be55b6b, release CLI.
//! Input: train-n40-clustered-u91-s001-d3-unchanged.vrp, four exact routes,
//! 12 iterations and either seed 36001 cold or seed 36002 with its repriced prior.
#![forbid(unsafe_code)]
use automatic_heuristic_design::{data::load, model::Policy, objective::evaluate};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    method: Policy,
    seed: u64,
    routes: Vec<Vec<i64>>,
    cost: u64,
    calls: u64,
    fallbacks: u64,
}
#[test]
fn original_controls_reproduce_checked_routes_and_selector_counts() {
    let days = load("train", "study").unwrap();
    let cases: Vec<Reference> = serde_json::from_str(include_str!("reference.json")).unwrap();
    assert_eq!(cases.len(), 12);
    for case in cases {
        let day = days
            .iter()
            .find(|t| {
                t.seed == case.seed && t.id.contains("train-n40-clustered-u91-s001-d3-unchanged")
            })
            .unwrap();
        assert_eq!(day.warm, case.seed == 36002);
        let got = evaluate(&case.method, std::slice::from_ref(day), 12);
        let result = &got.observations[0];
        assert_eq!(result.error, None, "{:?}", case.method);
        assert_eq!(result.cost, Some(case.cost), "{:?}", case.method);
        assert_eq!(result.routes, case.routes, "{:?}", case.method);
        assert_eq!(
            (result.calls, result.fallbacks),
            (case.calls, case.fallbacks),
            "{:?}",
            case.method
        );
    }
}
