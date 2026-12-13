use ails_rust::{
    checker::{Fleet, check_routes, exhaustive_optimum},
    dispatch::{DispatchConfig, DispatchStatus, solve_dispatch},
    engine::{Budget, EngineConfig},
    instance::Instance,
    selectors::Selector,
};

// Geometry and loads differ across cases. Enumerate orders and route cuts
// independently of the search and use the exact objective for qualification.
#[test]
fn all_static_policies_reach_enumerated_objectives_on_tiny_cases() {
    let fixtures = [
        (
            3,
            vec![0, 1, 1, 1, 1],
            vec![(0., 0.), (1., 0.), (2., 0.), (0., 2.), (0., 1.)],
            2,
        ),
        (
            5,
            vec![0, 2, 2, 1, 1, 1],
            vec![(0., 0.), (5., 1.), (4., 2.), (-3., 4.), (-4., 3.), (2., 0.)],
            2,
        ),
        (
            4,
            vec![0, 0, 2, 2, 1, 1],
            vec![(0., 0.), (1., 0.), (2., 0.), (3., 0.), (-2., 0.), (-3., 0.)],
            3,
        ),
    ];
    for (cap, demand, coordinates, k) in fixtures {
        let i = Instance::from_euclidean(cap, demand, coordinates, true, 100).unwrap();
        for fleet in [Fleet::AtMost(k), Fleet::Exactly(k)] {
            let optimum = exhaustive_optimum(&i, fleet).unwrap().unwrap().cost;
            for selector in [
                None,
                Some(Selector::Seed),
                Some(Selector::Pfd),
                Some(Selector::Ddd),
                Some(Selector::En),
            ] {
                let cfg = DispatchConfig {
                    engine: EngineConfig {
                        selector,
                        seed: 123,
                        budget: Budget::Iterations(40),
                        ..Default::default()
                    },
                    fleet,
                    max_restarts: 4,
                };
                let out = solve_dispatch(&i, &cfg, None, |inc| {
                    check_routes(&i, &inc.solution.routes, fleet, Some(inc.cost)).unwrap();
                })
                .unwrap();
                assert_eq!(out.status, DispatchStatus::Feasible);
                assert_eq!(out.best.unwrap().cost, optimum, "{selector:?}, {fleet:?}");
            }
        }
    }
}
