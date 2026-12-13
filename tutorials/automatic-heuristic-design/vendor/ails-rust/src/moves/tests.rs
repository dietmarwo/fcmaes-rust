use super::*;

fn fixture() -> (Instance, Solution) {
    let demand = vec![0, 7, 4, 3, 5, 6, 2, 1, 4];
    let distances = (0..demand.len())
        .map(|a| {
            (0..demand.len())
                .map(|b| match (a.min(b), a.max(b)) {
                    (lo, hi) if lo == hi => 0,
                    (lo, hi) => (1 + (lo * 19 + hi * 13 + lo * hi * 5) % 31) as u64,
                })
                .collect()
        })
        .collect();
    let size = demand.len();
    let i = Instance::from_matrix(10, demand, distances, 8).unwrap();
    let s = Solution::from_routes(
        size,
        vec![vec![1, 2, 3, 4], vec![5, 6, 7], vec![8], vec![]],
        &i,
    );
    (i, s)
}

fn anchors(s: &Solution, r: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(s.depot(r)).chain(s.routes[r].iter().copied())
}

fn check_movement(i: &Instance, s: &Solution, movement: Move) {
    let old_cost = full_cost(i, s);
    let old_excess = full_excess(i, s);
    let cost = movement.cost(s, i);
    let gain = movement.gain(s, i);
    let mut after = s.clone();
    assert_eq!(movement.apply(&mut after, i), cost);
    assert_eq!(full_cost(i, &after) - old_cost, cost, "{movement:?}");
    assert_eq!(old_excess - full_excess(i, &after), gain, "{movement:?}");
    assert_eq!(after.f, full_cost(i, &after), "{movement:?}");

    let mut seen: Vec<_> = after.routes.iter().flatten().copied().collect();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (1..i.demand.len()).collect::<Vec<_>>(),
        "{movement:?}"
    );
    for (r, customers) in after.routes.iter().enumerate() {
        let depot = after.depot(r);
        let mut previous = depot;
        let mut load = 0;
        for node in customers.iter().copied().chain(std::iter::once(depot)) {
            assert_eq!(after.next(previous), node, "{movement:?}");
            assert_eq!(after.prev(node), previous, "{movement:?}");
            assert_eq!(after.route_of(node), r, "{movement:?}");
            if node != depot {
                load += i.demand[node];
                assert_eq!(after.accumulated_demand(node), load, "{movement:?}");
            } else {
                assert_eq!(after.accumulated_demand(node), 0);
            }
            previous = node;
        }
        assert_eq!(after.load(r), load, "{movement:?}");
    }
}

fn full_cost(i: &Instance, s: &Solution) -> f64 {
    s.routes
        .iter()
        .map(|customers| {
            let from = std::iter::once(0).chain(customers.iter().copied());
            let to = customers.iter().copied().chain(std::iter::once(0));
            from.zip(to).map(|(a, b)| i.dist(a, b)).sum::<f64>()
        })
        .sum()
}

fn full_excess(i: &Instance, s: &Solution) -> i64 {
    s.routes
        .iter()
        .map(|customers| {
            let load: i64 = customers.iter().map(|&node| i.demand[node]).sum();
            (load - i.capacity).max(0)
        })
        .sum()
}

#[test]
fn inter_route_deltas_cover_depots_empty_routes_and_singletons() {
    let (i, s) = fixture();
    for ra in 0..s.routes.len() {
        for rb in 0..s.routes.len() {
            if ra == rb {
                continue;
            }
            for a in anchors(&s, ra) {
                for b in anchors(&s, rb) {
                    check_movement(&i, &s, Move::Cross { a, b });
                    check_movement(&i, &s, Move::CrossInverted { a, b });
                    if a != s.depot(ra) {
                        check_movement(&i, &s, Move::Shift { a, b });
                    }
                    if a == s.depot(ra) || b == s.depot(rb) {
                        continue;
                    }
                    check_movement(&i, &s, Move::Swap { a, b });
                    for prev_a in anchors(&s, rb).filter(|&node| node != b) {
                        for prev_b in anchors(&s, ra).filter(|&node| node != a) {
                            check_movement(
                                &i,
                                &s,
                                Move::SwapStar {
                                    a,
                                    b,
                                    prev_a,
                                    prev_b,
                                },
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn intra_route_deltas_cover_adjacent_nodes_and_segments_crossing_the_depot() {
    let (i, s) = fixture();
    for a in anchors(&s, 0) {
        for b in anchors(&s, 0).filter(|&b| b != a) {
            if s.next(b) != a {
                check_movement(&i, &s, Move::Shift { a, b });
            }
            check_movement(&i, &s, Move::Swap { a, b });
            check_movement(&i, &s, Move::TwoOpt { a, b });
        }
    }
}

#[test]
fn two_opt_preserves_node_flags_and_reverses_the_cyclic_segment() {
    let (i, mut s) = fixture();
    let depot = s.depot(0);
    s.modified.fill(false);
    s.node_modified.fill(false);
    Move::TwoOpt { a: 3, b: 1 }.apply(&mut s, &i);
    assert_eq!(s.routes[0], vec![4, 2, 3, 1]);
    assert!(s.modified[0]);
    assert!(!s.node_modified.iter().any(|&flag| flag));
    assert_eq!(s.next(depot), 4);
}
