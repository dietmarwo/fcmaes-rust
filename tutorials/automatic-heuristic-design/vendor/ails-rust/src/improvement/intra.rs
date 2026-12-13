use crate::{instance::Instance, moves::Move, solution::Solution};

/// Best improvement in Java's depot-first, node, neighbor, move order.
pub fn intra_search(
    solution: &mut Solution,
    instance: &Instance,
    route: usize,
    limit_adj: usize,
) -> f64 {
    let previous_cost = solution.route_cost(route);
    intra_search_until(solution, instance, route, limit_adj, &mut || false, &mut 0);
    solution.route_cost(route) - previous_cost
}

pub(super) fn intra_search_until(
    solution: &mut Solution,
    instance: &Instance,
    route: usize,
    limit_adj: usize,
    stop: &mut dyn FnMut() -> bool,
    moves: &mut u64,
) -> bool {
    let depot = solution.depot(route);
    loop {
        let mut best = None;
        let mut best_cost = 0.0;
        let mut consider = |movement: Move| {
            let cost = movement.cost(solution, instance);
            if cost < best_cost {
                best = Some(movement);
                best_cost = cost;
            }
        };

        let mut a = depot;
        loop {
            if stop() {
                return false;
            }
            if solution.node_modified[a] {
                for &neighbor in instance.knn[solution.id(a)].iter().take(limit_adj) {
                    let b = if neighbor == 0 { depot } else { neighbor };
                    if a == b || solution.route_of(b) != route {
                        continue;
                    }
                    if solution.next(a) != b {
                        consider(Move::TwoOpt { a, b });
                    }
                    if solution.routes[route].len() > 1 && solution.next(b) != a {
                        consider(Move::Shift { a, b });
                        if solution.next(a) != b {
                            consider(Move::Shift { a: b, b: a });
                        }
                        consider(Move::Swap { a, b });
                    }
                }
            }
            a = solution.next(a);
            if a == depot {
                break;
            }
        }

        let Some(movement) = best else {
            return true;
        };
        movement.apply(solution, instance);
        *moves += 1;
    }
}
