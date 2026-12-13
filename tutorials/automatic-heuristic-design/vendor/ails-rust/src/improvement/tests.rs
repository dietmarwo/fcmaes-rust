use super::{RepairOutcome, local_search, make_feasible, make_feasible_until};
use crate::checker::Fleet;
use crate::{instance::Instance, solution::Solution};

fn unit_distances(capacity: i64, customers: usize, demand: i64) -> Instance {
    let dimension = customers + 1;
    let mut demands = vec![demand; dimension];
    demands[0] = 0;
    let mut matrix = vec![vec![1; dimension]; dimension];
    for (node, row) in matrix.iter_mut().enumerate() {
        row[node] = 0;
    }
    Instance::from_matrix(capacity, demands, matrix, customers).unwrap()
}

fn solution(instance: &Instance, routes: Vec<Vec<usize>>) -> Solution {
    let mut solution = Solution::from_routes(instance.demand.len(), routes, instance);
    solution.node_modified.fill(true);
    solution
}

#[test]
fn repair_opens_slots_in_order_and_keeps_first_candidate_on_pair_ties() {
    let instance = unit_distances(10, 4, 6);
    let initial = solution(&instance, vec![vec![1, 2], vec![3, 4]]);
    let mut capped = initial.clone();
    assert!(!make_feasible(&mut capped, &instance, 4, 3, 0.001));
    assert_eq!(capped.routes, [vec![2], vec![3, 4], vec![1]]);

    let mut repaired = initial;
    assert!(make_feasible(&mut repaired, &instance, 4, 4, 0.001));
    assert_eq!(repaired.routes, [vec![2], vec![4], vec![1], vec![3]]);
    assert_eq!(repaired.f, 8.0);
}

#[test]
fn local_search_respects_dirty_nodes_epsilon_and_empty_route_removal() {
    let instance = unit_distances(10, 3, 1);
    let initial = solution(&instance, vec![vec![1], vec![2, 3]]);
    let mut clean = initial.clone();
    clean.node_modified.fill(false);
    local_search(&mut clean, &instance, 3, 0.001, true);
    assert_eq!(clean.routes, initial.routes);

    let mut at_threshold = initial.clone();
    local_search(&mut at_threshold, &instance, 3, 1.0, true);
    assert_eq!(at_threshold.routes, initial.routes);

    let mut improved = initial;
    local_search(&mut improved, &instance, 3, 0.001, true);
    assert_eq!(improved.routes, [vec![1, 2, 3]]);
    assert_eq!(improved.f, 4.0);
}

#[test]
fn repair_can_be_interrupted_after_an_applied_move() {
    let instance = unit_distances(10, 4, 6);
    let initial = solution(&instance, vec![vec![1, 2], vec![3, 4]]);
    // Trip the same stop hook an absolute deadline uses while scanning or applying repair moves.
    let mut partial = None;
    for stop_after in 1..200 {
        let mut candidate = initial.clone();
        let mut checks = 0;
        let report = make_feasible_until(
            &mut candidate,
            &instance,
            4,
            Fleet::AtMost(4),
            0.001,
            &mut || {
                checks += 1;
                checks >= stop_after
            },
        );
        if report.outcome == RepairOutcome::Interrupted && report.moves == 1 {
            partial = Some(candidate);
            break;
        }
    }
    let partial = partial.expect("deadline can expire between the two repair moves");
    assert!(
        partial
            .routes
            .iter()
            .enumerate()
            .any(|(route, _)| partial.load(route) > instance.capacity)
    );
    assert_eq!(initial.routes, [vec![1, 2], vec![3, 4]]);
}

#[test]
fn exact_repair_restores_empty_slots_without_erasing_donor_routes() {
    let instance = unit_distances(10, 4, 1);
    let mut candidate = solution(&instance, vec![vec![1, 2, 3], vec![4], Vec::new()]);
    let report = make_feasible_until(
        &mut candidate,
        &instance,
        4,
        Fleet::Exactly(3),
        0.001,
        &mut || false,
    );
    assert_eq!(report.outcome, RepairOutcome::Feasible);
    assert_eq!(report.moves, 1);
    assert!(candidate.routes.iter().all(|route| !route.is_empty()));
}
