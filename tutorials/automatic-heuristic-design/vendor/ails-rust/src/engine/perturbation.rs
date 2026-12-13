use crate::{instance::Instance, solution::Solution};

use super::selector::SelectorRun;
use super::trace::Trace;
use super::{JavaRandom, draw, insertion_delta};

#[derive(Clone, Copy)]
pub(super) enum Operator {
    Sequential,
    Concentric,
}

impl Operator {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        self,
        solution: &mut Solution,
        instance: &Instance,
        rng: &mut JavaRandom,
        omega: f64,
        varphi: usize,
        trace: &mut Trace<'_>,
        selector: Option<&mut SelectorRun>,
        stop: &mut dyn FnMut() -> bool,
    ) -> bool {
        solution.modified.fill(false);
        solution.node_modified.fill(false);
        let (insertion_site, shuffle_a, shuffle_b) = match self {
            Self::Sequential => (
                "sequential.insertion",
                "sequential.shuffle_a",
                "sequential.shuffle_b",
            ),
            Self::Concentric => (
                "concentric.insertion",
                "concentric.shuffle_a",
                "concentric.shuffle_b",
            ),
        };
        let insertion = draw(rng, 2, insertion_site, trace);
        let limit = if insertion == 0 { 1 } else { varphi };
        let mut candidates = if let Some(selector) = selector {
            let Some(candidates) = selector.select(instance, solution, omega as usize, trace, stop)
            else {
                return false;
            };
            for &node in &candidates {
                if stop() {
                    return false;
                }
                solution.remove(node, instance);
            }
            candidates
        } else {
            let Some(candidates) = self.remove(solution, instance, rng, omega, trace, stop) else {
                return false;
            };
            candidates
        };
        trace.selection("removed", &candidates);
        for _ in 0..candidates.len() {
            if stop() {
                return false;
            }
            let a = draw(rng, candidates.len(), shuffle_a, trace);
            let b = draw(rng, candidates.len(), shuffle_b, trace);
            candidates.swap(a, b);
        }
        trace.selection("ordered", &candidates);
        for node in candidates {
            if stop() {
                return false;
            }
            let predecessor = reinsertion_predecessor(solution, instance, node, limit);
            solution.insert_after(node, predecessor, instance);
        }
        true
    }

    fn remove(
        self,
        solution: &mut Solution,
        instance: &Instance,
        rng: &mut JavaRandom,
        omega: f64,
        trace: &mut Trace<'_>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Option<Vec<usize>> {
        let size = instance.size() - 1;
        let mut candidates = Vec::new();
        match self {
            Self::Sequential => {
                let quota = omega as usize;
                while candidates.len() < quota {
                    if stop() {
                        return None;
                    }
                    let mut anchor = 1 + draw(rng, size, "sequential.anchor", trace);
                    while solution.route_of(anchor) == usize::MAX {
                        if stop() {
                            return None;
                        }
                        anchor = 1 + draw(rng, size, "sequential.retry", trace);
                    }
                    // Removal advances by changing the anchor's successor after each unlink.
                    while candidates.len() < quota {
                        if stop() {
                            return None;
                        }
                        let mut node = solution.next(anchor);
                        if solution.id(node) == 0 {
                            node = solution.next(node);
                        }
                        candidates.push(node);
                        solution.remove(node, instance);
                        if node == anchor {
                            break;
                        }
                    }
                }
            }
            Self::Concentric => {
                let anchor = 1 + draw(rng, size, "concentric.anchor", trace);
                // Java compares the KNN rank against the fractional omega.
                for &node in instance.knn[anchor].iter().take(omega.ceil() as usize) {
                    if stop() {
                        return None;
                    }
                    if node != 0 {
                        candidates.push(node);
                        solution.remove(node, instance);
                    }
                }
            }
        }
        Some(candidates)
    }
}

fn reinsertion_predecessor(
    solution: &Solution,
    instance: &Instance,
    node: usize,
    limit: usize,
) -> usize {
    let mut best = (f64::MAX, None);
    let consider = |best: &mut (f64, Option<usize>), after| {
        let cost = insertion_delta(solution, instance, node, after);
        if cost < best.0 {
            *best = (cost, Some(after));
        }
    };
    let mut count = 0;
    for &neighbor in &instance.knn[node] {
        if count == limit {
            break;
        }
        if neighbor == 0 {
            for route in 0..solution.routes.len() {
                consider(&mut best, solution.depot(route));
            }
            count += 1;
        } else if solution.route_of(neighbor) != usize::MAX {
            consider(&mut best, neighbor);
            count += 1;
        }
    }
    if best.1.is_none() {
        for neighbor in 1..instance.size() {
            if solution.route_of(neighbor) != usize::MAX {
                consider(&mut best, neighbor);
            }
        }
    }
    let after = best
        .1
        .expect("perturbation leaves at least one customer assigned");
    let before = solution.prev(after);
    if insertion_delta(solution, instance, node, after)
        < insertion_delta(solution, instance, node, before)
    {
        after
    } else {
        before
    }
}
