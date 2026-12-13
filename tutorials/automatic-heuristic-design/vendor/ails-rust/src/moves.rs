use crate::{instance::Instance, solution::Solution};

#[cfg(feature = "move-replay")]
pub mod replay;

/// The pinned Java AILS-II neighborhoods, for symmetric distances.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Move {
    Shift {
        a: usize,
        b: usize,
    },
    Swap {
        a: usize,
        b: usize,
    },
    Cross {
        a: usize,
        b: usize,
    },
    CrossInverted {
        a: usize,
        b: usize,
    },
    SwapStar {
        a: usize,
        b: usize,
        prev_a: usize,
        prev_b: usize,
    },
    TwoOpt {
        a: usize,
        b: usize,
    },
}

impl Move {
    pub fn cost(self, solution: &Solution, instance: &Instance) -> f64 {
        let d = |a, b| instance.dist(solution.id(a), solution.id(b));
        let next = |node| solution.next(node);
        let prev = |node| solution.prev(node);
        let shift = |a, b| {
            d(prev(a), next(a)) - d(a, prev(a)) - d(a, next(a)) + d(a, b) + d(a, next(b))
                - d(b, next(b))
        };
        let swap = |a, b| {
            if next(a) == b {
                -(d(a, prev(a)) + d(b, next(b))) + (d(a, next(b)) + d(b, prev(a)))
            } else if prev(a) == b {
                -(d(b, prev(b)) + d(a, next(a))) + (d(b, next(a)) + d(a, prev(b)))
            } else {
                -(d(a, prev(a)) + d(a, next(a)) + d(b, prev(b)) + d(b, next(b)))
                    + (d(a, prev(b)) + d(a, next(b)) + d(b, prev(a)) + d(b, next(a)))
            }
        };
        match self {
            Self::Shift { a, b } => shift(a, b),
            Self::Swap { a, b } => swap(a, b),
            Self::Cross { a, b } => {
                -(d(a, next(a)) + d(b, next(b))) + (d(a, next(b)) + d(b, next(a)))
            }
            Self::CrossInverted { a, b } => {
                -(d(a, next(a)) + d(b, next(b))) + (d(a, b) + d(next(b), next(a)))
            }
            Self::SwapStar {
                a,
                b,
                prev_a,
                prev_b,
            } => match (next(prev_a) == b, next(prev_b) == a) {
                (false, false) => shift(a, prev_a) + shift(b, prev_b),
                (true, false) => {
                    -d(prev_a, b) - d(b, next(b)) + d(prev_a, a) + d(next(b), a)
                        - d(prev_b, next(prev_b))
                        + d(prev_b, b)
                        + d(b, next(prev_b))
                        - d(prev(a), a)
                        - d(a, next(a))
                        + d(prev(a), next(a))
                }
                (false, true) => {
                    -d(prev_b, a) - d(a, next(a)) + d(prev_b, b) + d(next(a), b)
                        - d(prev_a, next(prev_a))
                        + d(prev_a, a)
                        + d(a, next(prev_a))
                        - d(prev(b), b)
                        - d(b, next(b))
                        + d(prev(b), next(b))
                }
                (true, true) => swap(a, b),
            },
            Self::TwoOpt { a, b } => {
                -(d(a, next(a)) + d(b, next(b))) + (d(a, b) + d(next(a), next(b)))
            }
        }
    }

    /// Reduction in total excess load across the affected routes.
    pub fn gain(self, solution: &Solution, instance: &Instance) -> i64 {
        let demand = |node| instance.demand[solution.id(node)];
        let tail =
            |node| solution.load(solution.route_of(node)) - solution.accumulated_demand(node);
        let (a, b, transfer) = match self {
            Self::Shift { a, b } => (a, b, demand(a)),
            Self::Swap { a, b } | Self::SwapStar { a, b, .. } => (a, b, demand(a) - demand(b)),
            Self::Cross { a, b } => (a, b, tail(a) - tail(b)),
            Self::CrossInverted { a, b } => (a, b, tail(a) - solution.accumulated_demand(b)),
            Self::TwoOpt { .. } => return 0,
        };
        let ra = solution.route_of(a);
        let rb = solution.route_of(b);
        if ra == rb {
            return 0;
        }
        let excess = |load: i64| (load - instance.capacity).max(0);
        let la = solution.load(ra);
        let lb = solution.load(rb);
        excess(la) + excess(lb) - excess(la - transfer) - excess(lb + transfer)
    }

    pub fn apply(self, solution: &mut Solution, instance: &Instance) -> f64 {
        let delta = self.cost(solution, instance);
        #[cfg(feature = "move-replay")]
        let pending = replay::before(self, solution, delta, delta, 0, "intra");
        self.execute(solution, instance, delta);
        #[cfg(feature = "move-replay")]
        replay::after(pending, solution);
        delta
    }

    #[cfg(feature = "move-replay")]
    pub(crate) fn apply_ranked(
        self,
        solution: &mut Solution,
        instance: &Instance,
        evaluation: f64,
        gain: i64,
    ) {
        let delta = self.cost(solution, instance);
        let pending = replay::before(self, solution, delta, evaluation, gain, "inter");
        self.execute(solution, instance, delta);
        replay::after(pending, solution);
    }

    fn execute(self, solution: &mut Solution, instance: &Instance, delta: f64) {
        match self {
            Self::Shift { a, b } if solution.id(a) == 0 => {
                execute_depot_move(solution, instance, a, DepotMove::Shift { after: b }, delta);
            }
            Self::Shift { a, b } => shift(solution, instance, a, b),
            Self::Swap { a, b } if solution.id(a) == 0 || solution.id(b) == 0 => {
                execute_depot_move(solution, instance, a, DepotMove::Swap { other: b }, delta);
            }
            Self::Swap { a, b } if solution.next(a) == b => shift(solution, instance, a, b),
            Self::Swap { a, b } if solution.next(b) == a => shift(solution, instance, b, a),
            Self::Swap { a, b } => {
                let pa = solution.prev(a);
                let pb = solution.prev(b);
                solution.remove(a, instance);
                solution.remove(b, instance);
                solution.insert_after(a, pb, instance);
                solution.insert_after(b, pa, instance);
            }
            Self::Cross { a, b } => cross(solution, instance, a, b),
            Self::CrossInverted { a, b } => {
                solution.invert_route(solution.route_of(b), instance);
                cross(solution, instance, a, solution.prev(b));
            }
            Self::SwapStar {
                a,
                b,
                prev_a,
                prev_b,
            } => {
                shift(solution, instance, a, prev_a);
                shift(solution, instance, b, prev_b);
            }
            Self::TwoOpt { a, b } => two_opt(solution, instance, a, b, delta),
        }
    }
}

fn shift(s: &mut Solution, i: &Instance, a: usize, b: usize) {
    s.remove(a, i);
    s.insert_after(a, b, i);
}

fn cross(s: &mut Solution, i: &Instance, a: usize, b: usize) {
    let depot_a = s.depot(s.route_of(a));
    let depot_b = s.depot(s.route_of(b));
    let mut last = b;
    while s.next(a) != depot_a {
        let node = s.next(a);
        shift(s, i, node, last);
        last = node;
    }
    let mut insert_after = a;
    while s.next(last) != depot_b {
        let node = s.next(last);
        shift(s, i, node, insert_after);
        insert_after = node;
    }
}

fn ring(s: &Solution, route: usize, start: usize) -> Vec<usize> {
    let mut nodes = Vec::with_capacity(s.routes[route].len() + 1);
    nodes.push(start);
    let mut node = s.next(start);
    while node != start {
        nodes.push(node);
        node = s.next(node);
    }
    nodes
}

fn write_ring(s: &mut Solution, i: &Instance, route: usize, mut nodes: Vec<usize>, delta: f64) {
    let depot = s.depot(route);
    let first = position(&nodes, depot);
    nodes.rotate_left(first);
    nodes.remove(0);
    s.update_route_order(route, nodes, delta, i);
}

fn two_opt(s: &mut Solution, i: &Instance, a: usize, b: usize, delta: f64) {
    let route = s.route_of(a);
    debug_assert_eq!(route, s.route_of(b));
    let mut nodes = ring(s, route, a);
    let end = position(&nodes, b);
    nodes[1..end + 1].reverse();
    write_ring(s, i, route, nodes, delta);
}

fn position(nodes: &[usize], node: usize) -> usize {
    nodes
        .iter()
        .position(|&id| id == node)
        .expect("node must be in the route")
}

enum DepotMove {
    Shift { after: usize },
    Swap { other: usize },
}

fn execute_depot_move(s: &mut Solution, i: &Instance, a: usize, movement: DepotMove, delta: f64) {
    let route = s.route_of(a);
    let mut nodes = ring(s, route, s.depot(route));
    match movement {
        DepotMove::Shift { after } => {
            debug_assert_eq!(route, s.route_of(after));
            remove_ring_node(&mut nodes, &mut s.node_modified, a);
            insert_ring_node(&mut nodes, &mut s.node_modified, a, after);
        }
        DepotMove::Swap { other: b } => {
            debug_assert_eq!(route, s.route_of(b));
            let pa = s.prev(a);
            let pb = s.prev(b);
            if pb == a {
                remove_ring_node(&mut nodes, &mut s.node_modified, a);
                insert_ring_node(&mut nodes, &mut s.node_modified, a, b);
            } else if pa == b {
                remove_ring_node(&mut nodes, &mut s.node_modified, b);
                insert_ring_node(&mut nodes, &mut s.node_modified, b, a);
            } else {
                remove_ring_node(&mut nodes, &mut s.node_modified, a);
                remove_ring_node(&mut nodes, &mut s.node_modified, b);
                insert_ring_node(&mut nodes, &mut s.node_modified, a, pb);
                insert_ring_node(&mut nodes, &mut s.node_modified, b, pa);
            }
        }
    }
    write_ring(s, i, route, nodes, delta);
}

fn remove_ring_node(nodes: &mut Vec<usize>, modified: &mut [bool], node: usize) {
    let at = position(nodes, node);
    mark_ring_neighbors(nodes, modified, at);
    modified[node] = true;
    nodes.remove(at);
}

fn insert_ring_node(nodes: &mut Vec<usize>, modified: &mut [bool], node: usize, after: usize) {
    let at = position(nodes, after);
    mark_ring_neighbors(nodes, modified, at);
    modified[node] = true;
    nodes.insert(at + 1, node);
}

fn mark_ring_neighbors(nodes: &[usize], modified: &mut [bool], at: usize) {
    modified[nodes[(at + nodes.len() - 1) % nodes.len()]] = true;
    modified[nodes[(at + 1) % nodes.len()]] = true;
}

#[cfg(test)]
mod tests;
