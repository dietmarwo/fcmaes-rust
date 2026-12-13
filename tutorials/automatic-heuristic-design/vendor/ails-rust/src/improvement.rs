use std::collections::HashMap;

use crate::{checker::Fleet, instance::Instance, moves::Move, solution::Solution};

mod intra;
pub use intra::intra_search;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepairOutcome {
    Feasible,
    Stalled,
    Interrupted,
}

#[derive(Clone, Copy, Debug)]
pub struct RepairReport {
    pub outcome: RepairOutcome,
    pub moves: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct LocalReport {
    pub completed: bool,
    pub moves: u64,
}

/// Java reference repair, including the final intra-route pass.
pub fn make_feasible(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    max_routes: usize,
    epsilon: f64,
) -> bool {
    let mut stop = || false;
    let mut search = InterSearch::new(instance, limit_adj, Phase::Repair, epsilon, &mut stop);
    search
        .repair(solution, Fleet::AtMost(max_routes), true)
        .outcome
        == RepairOutcome::Feasible
}

/// Stop after the first capacity-feasible state so production callers can emit it immediately.
pub fn make_feasible_until(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    fleet: Fleet,
    epsilon: f64,
    stop: &mut dyn FnMut() -> bool,
) -> RepairReport {
    InterSearch::new(instance, limit_adj, Phase::Repair, epsilon, stop)
        .repair(solution, fleet, false)
}

pub(crate) fn make_feasible_reference_until(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    fleet: Fleet,
    epsilon: f64,
    stop: &mut dyn FnMut() -> bool,
) -> RepairReport {
    InterSearch::new(instance, limit_adj, Phase::Repair, epsilon, stop)
        .repair(solution, fleet, true)
}

/// Apply the Java inter-route best-improvement search to the modified routes.
pub fn local_search(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    epsilon: f64,
    remove_empty: bool,
) {
    InterSearch::new(instance, limit_adj, Phase::Local, epsilon, &mut || false).run(solution);
    if remove_empty {
        solution.remove_empty(instance);
    }
}

/// Improve a dispatch plan while preserving its required fleet occupancy.
pub fn local_search_until(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    fleet: Fleet,
    epsilon: f64,
    stop: &mut dyn FnMut() -> bool,
) -> LocalReport {
    let mut search = InterSearch::new(instance, limit_adj, Phase::Local, epsilon, stop);
    search.keep_nonempty = matches!(fleet, Fleet::Exactly(_));
    let completed = search.run_intra_routes(solution) && search.run(solution);
    if completed {
        solution.remove_empty(instance);
    }
    LocalReport {
        completed,
        moves: search.moves,
    }
}

pub(crate) fn local_search_reference_until(
    solution: &mut Solution,
    instance: &Instance,
    limit_adj: usize,
    fleet: Fleet,
    epsilon: f64,
    stop: &mut dyn FnMut() -> bool,
) -> LocalReport {
    let mut search = InterSearch::new(instance, limit_adj, Phase::Local, epsilon, stop);
    search.keep_nonempty = matches!(fleet, Fleet::Exactly(_));
    let completed = search.run(solution);
    if completed {
        solution.remove_empty(instance);
    }
    LocalReport {
        completed,
        moves: search.moves,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Repair,
    Local,
}

#[derive(Clone, Copy)]
struct Candidate {
    movement: Move,
    route_a: usize,
    route_b: usize,
    evaluation: f64,
    gain: i64,
}

impl Candidate {
    fn touches(self, route: usize) -> bool {
        self.route_a == route || self.route_b == route
    }
}

#[derive(Clone, Copy)]
enum Neighborhood {
    Shift,
    SwapStar,
    Cross,
}

type RoutePair = (usize, usize);

struct InterSearch<'a> {
    instance: &'a Instance,
    limit_adj: usize,
    phase: Phase,
    epsilon: f64,
    candidates: HashMap<RoutePair, Candidate>,
    order: Vec<RoutePair>,
    keep_nonempty: bool,
    stop_on_feasible: bool,
    stop: &'a mut dyn FnMut() -> bool,
    moves: u64,
}

impl<'a> InterSearch<'a> {
    fn new(
        instance: &'a Instance,
        limit_adj: usize,
        phase: Phase,
        epsilon: f64,
        stop: &'a mut dyn FnMut() -> bool,
    ) -> Self {
        Self {
            instance,
            limit_adj,
            phase,
            epsilon,
            candidates: HashMap::new(),
            order: Vec::new(),
            keep_nonempty: false,
            stop_on_feasible: false,
            stop,
            moves: 0,
        }
    }

    fn repair(&mut self, solution: &mut Solution, fleet: Fleet, reference: bool) -> RepairReport {
        let max_routes = match fleet {
            Fleet::AtMost(limit) | Fleet::Exactly(limit) => limit,
        };
        self.keep_nonempty = matches!(fleet, Fleet::Exactly(_));
        self.stop_on_feasible = !reference;
        if self.keep_nonempty {
            let outcome = self.restore_nonempty(solution, max_routes);
            if outcome != RepairOutcome::Feasible {
                return RepairReport {
                    outcome,
                    moves: self.moves,
                };
            }
        }
        let outcome = loop {
            if (self.stop)() {
                break RepairOutcome::Interrupted;
            }
            if !reference && self.capacity_feasible(solution) {
                solution.remove_empty(self.instance);
                break RepairOutcome::Feasible;
            }
            if !self.run(solution) {
                break RepairOutcome::Interrupted;
            }
            if self.capacity_feasible(solution) {
                if reference && !self.run_intra_routes(solution) {
                    break RepairOutcome::Interrupted;
                }
                solution.remove_empty(self.instance);
                break RepairOutcome::Feasible;
            }
            if solution.routes.len() >= max_routes {
                break RepairOutcome::Stalled;
            }
            solution.add_route();
            #[cfg(feature = "move-replay")]
            crate::moves::replay::opened(solution.routes.len());
        };
        RepairReport {
            outcome,
            moves: self.moves,
        }
    }

    fn capacity_feasible(&self, solution: &Solution) -> bool {
        (0..solution.routes.len()).all(|route| solution.load(route) <= self.instance.capacity)
    }

    fn restore_nonempty(&mut self, solution: &mut Solution, routes: usize) -> RepairOutcome {
        if solution.routes.len() > routes {
            return RepairOutcome::Stalled;
        }
        while solution.routes.len() < routes {
            if (self.stop)() {
                return RepairOutcome::Interrupted;
            }
            solution.add_route();
        }
        for route in 0..routes {
            if !solution.routes[route].is_empty() {
                continue;
            }
            let mut best = None;
            let mut best_delta = f64::INFINITY;
            let depot = solution.depot(route);
            for donor in 0..routes {
                if solution.routes[donor].len() < 2 {
                    continue;
                }
                for &node in &solution.routes[donor] {
                    if (self.stop)() {
                        return RepairOutcome::Interrupted;
                    }
                    if self.instance.demand[node] > self.instance.capacity {
                        continue;
                    }
                    let movement = Move::Shift { a: node, b: depot };
                    let delta = movement.cost(solution, self.instance);
                    if delta < best_delta {
                        best = Some(movement);
                        best_delta = delta;
                    }
                }
            }
            let Some(movement) = best else {
                return RepairOutcome::Stalled;
            };
            movement.apply(solution, self.instance);
            self.moves += 1;
        }
        RepairOutcome::Feasible
    }

    fn run_intra_routes(&mut self, solution: &mut Solution) -> bool {
        for route in 0..solution.routes.len() {
            if solution.modified[route] && !self.run_intra(solution, route) {
                return false;
            }
        }
        true
    }

    fn run_intra(&mut self, solution: &mut Solution, route: usize) -> bool {
        intra::intra_search_until(
            solution,
            self.instance,
            route,
            self.limit_adj,
            self.stop,
            &mut self.moves,
        )
    }

    fn run(&mut self, solution: &mut Solution) -> bool {
        for route in 0..solution.routes.len() {
            if (self.stop)() || (solution.modified[route] && !self.browse(solution, route)) {
                return false;
            }
        }

        while !self.order.is_empty() {
            if (self.stop)() {
                return false;
            }
            // Java's stable sort preserves the previous order of equally ranked pairs.
            self.order.sort_by(|left, right| {
                let left = self.candidates[left];
                let right = self.candidates[right];
                left.evaluation
                    .partial_cmp(&right.evaluation)
                    .expect("candidate evaluation is finite")
                    .then_with(|| right.gain.cmp(&left.gain))
            });
            let best = self.candidates[&self.order[0]];
            #[cfg(not(feature = "move-replay"))]
            best.movement.apply(solution, self.instance);
            #[cfg(feature = "move-replay")]
            best.movement
                .apply_ranked(solution, self.instance, best.evaluation, best.gain);
            self.moves += 1;
            if self.phase == Phase::Repair
                && self.stop_on_feasible
                && self.capacity_feasible(solution)
            {
                return true;
            }
            if !self.run_intra(solution, best.route_a) || !self.run_intra(solution, best.route_b) {
                return false;
            }

            self.order.retain(|pair| {
                let candidate = self.candidates[pair];
                if candidate.touches(best.route_a) || candidate.touches(best.route_b) {
                    self.candidates.remove(pair);
                    false
                } else {
                    true
                }
            });
            if !self.browse(solution, best.route_a) || !self.browse(solution, best.route_b) {
                return false;
            }
        }
        !(self.stop)()
    }

    fn browse(&mut self, solution: &Solution, route: usize) -> bool {
        if solution.routes[route].is_empty() {
            return true;
        }
        for neighborhood in [
            Neighborhood::Shift,
            Neighborhood::SwapStar,
            Neighborhood::Cross,
        ] {
            let depot = solution.depot(route);
            if matches!(neighborhood, Neighborhood::Cross) {
                self.browse_node(solution, route, depot, neighborhood);
            }
            for &customer in &solution.routes[route] {
                if (self.stop)() {
                    return false;
                }
                self.browse_node(solution, route, customer, neighborhood);
            }
        }
        true
    }

    fn browse_node(
        &mut self,
        solution: &Solution,
        route: usize,
        a: usize,
        neighborhood: Neighborhood,
    ) {
        if !solution.node_modified[a] {
            return;
        }
        if self.phase == Phase::Repair && !matches!(neighborhood, Neighborhood::SwapStar) {
            self.browse_depots(solution, route, a, neighborhood);
        }
        let neighbors = &self.instance.knn[solution.id(a)];
        for &b in neighbors.iter().take(self.limit_adj) {
            if b == 0 {
                if self.phase == Phase::Local && !matches!(neighborhood, Neighborhood::SwapStar) {
                    self.browse_depots(solution, route, a, neighborhood);
                }
                continue;
            }

            let other = solution.route_of(b);
            if other == route || other == usize::MAX {
                continue;
            }
            let feasible_a = solution.load(route) <= self.instance.capacity;
            let feasible_b = solution.load(other) <= self.instance.capacity;
            if self.phase == Phase::Repair && feasible_a == feasible_b {
                continue;
            }

            match neighborhood {
                Neighborhood::Shift => {
                    if self.phase == Phase::Local || !feasible_a {
                        self.consider(solution, Move::Shift { a, b }, route, other);
                    }
                    if self.phase == Phase::Local || !feasible_b {
                        self.consider(solution, Move::Shift { a: b, b: a }, other, route);
                    }
                }
                Neighborhood::SwapStar => self.consider_swap_star(solution, a, b, route, other),
                Neighborhood::Cross => self.consider_cross(solution, a, b, route, other),
            }
        }
    }

    fn browse_depots(
        &mut self,
        solution: &Solution,
        route: usize,
        a: usize,
        neighborhood: Neighborhood,
    ) {
        let feasible_a = solution.load(route) <= self.instance.capacity;
        for other in 0..solution.routes.len() {
            if (self.stop)() {
                return;
            }
            if other == route {
                continue;
            }
            let feasible_b = solution.load(other) <= self.instance.capacity;
            let b = solution.depot(other);
            match neighborhood {
                Neighborhood::Shift => {
                    if self.phase == Phase::Local || (!feasible_a && feasible_b) {
                        self.consider(solution, Move::Shift { a, b }, route, other);
                    }
                }
                Neighborhood::Cross => {
                    if self.phase == Phase::Local || feasible_a != feasible_b {
                        self.consider_cross(solution, a, b, route, other);
                    }
                }
                Neighborhood::SwapStar => unreachable!("SwapStar excludes depot neighbors"),
            }
        }
    }

    fn consider_cross(
        &mut self,
        solution: &Solution,
        a: usize,
        b: usize,
        route_a: usize,
        route_b: usize,
    ) {
        self.consider(solution, Move::Cross { a, b }, route_a, route_b);
        self.consider(solution, Move::CrossInverted { a, b }, route_a, route_b);
    }

    fn consider_swap_star(
        &mut self,
        solution: &Solution,
        a: usize,
        b: usize,
        route_a: usize,
        route_b: usize,
    ) {
        let gain = Move::Swap { a, b }.gain(solution, self.instance);
        if self.eligible_gain(gain) {
            let prev_a = self.best_insertion(solution, a, b, route_b);
            let prev_b = self.best_insertion(solution, b, a, route_a);
            let movement = Move::SwapStar {
                a,
                b,
                prev_a,
                prev_b,
            };
            self.record(solution, movement, route_a, route_b, gain);
        }
    }

    fn best_insertion(
        &self,
        solution: &Solution,
        node: usize,
        removed: usize,
        route: usize,
    ) -> usize {
        let depot = solution.depot(route);
        let mut best = depot;
        let mut best_cost = f64::MAX;
        let mut consider = |after| {
            let a = solution.id(after);
            let b = solution.id(solution.next(after));
            let cost = self.instance.dist(a, node) + self.instance.dist(node, b)
                - self.instance.dist(a, b);
            if cost < best_cost {
                best = after;
                best_cost = cost;
            }
        };

        // Java counts the depot when deciding whether to use the restricted list.
        if solution.routes[route].len() >= self.limit_adj {
            for &near in self.instance.knn[node].iter().take(self.limit_adj) {
                if near == 0 {
                    consider(depot);
                } else if near != removed && solution.route_of(near) == route {
                    consider(near);
                }
            }
        } else {
            consider(depot);
            for &after in &solution.routes[route] {
                if after != removed {
                    consider(after);
                }
            }
        }
        best
    }

    fn eligible_gain(&self, gain: i64) -> bool {
        match self.phase {
            Phase::Local => gain >= 0,
            Phase::Repair => gain > 0,
        }
    }

    fn consider(&mut self, solution: &Solution, movement: Move, route_a: usize, route_b: usize) {
        if self.keep_nonempty && empties_route(solution, movement, route_a, route_b) {
            return;
        }
        let gain = movement.gain(solution, self.instance);
        if self.eligible_gain(gain) {
            self.record(solution, movement, route_a, route_b, gain);
        }
    }

    fn record(
        &mut self,
        solution: &Solution,
        movement: Move,
        route_a: usize,
        route_b: usize,
        gain: i64,
    ) {
        let cost = movement.cost(solution, self.instance);
        let pair = (route_a.min(route_b), route_a.max(route_b));
        let existing = self.candidates.get(&pair);
        let previous = existing.map_or(f64::from(i32::MAX), |candidate| candidate.evaluation);
        let (evaluation, rank_gain, replace) = match self.phase {
            Phase::Local => (
                cost,
                0,
                cost - previous < -self.epsilon && cost < -self.epsilon,
            ),
            Phase::Repair => {
                let numerator = if cost >= 0.0 { cost + 1.0 } else { cost };
                let evaluation = numerator / (gain as f64);
                (evaluation, gain, evaluation < previous)
            }
        };
        if replace {
            if existing.is_none() {
                self.order.push(pair);
            }
            self.candidates.insert(
                pair,
                Candidate {
                    movement,
                    route_a,
                    route_b,
                    evaluation,
                    gain: rank_gain,
                },
            );
        }
    }
}

fn empties_route(solution: &Solution, movement: Move, route_a: usize, route_b: usize) -> bool {
    let first_a = solution.depot(route_a);
    let first_b = solution.depot(route_b);
    match movement {
        Move::Shift { .. } => solution.routes[route_a].len() == 1,
        Move::Cross { a, b } => {
            (a == first_a && solution.next(b) == first_b)
                || (solution.next(a) == first_a && b == first_b)
        }
        Move::CrossInverted { a, b } => {
            (a == first_a && b == first_b)
                || (solution.next(a) == first_a && solution.next(b) == first_b)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
