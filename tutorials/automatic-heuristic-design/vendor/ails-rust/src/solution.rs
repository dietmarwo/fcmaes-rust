//! Route-ordered storage plus indexed links. Each active route has a unique
//! depot handle; all such handles map to instance index zero.
use crate::instance::Instance;

const DETACHED: usize = usize::MAX;

#[derive(Clone, Debug)]
pub struct Solution {
    dimension: usize,
    pub routes: Vec<Vec<usize>>,
    pub modified: Vec<bool>,
    pub node_modified: Vec<bool>,
    pub f: f64,
    next_node: Vec<usize>,
    prev_node: Vec<usize>,
    owner: Vec<usize>,
    prefix: Vec<i64>,
    loads: Vec<i64>,
    costs: Vec<f64>,
}

impl Solution {
    pub fn new(dimension: usize, route_count: usize) -> Self {
        let mut state = Self {
            dimension,
            routes: Vec::new(),
            modified: Vec::new(),
            node_modified: vec![false; dimension],
            f: 0.0,
            next_node: vec![DETACHED; dimension],
            prev_node: vec![DETACHED; dimension],
            owner: vec![DETACHED; dimension],
            prefix: vec![0; dimension],
            loads: Vec::new(),
            costs: Vec::new(),
        };
        for _ in 0..route_count {
            state.add_route();
        }
        state
    }

    pub fn from_routes(dimension: usize, routes: Vec<Vec<usize>>, i: &Instance) -> Self {
        let mut state = Self::new(dimension, routes.len());
        state.routes = routes;
        state.rebuild(i);
        state
    }

    pub fn next(&self, node: usize) -> usize {
        self.next_node[node]
    }
    pub fn prev(&self, node: usize) -> usize {
        self.prev_node[node]
    }
    pub fn depot(&self, r: usize) -> usize {
        self.dimension + r
    }
    pub fn id(&self, node: usize) -> usize {
        if node < self.dimension { node } else { 0 }
    }
    pub fn route_of(&self, node: usize) -> usize {
        self.owner[node]
    }
    pub fn load(&self, route: usize) -> i64 {
        self.loads[route]
    }
    pub fn route_cost(&self, route: usize) -> f64 {
        self.costs[route]
    }
    pub fn accumulated_demand(&self, node: usize) -> i64 {
        self.prefix[node]
    }

    pub fn add_route(&mut self) -> usize {
        let route = self.routes.len();
        let depot = self.depot(route);
        self.routes.push(Vec::new());
        self.modified.push(true);
        self.loads.push(0);
        self.costs.push(0.0);
        self.next_node.push(depot);
        self.prev_node.push(depot);
        self.owner.push(route);
        self.node_modified.push(false);
        self.prefix.push(0);
        route
    }

    fn set_links(&mut self, r: usize, i: &Instance) {
        let depot = self.depot(r);
        let mut prev = depot;
        let mut load = 0;
        self.owner[depot] = r;
        self.prefix[depot] = 0;
        for &node in &self.routes[r] {
            debug_assert!(node > 0 && node < self.dimension);
            self.owner[node] = r;
            self.prev_node[node] = prev;
            self.next_node[prev] = node;
            load += i.demand[node];
            self.prefix[node] = load;
            prev = node;
        }
        self.prev_node[depot] = prev;
        self.next_node[prev] = depot;
        self.loads[r] = load;
    }

    pub fn rebuild(&mut self, i: &Instance) {
        self.owner.fill(DETACHED);
        self.prev_node.fill(DETACHED);
        self.next_node.fill(DETACHED);
        self.prefix.fill(0);
        self.f = 0.0;
        for r in 0..self.routes.len() {
            self.set_links(r, i);
            let mut last = 0;
            let mut cost = 0.0;
            for &node in &self.routes[r] {
                cost += i.dist(last, node);
                last = node;
            }
            cost += i.dist(last, 0);
            self.costs[r] = cost;
            self.f += cost;
        }
    }

    pub fn remove(&mut self, node: usize, i: &Instance) -> f64 {
        debug_assert!(node > 0 && node < self.dimension);
        let r = self.route_of(node);
        let prev = self.prev(node);
        let next = self.next(node);
        let delta = i.dist(self.id(prev), self.id(next))
            - i.dist(node, self.id(prev))
            - i.dist(node, self.id(next));
        let pos = self.routes[r]
            .iter()
            .position(|&x| x == node)
            .expect("attached customer");
        self.routes[r].remove(pos);
        self.modified[r] = true;
        for handle in [node, prev, next] {
            self.node_modified[handle] = true;
        }
        self.owner[node] = DETACHED;
        self.prev_node[node] = DETACHED;
        self.next_node[node] = DETACHED;
        self.prefix[node] = 0;
        self.set_links(r, i);
        self.costs[r] += delta;
        self.f += delta;
        delta
    }

    pub fn insert_after(&mut self, node: usize, after: usize, i: &Instance) -> f64 {
        debug_assert!(node > 0 && node < self.dimension && self.owner[node] == DETACHED);
        let r = self.route_of(after);
        let next = self.next(after);
        let prev = self.prev(after);
        let delta = -i.dist(self.id(after), self.id(next))
            + i.dist(node, self.id(after))
            + i.dist(node, self.id(next));
        let pos = if after == self.depot(r) {
            0
        } else {
            self.routes[r]
                .iter()
                .position(|&x| x == after)
                .expect("attached predecessor")
                + 1
        };
        self.routes[r].insert(pos, node);
        self.modified[r] = true;
        // Match the three flags touched by Route.addAfter in the Java reference.
        for handle in [node, next, prev] {
            self.node_modified[handle] = true;
        }
        self.set_links(r, i);
        self.costs[r] += delta;
        self.f += delta;
        delta
    }

    pub(crate) fn update_route_order(
        &mut self,
        r: usize,
        order: Vec<usize>,
        delta: f64,
        i: &Instance,
    ) {
        self.routes[r] = order;
        self.set_links(r, i);
        self.modified[r] = true;
        self.costs[r] += delta;
        self.f += delta;
    }

    pub fn invert_route(&mut self, r: usize, i: &Instance) {
        self.routes[r].reverse();
        self.set_links(r, i);
        // The native search admits symmetric instances only.
    }

    pub fn remove_empty(&mut self, i: &Instance) {
        let mut r = 0;
        let mut changed = false;
        while r < self.routes.len() {
            if self.routes[r].is_empty() {
                let old_last = self.routes.len() - 1;
                self.routes.swap_remove(r);
                self.modified.swap_remove(r);
                self.loads.swap_remove(r);
                self.costs.swap_remove(r);
                let depot = self.depot(r);
                self.node_modified.swap_remove(depot);
                self.prev_node.pop();
                self.next_node.pop();
                self.owner.pop();
                self.prefix.pop();
                changed = true;
                debug_assert_eq!(old_last, self.routes.len());
            } else {
                r += 1;
            }
        }
        if changed {
            // Moving a route changes its depot handle. Preserve incremental floating costs.
            for route in 0..self.routes.len() {
                self.set_links(route, i);
            }
        }
    }
}
