use crate::instance::Instance;
use std::fmt;

pub const COST_ABS_TOLERANCE: f64 = 1e-6;
pub const COST_REL_TOLERANCE: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fleet {
    AtMost(usize),
    Exactly(usize),
}

impl Fleet {
    fn limit(self) -> usize {
        match self {
            Self::AtMost(limit) | Self::Exactly(limit) => limit,
        }
    }

    fn accepts(self, active: usize) -> bool {
        match self {
            Self::AtMost(limit) => active <= limit,
            Self::Exactly(limit) => active == limit,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cost {
    Integer(u128),
    Floating(f64),
}

impl fmt::Display for Cost {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(value) => value.fmt(out),
            Self::Floating(value) => value.fmt(out),
        }
    }
}

impl Cost {
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Floating(value) => value,
        }
    }

    fn zero(instance: &Instance) -> Self {
        if instance.has_integer_costs() {
            Self::Integer(0)
        } else {
            Self::Floating(0.0)
        }
    }

    fn arc(self, instance: &Instance, from: usize, to: usize) -> Result<Self, CheckError> {
        match self {
            Self::Integer(sum) => sum
                .checked_add(u128::from(
                    instance.integer_dist(from, to).expect("integer matrix"),
                ))
                .map(Self::Integer)
                .ok_or(CheckError::CostOverflow),
            Self::Floating(sum) => {
                let total = sum + instance.dist(from, to);
                if total.is_finite() {
                    Ok(Self::Floating(total))
                } else {
                    Err(CheckError::CostOverflow)
                }
            }
        }
    }

    fn matches(self, other: Self) -> bool {
        match (self, other) {
            (Self::Integer(expected), Self::Integer(claimed)) => expected == claimed,
            (Self::Floating(expected), Self::Floating(claimed)) => {
                claimed.is_finite()
                    && claimed >= 0.0
                    && (expected - claimed).abs()
                        <= COST_ABS_TOLERANCE
                            .max(COST_REL_TOLERANCE * expected.abs().max(claimed.abs()))
            }
            _ => false,
        }
    }

    fn less_than(self, other: Self) -> bool {
        match (self, other) {
            (Self::Integer(left), Self::Integer(right)) => left < right,
            (Self::Floating(left), Self::Floating(right)) => left < right,
            _ => unreachable!("one cost model per instance"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CheckError {
    InvalidCustomer {
        route: usize,
        customer: usize,
    },
    UnknownExternalId(i64),
    DuplicateCustomer(usize),
    MissingCustomer(usize),
    OverCapacity {
        route: usize,
        load: i64,
        capacity: i64,
    },
    DuplicateVehicle(usize),
    FleetMismatch {
        policy: Fleet,
        nonempty_routes: usize,
    },
    ObjectiveMismatch {
        computed: Cost,
        claimed: Cost,
    },
    CostOverflow,
    OracleSize {
        customers: usize,
        limit: usize,
    },
}

impl fmt::Display for CheckError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidCustomer { route, customer } => write!(
                out,
                "route {} contains invalid customer {customer}",
                route + 1
            ),
            Self::UnknownExternalId(id) => write!(out, "unknown external node ID {id}"),
            Self::DuplicateCustomer(customer) => {
                write!(out, "customer {customer} occurs more than once")
            }
            Self::MissingCustomer(customer) => write!(out, "customer {customer} is missing"),
            Self::OverCapacity {
                route,
                load,
                capacity,
            } => write!(
                out,
                "route {} load {load} exceeds capacity {capacity}",
                route + 1
            ),
            Self::DuplicateVehicle(vehicle) => {
                write!(out, "vehicle {vehicle} has more than one trip")
            }
            Self::FleetMismatch {
                policy,
                nonempty_routes,
            } => write!(
                out,
                "{nonempty_routes} active routes violate {policy:?} fleet policy"
            ),
            Self::ObjectiveMismatch { computed, claimed } => write!(
                out,
                "claimed cost {claimed} differs from independently computed {computed}"
            ),
            Self::CostOverflow => out.write_str("route objective exceeds the supported range"),
            Self::OracleSize { customers, limit } => write!(
                out,
                "oracle supports at most {limit} customers, got {customers}"
            ),
        }
    }
}

impl std::error::Error for CheckError {}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckedRoutes {
    pub cost: Cost,
    pub loads: Vec<i64>,
    pub nonempty_routes: usize,
}

/// Check customer-only routes. Depot arcs are reconstructed independently.
/// Each list entry represents a distinct vehicle, and an empty entry is idle.
pub fn check_routes(
    instance: &Instance,
    routes: &[Vec<usize>],
    fleet: Fleet,
    claimed: Option<Cost>,
) -> Result<CheckedRoutes, CheckError> {
    let mut cost = Cost::zero(instance);
    let mut seen = vec![false; instance.size()];
    let mut loads = Vec::with_capacity(routes.len());
    let mut nonempty_routes = 0;
    for (route_index, route) in routes.iter().enumerate() {
        let mut load = 0;
        let mut previous = 0;
        for &customer in route {
            if customer == 0 || customer >= instance.size() {
                return Err(CheckError::InvalidCustomer {
                    route: route_index,
                    customer,
                });
            }
            if std::mem::replace(&mut seen[customer], true) {
                return Err(CheckError::DuplicateCustomer(customer));
            }
            // Unique customers draw from the validated i64 total demand.
            load += instance.demand[customer];
            if load > instance.capacity {
                return Err(CheckError::OverCapacity {
                    route: route_index,
                    load,
                    capacity: instance.capacity,
                });
            }
            cost = cost.arc(instance, previous, customer)?;
            previous = customer;
        }
        if !route.is_empty() {
            cost = cost.arc(instance, previous, 0)?;
            nonempty_routes += 1;
        }
        loads.push(load);
    }
    if let Some(customer) = (1..instance.size()).find(|&customer| !seen[customer]) {
        return Err(CheckError::MissingCustomer(customer));
    }
    if !fleet.accepts(nonempty_routes) {
        return Err(CheckError::FleetMismatch {
            policy: fleet,
            nonempty_routes,
        });
    }
    if let Some(claimed) = claimed
        && !cost.matches(claimed)
    {
        return Err(CheckError::ObjectiveMismatch {
            computed: cost,
            claimed,
        });
    }
    Ok(CheckedRoutes {
        cost,
        loads,
        nonempty_routes,
    })
}

pub fn check_external_routes(
    instance: &Instance,
    routes: &[Vec<i64>],
    fleet: Fleet,
    claimed: Option<Cost>,
) -> Result<CheckedRoutes, CheckError> {
    let routes = routes
        .iter()
        .map(|route| {
            route
                .iter()
                .map(|&id| {
                    instance
                        .internal_id(id)
                        .ok_or(CheckError::UnknownExternalId(id))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_routes(instance, &routes, fleet, claimed)
}

/// Check routes with explicit vehicle IDs, rejecting reuse even across valid trips.
pub fn check_vehicle_routes(
    instance: &Instance,
    routes: &[(usize, Vec<usize>)],
    fleet: Fleet,
    claimed: Option<Cost>,
) -> Result<CheckedRoutes, CheckError> {
    let mut vehicles = std::collections::HashSet::new();
    let mut customer_routes = Vec::with_capacity(routes.len());
    for (vehicle, route) in routes {
        if !vehicles.insert(vehicle) {
            return Err(CheckError::DuplicateVehicle(*vehicle));
        }
        customer_routes.push(route.clone());
    }
    check_routes(instance, &customer_routes, fleet, claimed)
}

#[derive(Clone, Debug, PartialEq)]
pub struct OracleSolution {
    pub cost: Cost,
    pub routes: Vec<Vec<usize>>,
}

/// Enumerate permutations of mandatory customers and cuts into nonempty routes.
/// Cost and capacity are accumulated separately from the solver and checker.
pub fn exhaustive_optimum(
    instance: &Instance,
    fleet: Fleet,
) -> Result<Option<OracleSolution>, CheckError> {
    const LIMIT: usize = 8;
    let customers = instance.size() - 1;
    if customers > LIMIT {
        return Err(CheckError::OracleSize {
            customers,
            limit: LIMIT,
        });
    }
    let mut oracle = Oracle {
        instance,
        fleet,
        best: None,
        routes: Vec::new(),
    };
    let unused: u16 = (1 << customers) - 1;
    oracle.start_route(unused, Cost::zero(instance))?;
    Ok(oracle.best)
}

struct Oracle<'a> {
    instance: &'a Instance,
    fleet: Fleet,
    best: Option<OracleSolution>,
    routes: Vec<Vec<usize>>,
}

impl Oracle<'_> {
    fn start_route(&mut self, unused: u16, cost: Cost) -> Result<(), CheckError> {
        if unused == 0 {
            if self.fleet.accepts(self.routes.len())
                && self
                    .best
                    .as_ref()
                    .is_none_or(|best| cost.less_than(best.cost))
            {
                self.best = Some(OracleSolution {
                    cost,
                    routes: self.routes.clone(),
                });
            }
            return Ok(());
        }
        if self.routes.len() >= self.fleet.limit() {
            return Ok(());
        }
        self.routes.push(Vec::new());
        self.extend_route(unused, cost, 0, 0)?;
        self.routes.pop();
        Ok(())
    }

    fn extend_route(
        &mut self,
        unused: u16,
        cost: Cost,
        previous: usize,
        load: i64,
    ) -> Result<(), CheckError> {
        if previous != 0 {
            self.start_route(unused, cost.arc(self.instance, previous, 0)?)?;
        }
        let mut candidates = unused;
        while candidates != 0 {
            let bit = candidates.trailing_zeros();
            let mask = 1 << bit;
            candidates ^= mask;
            let customer = bit as usize + 1;
            let next_load = load + self.instance.demand[customer];
            if next_load <= self.instance.capacity {
                self.routes.last_mut().expect("active route").push(customer);
                self.extend_route(
                    unused ^ mask,
                    cost.arc(self.instance, previous, customer)?,
                    customer,
                    next_load,
                )?;
                self.routes.last_mut().expect("active route").pop();
            }
        }
        Ok(())
    }
}
