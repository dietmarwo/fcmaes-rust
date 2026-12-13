//! Check the external-ID plans that enter and leave dispatch.
use crate::model::Trial;
use ails_rust::instance::Instance;

#[derive(Debug, PartialEq, Eq)]
pub struct CheckedPlan {
    pub cost: u64,
    pub loads: Vec<i64>,
}

/// Verify an exact fleet of nonempty tours and sum the instance's integer legs.
/// Each route starts and ends at the depot, which is implicit in the plan.
pub fn check_plan(
    instance: &Instance,
    routes: &[Vec<i64>],
    exact_fleet: usize,
    claimed_cost: Option<u64>,
) -> Result<CheckedPlan, String> {
    if !instance.has_integer_costs() {
        return Err("dispatch requires integer distances".into());
    }
    if routes.len() != exact_fleet {
        return Err(format!(
            "{} routes supplied for an exact fleet of {exact_fleet}",
            routes.len()
        ));
    }
    if instance.capacity <= 0 {
        return Err("route capacity must be positive".into());
    }

    let mut seen = vec![false; instance.size()];
    let mut loads = Vec::with_capacity(routes.len());
    let mut cost = 0;
    for (index, route) in routes.iter().enumerate() {
        let vehicle = index + 1;
        if route.is_empty() {
            return Err(format!("route {vehicle} is empty"));
        }
        let mut previous = 0;
        let mut load = 0_i64;
        for &id in route {
            let customer = instance
                .internal_id(id)
                .ok_or_else(|| format!("route {vehicle} contains unknown customer {id}"))?;
            if customer == 0 {
                return Err(format!("route {vehicle} contains depot {id}"));
            }
            if std::mem::replace(&mut seen[customer], true) {
                return Err(format!("customer {id} appears more than once"));
            }
            load = load
                .checked_add(instance.demand[customer])
                .ok_or_else(|| format!("route {vehicle} load exceeds i64"))?;
            cost = add_leg(instance, cost, previous, customer)?;
            previous = customer;
        }
        if load > instance.capacity {
            return Err(format!(
                "route {vehicle} load {load} exceeds capacity {}",
                instance.capacity
            ));
        }
        loads.push(load);
        cost = add_leg(instance, cost, previous, 0)?;
    }
    if let Some((customer, _)) = seen
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, visited)| !**visited)
    {
        let id = instance.external_id(customer).expect("customer ID exists");
        return Err(format!("customer {id} is missing"));
    }
    if let Some(claimed) = claimed_cost
        && claimed != cost
    {
        return Err(format!(
            "claimed cost {claimed} differs from checked cost {cost}"
        ));
    }
    Ok(CheckedPlan { cost, loads })
}

fn add_leg(instance: &Instance, cost: u64, from: usize, to: usize) -> Result<u64, String> {
    let leg = instance.integer_dist(from, to).expect("integer cost model");
    cost.checked_add(leg)
        .ok_or_else(|| "route cost exceeds u64".into())
}

/// Verify that the common prior is feasible at the current day's distances.
pub fn check_prior(trial: &Trial) -> Result<(), String> {
    if trial.customers != trial.instance.size() - 1 {
        return Err("trial customer count differs from instance".into());
    }
    if trial.prior_cost == 0 {
        return Err("prior cost must be positive".into());
    }
    check_plan(
        &trial.instance,
        &trial.prior,
        trial.fleet,
        Some(trial.prior_cost),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Instance {
        Instance::parse(
            "DIMENSION : 5\nCAPACITY : 10\nEDGE_WEIGHT_TYPE : EUC_2D\n\
             NODE_COORD_SECTION\n91 0 0\n8 3 4\n39 3 0\n12 0 2\n73 -3 2\n\
             DEMAND_SECTION\n91 0\n8 6\n39 4\n12 5\n73 3\nDEPOT_SECTION\n91\n-1\nEOF\n",
            true,
            4,
        )
        .unwrap()
    }

    #[test]
    fn reprices_rounded_depot_legs_with_external_ids() {
        let instance = example();
        let routes = [vec![8, 39], vec![12, 73]];
        assert_eq!(
            check_plan(&instance, &routes, 2, Some(21)).unwrap(),
            CheckedPlan {
                cost: 21,
                loads: vec![10, 8],
            }
        );
        assert!(check_plan(&instance, &routes, 2, Some(20)).is_err());
    }

    #[test]
    fn rejects_bad_fleet_coverage_load_and_ids() {
        let instance = example();
        let cases = [
            (vec![vec![8, 39, 12, 73]], "exact fleet"),
            (vec![vec![8, 39], vec![]], "route 2 is empty"),
            (vec![vec![8, 39], vec![8, 73]], "appears more than once"),
            (vec![vec![8], vec![12, 73]], "customer 39 is missing"),
            (vec![vec![8, 12], vec![39, 73]], "load 11 exceeds capacity"),
            (vec![vec![8, 39], vec![12, 99]], "unknown customer 99"),
            (vec![vec![8, 39], vec![12, 91]], "contains depot 91"),
        ];
        for (routes, reason) in cases {
            let error = check_plan(&instance, &routes, 2, None).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }
}
