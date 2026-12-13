//! Equal-iteration qualification. Every policy starts from the same cold construction,
//! repair and local optimum. Search RNGs and adaptive state are private to each arm.
use super::*;

pub struct PairedStart {
    solution: Solution,
    config: EngineConfig,
    pub preparation: SearchStats,
    pub elapsed: Duration,
}

impl PairedStart {
    pub fn construct(instance: &Instance, seed: u64) -> Result<Self, SolveError> {
        let start = Instant::now();
        let config = EngineConfig {
            seed,
            budget: Budget::Iterations(0),
            ..Default::default()
        };
        let result = solve(instance, &config)?;
        Ok(Self {
            solution: result.best,
            config,
            preparation: result.stats,
            elapsed: start.elapsed(),
        })
    }

    fn branch(
        &self,
        instance: &Instance,
        selector: Option<Selector>,
        iterations: u64,
    ) -> SolveResult {
        let config = EngineConfig {
            selector,
            budget: Budget::Iterations(iterations),
            ..self.config.clone()
        };
        let start = Instant::now();
        let mut stop = || false;
        let mut emit = |_: u64, _: &Solution| {};
        let mut search = Search {
            instance,
            config: &config,
            fleet: Fleet::AtMost(instance.max_number_routes()),
            start,
            trace: Trace {
                iteration: 0,
                write: None,
            },
            stop: &mut stop,
            emit: &mut emit,
            report_repaired: false,
            reference_phases: true,
            stats: SearchStats::default(),
        };
        let best = search.run(self.solution.clone(), self.solution.clone());
        let mut stats = search.stats;
        stats.search_time = start.elapsed();
        SolveResult {
            best,
            iterations: stats.iterations,
            best_iteration: stats.best_iteration,
            failed_repairs: stats.failed_repairs,
            stats,
        }
    }
}

/// Keep each prepared state tied to its source instance.
pub struct PairedExperiment<'a> {
    instance: &'a Instance,
    pub start: PairedStart,
}

impl<'a> PairedExperiment<'a> {
    pub fn new(instance: &'a Instance, seed: u64) -> Result<Self, SolveError> {
        Ok(Self {
            instance,
            start: PairedStart::construct(instance, seed)?,
        })
    }
    pub fn run(&self, selector: Option<Selector>, iterations: u64) -> SolveResult {
        self.start.branch(self.instance, selector, iterations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sharing_the_initial_state_preserves_all_five_standalone_results() {
        let i = search_fixture();
        let seed = 91;
        let paired = PairedExperiment::new(&i, seed).unwrap();
        for method in [
            None,
            Some(Selector::Seed),
            Some(Selector::Pfd),
            Some(Selector::Ddd),
            Some(Selector::En),
        ] {
            let config = EngineConfig {
                seed,
                selector: method,
                budget: Budget::Iterations(8),
                ..Default::default()
            };
            let standalone = solve(&i, &config).unwrap();
            let branch = paired.run(method, 8);
            assert_eq!(branch.best.routes, standalone.best.routes);
            assert_eq!(branch.best.f, standalone.best.f);
            assert_eq!(
                branch.stats.accepted_moves + paired.start.preparation.accepted_moves,
                standalone.stats.accepted_moves
            );
            assert_eq!(
                branch.stats.selector_fallbacks,
                standalone.stats.selector_fallbacks
            );
        }
    }
}
