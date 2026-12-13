//! Feature-gated diagnostics for the Java differential replay binary.
use std::cell::RefCell;
use std::fmt::Write;

use super::Move;
use crate::solution::Solution;

#[derive(Default)]
struct Log {
    iteration: u64,
    phase: &'static str,
    records: Vec<String>,
}

thread_local! {
    static LOG: RefCell<Option<Log>> = const { RefCell::new(None) };
}

/// Start collecting accepted moves on the replay thread.
pub fn enable() {
    LOG.with_borrow_mut(|log| *log = Some(Log::default()));
}

/// Drain move records emitted before the next phase-level trace event.
pub fn take_records() -> Vec<String> {
    LOG.with_borrow_mut(|log| {
        log.as_mut()
            .map_or_else(Vec::new, |log| std::mem::take(&mut log.records))
    })
}

/// Set the phase and iteration of subsequent accepted moves.
pub fn phase(iteration: u64, phase: &'static str) {
    LOG.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.iteration = iteration;
            log.phase = phase;
        }
    });
}

pub(crate) fn opened(count: usize) {
    LOG.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.records
                .push(format!("open\t{}\t{}\t{count}", log.iteration, log.phase));
        }
    });
}

pub(super) struct PendingMove {
    line: String,
    route_a: usize,
    route_b: usize,
    load_a: i64,
    load_b: i64,
}

pub(super) fn before(
    movement: Move,
    solution: &Solution,
    cost: f64,
    evaluation: f64,
    gain: i64,
    scope: &'static str,
) -> Option<PendingMove> {
    LOG.with_borrow(|log| {
        let log = log.as_ref()?;
        let (kind, a, b, anchors) = match movement {
            Move::Shift { a, b } => ("SHIFT", a, b, None),
            Move::Swap { a, b } => ("SWAP", a, b, None),
            Move::Cross { a, b } => ("Cross", a, b, None),
            Move::CrossInverted { a, b } => ("CrossInverted", a, b, None),
            Move::SwapStar {
                a,
                b,
                prev_a,
                prev_b,
            } => ("SWAPStar", a, b, Some((prev_a, prev_b))),
            Move::TwoOpt { a, b } => ("TwoOpt", a, b, None),
        };
        let ra = solution.route_of(a);
        let rb = solution.route_of(b);
        let mut line = format!(
            "move\t{}\t{}\t{scope}\t{kind}\t{ra}\t{rb}\t{},{},",
            log.iteration,
            log.phase,
            solution.id(a),
            solution.id(b)
        );
        if let Some((prev_a, prev_b)) = anchors {
            write!(line, "{},{}", solution.id(prev_a), solution.id(prev_b)).unwrap();
        } else {
            line.push_str("-,-");
        }
        write!(line, "\t{cost}\t{evaluation}\t{gain}").unwrap();
        append_route(&mut line, &solution.routes[ra]);
        append_route(&mut line, &solution.routes[rb]);
        Some(PendingMove {
            line,
            route_a: ra,
            route_b: rb,
            load_a: solution.load(ra),
            load_b: solution.load(rb),
        })
    })
}

pub(super) fn after(pending: Option<PendingMove>, solution: &Solution) {
    if let Some(pending) = pending {
        let PendingMove {
            mut line,
            route_a,
            route_b,
            load_a,
            load_b,
        } = pending;
        append_route(&mut line, &solution.routes[route_a]);
        append_route(&mut line, &solution.routes[route_b]);
        write!(
            line,
            "\t{}\t{}",
            solution.load(route_a) - load_a,
            solution.load(route_b) - load_b
        )
        .unwrap();
        LOG.with_borrow_mut(|log| {
            if let Some(log) = log {
                log.records.push(line);
            }
        });
    }
}

fn append_route(line: &mut String, route: &[usize]) {
    line.push_str("\t0");
    for node in route {
        write!(line, ",{node}").unwrap();
    }
    line.push_str(",0");
}
