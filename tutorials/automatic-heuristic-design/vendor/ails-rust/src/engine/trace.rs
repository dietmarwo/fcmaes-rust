use std::fmt::{self, Write};

use crate::{
    selectors::{Selector, SelectorDraw},
    solution::Solution,
};

#[derive(Debug, Clone, PartialEq)]
pub enum TraceEvent {
    Rng {
        iteration: u64,
        site: &'static str,
        bound: usize,
        value: usize,
    },
    SelectorRng {
        iteration: u64,
        draw: SelectorDraw,
    },
    Selector {
        iteration: u64,
        method: Selector,
        quota: usize,
        completed: bool,
        raw: Vec<i32>,
        chosen: Vec<usize>,
    },
    SelectorFailure {
        iteration: u64,
        method: Selector,
        quota: usize,
        reason: &'static str,
    },
    State {
        iteration: u64,
        phase: &'static str,
        objective: f64,
        routes: Vec<Vec<usize>>,
    },
    Selection {
        iteration: u64,
        phase: &'static str,
        nodes: Vec<usize>,
    },
    Adapt {
        iteration: u64,
        distance: usize,
        ideal: f64,
        omega: f64,
        eta: f64,
        threshold: i32,
        accepted: bool,
    },
}

impl fmt::Display for TraceEvent {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rng {
                iteration,
                site,
                bound,
                value,
            } => {
                write!(out, "rng\t{iteration}\t{site}\t{bound}\t{value}")
            }
            Self::SelectorRng { iteration, draw } => match draw {
                SelectorDraw::Index {
                    origin,
                    bound,
                    value,
                } => {
                    write!(
                        out,
                        "selector_rng\t{iteration}\tindex\t{origin}\t{bound}\t{value}"
                    )
                }
                SelectorDraw::Float(value) => {
                    write!(
                        out,
                        "selector_rng\t{iteration}\tfloat\t-\t-\t{:08x}",
                        value.to_bits()
                    )
                }
                SelectorDraw::Double(value) => {
                    write!(
                        out,
                        "selector_rng\t{iteration}\tdouble\t-\t-\t{:016x}",
                        value.to_bits()
                    )
                }
            },
            Self::Selector {
                iteration,
                method,
                quota,
                completed,
                raw,
                chosen,
            } => {
                let status = if *completed { "completed" } else { "ok" };
                write!(out, "selector\t{iteration}\t{method}\t{quota}\t{status}\t")?;
                write_sequence(out, raw)?;
                out.write_char('\t')?;
                write_sequence(out, chosen)
            }
            Self::SelectorFailure {
                iteration,
                method,
                quota,
                reason,
            } => write!(
                out,
                "selector_failure\t{iteration}\t{method}\t{quota}\t{reason}"
            ),
            Self::State {
                iteration,
                phase,
                objective,
                routes,
            } => {
                write!(out, "state\t{iteration}\t{phase}\t{objective}\t")?;
                for (index, route) in routes.iter().enumerate() {
                    if index != 0 {
                        out.write_char(';')?;
                    }
                    out.write_char('0')?;
                    for node in route {
                        write!(out, ",{node}")?;
                    }
                    out.write_str(",0")?;
                }
                Ok(())
            }
            Self::Selection {
                iteration,
                phase,
                nodes,
            } => {
                write!(out, "{phase}\t{iteration}\t")?;
                write_sequence(out, nodes)
            }
            Self::Adapt {
                iteration,
                distance,
                ideal,
                omega,
                eta,
                threshold,
                accepted,
            } => {
                write!(
                    out,
                    "adapt\t{iteration}\t{distance}\t{ideal}\t{omega}\t{eta}\t{threshold}\t{}",
                    u8::from(*accepted)
                )
            }
        }
    }
}

fn write_sequence<T: fmt::Display>(out: &mut fmt::Formatter<'_>, nodes: &[T]) -> fmt::Result {
    for (index, node) in nodes.iter().enumerate() {
        if index != 0 {
            out.write_char(',')?;
        }
        write!(out, "{node}")?;
    }
    Ok(())
}

pub(super) struct Trace<'a> {
    pub(super) iteration: u64,
    pub(super) write: Option<&'a mut dyn FnMut(TraceEvent)>,
}

impl Trace<'_> {
    pub(super) fn emit(&mut self, event: TraceEvent) {
        if let Some(write) = self.write.as_mut() {
            write(event);
        }
    }

    pub(super) fn state(&mut self, phase: &'static str, solution: &Solution) {
        if self.write.is_some() {
            self.emit(TraceEvent::State {
                iteration: self.iteration,
                phase,
                objective: solution.f,
                routes: solution.routes.clone(),
            });
        }
    }

    pub(super) fn selection(&mut self, phase: &'static str, nodes: &[usize]) {
        if self.write.is_some() {
            self.emit(TraceEvent::Selection {
                iteration: self.iteration,
                phase,
                nodes: nodes.to_vec(),
            });
        }
    }
}
