//! Native CVRP search engine and its independent solution checker.
#![forbid(unsafe_code)]

pub mod checker;
pub mod dispatch;
pub mod engine;
pub mod improvement;
pub mod instance;
pub mod moves;
pub mod selectors;
pub mod solution;
