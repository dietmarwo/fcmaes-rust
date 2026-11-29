//! Generation trace of the Hansen reference port, for comparison with c-cmaes.
//!
//! `hansen_reference_trace DIM LAMBDA MU SEED FUNCTION MODE LOWER UPPER X0
//! SIGMA CAP GAP` mirrors `benchmarks/hansen-reference/c_driver.c`: LAMBDA,
//! MU and CAP 0 and GAP -1 select defaults; MODE 0 is unbounded, 1 a box in
//! raw units, 2 a box normalized to [-1, 1]. Each line is `generation, best
//! value, sum of the decoded population, first three coordinates of its first
//! point`; the last line is `end evaluations stop`. Objectives sum in the same
//! order as the C driver so both produce identical values.
use fcmaes_core::{Cmaes, CmaesParams, Fitness};

fn value(function: u32, x: &[f64]) -> f64 {
    let n = x.len();
    let weight = |base: f64, i: usize| {
        base.powf(if n > 1 {
            i as f64 / (n - 1) as f64
        } else {
            0.0
        })
    };
    match function {
        0 => x.iter().fold(0.0, |s, v| s + (v - 0.3) * (v - 0.3)),
        1 => x
            .iter()
            .enumerate()
            .fold(0.0, |s, (i, v)| s + weight(1e6, i) * v * v),
        2 => (0..n - 1).fold(0.0, |s, i| {
            let a = x[i + 1] - x[i] * x[i];
            s + (100.0 * a * a + (1.0 - x[i]) * (1.0 - x[i]))
        }),
        3 => x.iter().fold(10.0 * n as f64, |s, v| {
            s + (v * v - 10.0 * (2.0 * std::f64::consts::PI * v).cos())
        }),
        4 => x.iter().fold(0.0, |s, v| s + (v - 4.0) * (v - 4.0)),
        5 => (4.0 * x.iter().fold(0.0, |s, v| s + v * v)).floor(),
        6 => x.iter().fold(0.0, |s, v| s + v),
        7 => x
            .iter()
            .enumerate()
            .fold(0.0, |s, (i, v)| s + weight(1e14, i) * v * v),
        8 => 1e30 * x.iter().fold(0.0, |s, v| s + (v - 1e6) * (v - 1e6)),
        _ => panic!("FUNCTION must be 0 to 8"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(
        args.len(),
        12,
        "usage: DIM LAMBDA MU SEED FUNCTION MODE LOWER UPPER X0 SIGMA CAP GAP"
    );
    let int = |i: usize| args[i].parse::<i64>().expect("integer argument");
    let real = |i: usize| args[i].parse::<f64>().expect("real argument");
    let (dim, lambda, mu, seed) = (int(0) as usize, int(1) as i32, int(2) as i32, int(3) as u64);
    let (function, mode, lower, upper) = (int(4) as u32, int(5), real(6), real(7));
    let (x0, sigma0, cap, gap) = (real(8), real(9), real(10) as u64, int(11) as i32);
    let fitness = if mode == 0 {
        Fitness::new(dim, 1, vec![], vec![])
    } else {
        let mut fitness = Fitness::bounded(dim, 1, &vec![lower; dim], &vec![upper; dim]);
        fitness.set_normalize(mode == 2);
        fitness
    };
    let guess: Vec<f64> = (0..dim).map(|i| x0 + 0.01 * i as f64).collect();
    let sigma: Vec<f64> = (0..dim)
        .map(|i| sigma0 * (1.0 + 0.1 * (i % 3) as f64))
        .collect();
    let params = CmaesParams {
        hansen_reference: true,
        seed,
        mu,
        update_gap: gap,
        popsize: if lambda > 0 {
            lambda
        } else {
            CmaesParams::DEFAULT_POPULATION
        },
        max_evaluations: if cap > 0 {
            cap
        } else {
            CmaesParams::DEFAULT_EVALUATIONS
        },
        ..Default::default()
    };
    let mut opt = Cmaes::new(fitness, &guess, &sigma, &params);
    let horizon = 900 * ((dim + 3) * (dim + 3)) as u64;
    let cap = if cap > 0 { cap } else { horizon };
    let generations = (horizon as f64 / opt.popsize() as f64).ceil() as u64;
    let (mut generation, mut evaluations, mut stop) = (0u64, 0u64, 0);
    while stop == 0 && evaluations < cap && generation < generations {
        let population = opt.ask();
        let ys: Vec<f64> = population.iter().map(|x| value(function, x)).collect();
        let best = ys.iter().copied().fold(1e300, f64::min);
        let sum = population.iter().flatten().fold(0.0, |s, v| s + v);
        stop = opt.tell(&ys);
        generation += 1;
        evaluations += ys.len() as u64;
        let first = &population[0];
        let coordinate = |i: usize| first.get(i).copied().unwrap_or(0.0);
        println!(
            "{generation} {best:e} {sum:e} {:e} {:e} {:e}",
            coordinate(0),
            coordinate(1),
            coordinate(2)
        );
    }
    println!("end {evaluations} {stop}");
}
