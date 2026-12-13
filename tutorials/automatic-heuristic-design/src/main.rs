#![forbid(unsafe_code)]

use automatic_heuristic_design::experiment;
use std::env;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
Usage:
  automatic-heuristic-design run [--profile smoke|quick|study] [--threads N] [--out DIR] [--seed N]
  automatic-heuristic-design verify [--threads N] [--out DIR]

Defaults: smoke profile, one thread, results/local, optimizer seed 42";

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let command = args.next().ok_or(USAGE)?;
    if command == "--help" || command == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if command != "run" && command != "verify" {
        return Err(format!("unknown command {command:?}\n{USAGE}"));
    }

    let mut profile = "smoke".to_owned();
    let mut threads = 1;
    let mut out = PathBuf::from("results/local");
    let mut seed = 42;
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("{USAGE}");
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag:?}"))?;
        match flag.to_str() {
            Some("--out") => out = PathBuf::from(value),
            Some("--threads") => {
                threads = option_text(&value, "--threads")?
                    .parse()
                    .map_err(|_| "--threads requires a positive integer".to_owned())?;
            }
            Some("--profile") if command == "run" => {
                profile = option_text(&value, "--profile")?.to_owned();
            }
            Some("--seed") if command == "run" => {
                seed = option_text(&value, "--seed")?
                    .parse()
                    .map_err(|_| "--seed requires an unsigned 64-bit integer".to_owned())?;
            }
            _ => return Err(format!("unknown option {flag:?} for {command:?}\n{USAGE}")),
        }
    }

    if command == "run" {
        experiment::run(&profile, seed, threads, &out)
    } else {
        experiment::verify(&out, threads)
    }
}

fn option_text<'a>(value: &'a OsStr, flag: &str) -> Result<&'a str, String> {
    value
        .to_str()
        .ok_or_else(|| format!("{flag} requires a text value"))
}
