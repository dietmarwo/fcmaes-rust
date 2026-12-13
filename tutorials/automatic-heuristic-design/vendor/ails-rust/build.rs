#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "src/selectors/parameters.rs"]
mod parameters;

use parameters::{HYBRID_PROPOSAL, PROPOSAL_COUNT, SelectorParameters};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    fmt::Write,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

const MAX_SOURCE_BYTES: u64 = 8192;
const MAX_SCORE_TOKENS: usize = 96;

struct Source {
    digest: String,
    fields: BTreeMap<String, String>,
}

impl Source {
    fn load(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|file| file.take(MAX_SOURCE_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|error| error.to_string())?;
        if bytes.len() as u64 > MAX_SOURCE_BYTES {
            return Err(format!("candidate exceeds {MAX_SOURCE_BYTES} bytes"));
        }
        let source = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
        let mut lines = source.lines().map(str::trim);
        if lines.next() != Some("AILS-CANDIDATE 1") {
            return Err("expected AILS-CANDIDATE 1 header".into());
        }
        let mut fields = BTreeMap::new();
        for line in lines.filter(|line| !line.is_empty() && !line.starts_with('#')) {
            let (key, value) = line
                .split_once('=')
                .ok_or("expected key=value declaration")?;
            if fields
                .insert(key.trim().to_owned(), value.trim().to_owned())
                .is_some()
            {
                return Err(format!("duplicate declaration {}", key.trim()));
            }
        }
        let digest = format!("{:x}", Sha256::digest(&bytes));
        Ok(Self { digest, fields })
    }

    fn remove(&mut self, field: &str) -> Result<String, String> {
        self.fields
            .remove(field)
            .ok_or_else(|| format!("missing {field} declaration"))
    }

    fn require_kind(&mut self, expected: &str) -> Result<(), String> {
        if self.remove("kind")? != expected {
            return Err(format!("expected a {expected} candidate"));
        }
        Ok(())
    }

    fn design(mut self, score_name: &str, hybrid: bool) -> Result<(String, String), String> {
        self.require_kind("designed")?;
        let strategy = match self.remove("strategy")?.as_str() {
            "rank" => "Strategy::Rank",
            "greedy" => "Strategy::Greedy",
            _ => return Err("expected strategy rank or greedy".into()),
        };
        let anchor = match self.remove("anchor")?.as_str() {
            "random" => "Anchor::Random",
            "demand" => "Anchor::Demand",
            "depot" => "Anchor::Depot",
            _ => return Err("expected anchor random, demand or depot".into()),
        };
        let score = self.remove("score")?;
        let (features, mut code) = compile_score(&score, score_name, false)?;
        if let Some(key) = self.fields.keys().next() {
            return Err(format!("unknown designed declaration {key}"));
        }
        if hybrid {
            let (hybrid_features, hybrid_code) =
                compile_score(&parameterize_code30(score)?, "score_hybrid", true)?;
            assert_eq!(features, hybrid_features);
            code.push_str(&hybrid_code);
        }
        let score_field = if score_name == "score" {
            "score".to_owned()
        } else {
            format!("score: {score_name}")
        };
        let record = format!(
            "Design {{\n    digest: {:?},\n    strategy: {strategy},\n    anchor: {anchor},\n    features: {features},\n    {score_field},\n}}",
            self.digest,
        );
        Ok((record, code))
    }

    fn tuned(mut self) -> Result<String, String> {
        self.require_kind("tuned")?;
        let base = self.remove("base")?;
        let params = SelectorParameters::parse(
            &base,
            self.fields.iter().map(|(key, value)| (&**key, &**value)),
        )?;
        Ok(format!(
            "const TUNED_PARAMS: Option<SelectorParameters> = Some({params:?});\nconst TUNED_DIGEST: Option<&str> = Some({:?});\n",
            self.digest
        ))
    }
}

const WEIGHTS: [&str; 4] = [
    "proximity_weight",
    "saving_weight",
    "demand_weight",
    "noise_weight",
];

fn parameterize_code30(mut score: String) -> Result<String, String> {
    // Insert the proximity weight after the subtraction. Replace the three
    // other coefficients in place to preserve the original operation order.
    for (original, with_weight) in [
        (" / - ", " / - proximity_weight * "),
        (" 0.9 * + ", " saving_weight * + "),
        (" 0.12 * + ", " demand_weight * + "),
        (" 0.06 * +", " noise_weight * +"),
    ] {
        if score.matches(original).count() != 1 {
            return Err(format!(
                "code30 is missing a unique coefficient site {original:?}"
            ));
        }
        score = score.replace(original, with_weight);
    }
    Ok(score)
}

fn compile_score(score: &str, name: &str, hybrid: bool) -> Result<(u16, String), String> {
    let mut features = 0;
    let mut stack = Vec::new();
    let mut output = String::new();
    for (index, token) in score.split_whitespace().enumerate() {
        if index >= MAX_SCORE_TOKENS {
            return Err(format!("score exceeds {MAX_SCORE_TOKENS} tokens"));
        }
        if let Some(position) = [
            "demand",
            "depot",
            "anchor",
            "last",
            "saving",
            "successor",
            "same_route",
            "step",
            "noise",
        ]
        .iter()
        .position(|&name| name == token)
        {
            features |= 1 << position;
            stack.push(format!("input.{token}"));
            continue;
        }
        if hybrid && let Some(position) = WEIGHTS.iter().position(|&name| name == token) {
            stack.push(format!("weights[{position}]"));
            continue;
        }
        let mut pop = || {
            stack
                .pop()
                .ok_or_else(|| format!("missing operand for {token}"))
        };
        let expression = match token {
            "+" | "-" | "*" | "/" | "min" | "max" => {
                let right = pop()?;
                let left = pop()?;
                match token {
                    "min" | "max" => format!("({left}).{token}({right})"),
                    _ => format!("{left} {token} {right}"),
                }
            }
            "abs" | "sqrt" => format!("({}).{token}()", pop()?),
            "log1p" => format!("({}).ln_1p()", pop()?),
            _ => {
                let numeric: f64 = token
                    .parse()
                    .map_err(|_| format!("unknown score token {token:?}"))?;
                if !numeric.is_finite() {
                    return Err("score constants must be finite".into());
                }
                stack.push(format!("{numeric:?}_f64"));
                continue;
            }
        };
        writeln!(output, "    let v{index} = checked({expression})?;").unwrap();
        stack.push(format!("v{index}"));
    }
    if stack.len() != 1 {
        return Err("score must produce exactly one value".into());
    }
    writeln!(output, "    checked({})\n}}", stack[0]).unwrap();
    let input = if features == 0 { "_input" } else { "input" };
    let weights = if hybrid { ", weights: [f64; 4]" } else { "" };
    Ok((
        features,
        format!("fn {name}({input}: ScoreFeatures{weights}) -> Option<f64> {{\n{output}"),
    ))
}

fn load<T>(path: &Path, compile: impl FnOnce(Source) -> Result<T, String>) -> T {
    println!("cargo:rerun-if-changed={}", path.display());
    Source::load(path)
        .and_then(compile)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/selectors/parameters.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let (design, code) = load(Path::new("candidates/frozen-designed.ails"), |source| {
        source.design("score", false)
    });
    fs::write(
        out.join("ails_candidate.rs"),
        format!("const DESIGNED: Option<Design> = Some({design});\n{code}"),
    )
    .unwrap();
    let tuned = load(Path::new("candidates/frozen-tuned.ails"), Source::tuned);
    fs::write(out.join("ails_tuned.rs"), tuned).unwrap();

    let directory = Path::new("candidates/proposals");
    println!("cargo:rerun-if-changed={}", directory.display());
    let mut paths: Vec<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "ails"))
        .collect();
    paths.sort_unstable();
    assert_eq!(paths.len(), PROPOSAL_COUNT - 1);

    let mut designs = String::new();
    let mut code = String::new();
    for (index, path) in (1..).zip(paths) {
        let prefix = format!("{index:02}-");
        assert!(
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&prefix)),
            "{} must start with {prefix}",
            path.display()
        );
        let score_name = format!("score_{index}");
        let (design, function) = load(&path, |source| {
            source.design(&score_name, index == HYBRID_PROPOSAL)
        });
        writeln!(designs, "{design},").unwrap();
        code.push_str(&function);
    }
    fs::write(
        out.join("ails_proposals.rs"),
        format!(
            "const PROPOSALS: [Design; {}] = [\n{designs}];\n{code}",
            PROPOSAL_COUNT - 1
        ),
    )
    .unwrap();
}
