use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;

#[derive(Debug)]
pub struct InstanceError(String);

impl fmt::Display for InstanceError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.0)
    }
}

impl std::error::Error for InstanceError {}

fn invalid(message: impl Into<String>) -> InstanceError {
    InstanceError(message.into())
}

#[derive(Clone, Debug)]
enum Weights {
    Integer(Vec<u64>),
    ReferenceFloat(Vec<f32>),
    ExplicitFloat(Vec<f64>),
    Coordinates(Vec<(f64, f64)>, CoordinateMetric),
}

/// Select the representation for coordinate distances. Explicit weights keep their matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoordinateStorage {
    #[default]
    Auto,
    Dense,
    OnDemand,
}

const DENSE_NODE_LIMIT: usize = 2048;

#[derive(Clone, Debug)]
pub struct Instance {
    pub name: String,
    pub capacity: i64,
    pub cost_unit: Option<String>,
    pub demand: Vec<i64>,
    pub knn: Vec<Vec<usize>>,
    pub min_dist: f64,
    pub largest_dist: f64,
    weights: Weights,
    external: Vec<i64>,
    internal: HashMap<i64, usize>,
    symmetric: bool,
    min_number_routes: usize,
}

impl Instance {
    pub fn size(&self) -> usize {
        self.external.len()
    }

    pub fn dist(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.size() && j < self.size());
        let index = i * self.size() + j;
        match &self.weights {
            Weights::Integer(weights) => weights[index] as f64,
            Weights::ReferenceFloat(weights) => f64::from(weights[index]),
            Weights::ExplicitFloat(weights) => weights[index],
            Weights::Coordinates(points, metric) => {
                let rank = metric.rank(points, i, j);
                if metric.integer() {
                    rank
                } else {
                    f64::from(rank as f32)
                }
            }
        }
    }

    pub fn has_integer_costs(&self) -> bool {
        match self.weights {
            Weights::Integer(_) => true,
            Weights::Coordinates(_, metric) => metric.integer(),
            _ => false,
        }
    }

    pub fn uses_on_demand_distances(&self) -> bool {
        matches!(self.weights, Weights::Coordinates(..))
    }

    pub fn integer_dist(&self, i: usize, j: usize) -> Option<u64> {
        assert!(i < self.size() && j < self.size());
        match &self.weights {
            Weights::Integer(weights) => Some(weights[i * self.size() + j]),
            Weights::Coordinates(points, metric) if metric.integer() => {
                Some(metric.rank(points, i, j) as u64)
            }
            _ => None,
        }
    }

    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    pub fn min_number_routes(&self) -> usize {
        self.min_number_routes
    }

    pub fn max_number_routes(&self) -> usize {
        if self.min_number_routes == 0 {
            return 3;
        }
        let minimum = self.min_number_routes as f64;
        let average = self.size() as f64 / minimum;
        self.min_number_routes
            .saturating_add(3)
            .saturating_add((minimum * (1.0 / average)).ceil() as usize)
    }

    pub fn external_id(&self, node: usize) -> Option<i64> {
        self.external.get(node).copied()
    }

    pub fn internal_id(&self, id: i64) -> Option<usize> {
        self.internal.get(&id).copied()
    }

    pub fn read(
        path: impl AsRef<Path>,
        rounded: bool,
        knn_limit: usize,
    ) -> Result<Self, InstanceError> {
        Self::read_with_storage(path, rounded, knn_limit, CoordinateStorage::Auto)
    }

    pub fn read_with_storage(
        path: impl AsRef<Path>,
        rounded: bool,
        knn_limit: usize,
        storage: CoordinateStorage,
    ) -> Result<Self, InstanceError> {
        let path = path.as_ref();
        let data =
            fs::read(path).map_err(|error| invalid(format!("{}: {error}", path.display())))?;
        decode_text(&data)
            .and_then(|text| Self::parse_with_storage(&text, rounded, knn_limit, storage))
            .map_err(|error| invalid(format!("{}: {error}", path.display())))
    }

    pub fn from_matrix(
        capacity: i64,
        demand: Vec<i64>,
        matrix: Vec<Vec<u64>>,
        knn_limit: usize,
    ) -> Result<Self, InstanceError> {
        let n = demand.len();
        if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
            return Err(invalid("matrix must have dimension × dimension entries"));
        }
        Self::build(
            String::new(),
            capacity,
            demand,
            (1..=n as i64).collect(),
            Weights::Integer(matrix.into_iter().flatten().collect()),
            None,
            knn_limit,
        )
    }

    pub fn from_euclidean(
        capacity: i64,
        demand: Vec<i64>,
        coordinates: Vec<(f64, f64)>,
        rounded: bool,
        knn_limit: usize,
    ) -> Result<Self, InstanceError> {
        let n = demand.len();
        if coordinates.len() != n {
            return Err(invalid("coordinate count differs from dimension"));
        }
        Self::from_coordinates(
            String::new(),
            capacity,
            demand,
            (1..=n as i64).collect(),
            coordinates,
            if rounded {
                CoordinateMetric::Rounded
            } else {
                CoordinateMetric::Euclidean
            },
            knn_limit,
            CoordinateStorage::Auto,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_coordinates(
        name: String,
        capacity: i64,
        demand: Vec<i64>,
        external: Vec<i64>,
        coordinates: Vec<(f64, f64)>,
        metric: CoordinateMetric,
        knn_limit: usize,
        storage: CoordinateStorage,
    ) -> Result<Self, InstanceError> {
        let n = demand.len();
        if coordinates
            .iter()
            .any(|&(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err(invalid("coordinates must be finite"));
        }
        let on_demand = match storage {
            CoordinateStorage::Auto => n > DENSE_NODE_LIMIT,
            CoordinateStorage::Dense => false,
            CoordinateStorage::OnDemand => true,
        };
        if on_demand {
            let weights = Weights::Coordinates(coordinates, metric);
            return Self::build(name, capacity, demand, external, weights, None, knn_limit);
        }

        let mut distances = vec![0.0; square(n)?];
        for i in 0..n {
            for j in i + 1..n {
                let distance = metric.rank(&coordinates, i, j);
                metric.validate(distance, external[i], external[j])?;
                distances[i * n + j] = distance;
                distances[j * n + i] = distance;
            }
        }
        let weights = match metric {
            CoordinateMetric::Rounded | CoordinateMetric::Polar => {
                let weights = Weights::Integer(
                    distances
                        .into_iter()
                        .map(|distance| distance as u64)
                        .collect(),
                );
                return Self::build(name, capacity, demand, external, weights, None, knn_limit);
            }
            CoordinateMetric::Euclidean => {
                Weights::ReferenceFloat(distances.iter().map(|&distance| distance as f32).collect())
            }
        };
        Self::build(
            name,
            capacity,
            demand,
            external,
            weights,
            Some(&distances),
            knn_limit,
        )
    }

    fn build(
        name: String,
        capacity: i64,
        demand: Vec<i64>,
        external: Vec<i64>,
        weights: Weights,
        ranking_weights: Option<&[f64]>,
        knn_limit: usize,
    ) -> Result<Self, InstanceError> {
        let n = demand.len();
        if n == 0 || capacity <= 0 {
            return Err(invalid("dimension and capacity must be positive"));
        }
        if demand[0] != 0 || demand.iter().any(|&load| load < 0) {
            return Err(invalid(
                "demands must be nonnegative and depot demand must be zero",
            ));
        }
        let total_demand: u128 = demand.iter().map(|&load| load as u128).sum();
        if total_demand > i64::MAX as u128 {
            return Err(invalid("total demand exceeds i64"));
        }
        let min_number_routes = usize::try_from(total_demand.div_ceil(capacity as u128))
            .map_err(|_| invalid("minimum fleet size exceeds usize"))?;
        let internal = external
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index))
            .collect();
        let mut instance = Self {
            name,
            capacity,
            cost_unit: None,
            demand,
            knn: Vec::with_capacity(n),
            min_dist: if n == 1 {
                f64::from(i32::MAX)
            } else {
                f64::INFINITY
            },
            largest_dist: 0.0,
            weights,
            external,
            internal,
            symmetric: true,
            min_number_routes,
        };
        if matches!(instance.weights, Weights::Coordinates(..)) {
            instance.build_coordinate_rows(knn_limit)?;
            return Ok(instance);
        }
        for i in 0..n {
            if instance.dist(i, i) != 0.0 {
                return Err(invalid("matrix diagonal must be zero"));
            }
            for j in 0..n {
                if i == j {
                    continue;
                }
                let distance =
                    ranking_weights.map_or_else(|| instance.dist(i, j), |matrix| matrix[i * n + j]);
                instance.min_dist = instance.min_dist.min(distance);
                instance.largest_dist = instance.largest_dist.max(distance);
                instance.symmetric &= match &instance.weights {
                    Weights::Integer(matrix) => matrix[i * n + j] == matrix[j * n + i],
                    _ => instance.dist(i, j) == instance.dist(j, i),
                };
            }
            let mut row: Vec<_> = (0..n).filter(|&j| j != i).collect();
            // The Java row starts at ascending node IDs and its sort is stable.
            match &instance.weights {
                Weights::Integer(matrix) => row.sort_by_key(|&j| (matrix[i * n + j], j)),
                _ => {
                    let distance = |j| {
                        ranking_weights
                            .map_or_else(|| instance.dist(i, j), |matrix| matrix[i * n + j])
                    };
                    row.sort_by(|&a, &b| {
                        distance(a)
                            .partial_cmp(&distance(b))
                            .expect("finite distances")
                            .then(a.cmp(&b))
                    });
                }
            }
            row.truncate(knn_limit);
            instance.knn.push(row);
        }
        Ok(instance)
    }

    fn build_coordinate_rows(&mut self, knn_limit: usize) -> Result<(), InstanceError> {
        let Weights::Coordinates(points, metric) = &self.weights else {
            unreachable!("coordinate rows require coordinates");
        };
        let limit = knn_limit.min(points.len() - 1);
        let mut ranked = Vec::with_capacity(points.len() - 1);
        for i in 0..points.len() {
            ranked.clear();
            for j in 0..points.len() {
                if i == j || (limit == 0 && j < i) {
                    continue;
                }
                let rank = metric.rank(points, i, j);
                if j > i {
                    metric.validate(rank, self.external[i], self.external[j])?;
                    self.min_dist = self.min_dist.min(rank);
                    self.largest_dist = self.largest_dist.max(rank);
                }
                if limit > 0 {
                    ranked.push((rank, j));
                }
            }
            // Total ordering includes the node ID, preserving ties across selection.
            let compare =
                |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
            if limit < ranked.len() {
                ranked.select_nth_unstable_by(limit, compare);
            }
            ranked[..limit].sort_unstable_by(compare);
            self.knn
                .push(ranked[..limit].iter().map(|&(_, node)| node).collect());
        }
        Ok(())
    }

    pub fn parse(data: &str, rounded: bool, knn_limit: usize) -> Result<Self, InstanceError> {
        Self::parse_with_storage(data, rounded, knn_limit, CoordinateStorage::Auto)
    }

    pub fn parse_with_storage(
        data: &str,
        rounded: bool,
        knn_limit: usize,
        storage: CoordinateStorage,
    ) -> Result<Self, InstanceError> {
        let input = ParsedSections::read(data)?;
        if input
            .headers
            .get("TYPE")
            .is_some_and(|kind| *kind != "CVRP")
        {
            return Err(invalid("instance TYPE must be CVRP"));
        }
        for restriction in ["DISTANCE", "SERVICE_TIME", "TIME_WINDOW", "TIME_WINDOWS"] {
            if input.headers.contains_key(restriction) {
                return Err(invalid(format!(
                    "unsupported CVRP restriction {restriction}"
                )));
            }
        }
        for &section in input.sections.keys() {
            if !matches!(
                section,
                "NODE_COORD_SECTION"
                    | "EDGE_WEIGHT_SECTION"
                    | "DEMAND_SECTION"
                    | "DEPOT_SECTION"
                    | "DISPLAY_DATA_SECTION"
            ) {
                return Err(invalid(format!("unsupported section {section}")));
            }
        }

        let dimension: usize = input
            .header("DIMENSION")?
            .parse()
            .map_err(|_| invalid("invalid DIMENSION"))?;
        let capacity = input
            .header("CAPACITY")?
            .parse()
            .map_err(|_| invalid("invalid CAPACITY"))?;
        if dimension == 0 {
            return Err(invalid("dimension must be positive"));
        }
        let demand_rows = read_rows::<i64, 1>(input.section("DEMAND_SECTION")?)?;
        if demand_rows.len() != dimension {
            return Err(invalid("demand count differs from DIMENSION"));
        }
        let depot_section = input.section("DEPOT_SECTION")?.join(" ");
        let depot_ids: Vec<_> = depot_section.split_whitespace().collect();
        if depot_ids.len() != 2 || depot_ids[1] != "-1" {
            return Err(invalid(
                "DEPOT_SECTION must contain one depot followed by -1",
            ));
        }
        let depot = external_id(depot_ids[0])?;
        if !demand_rows.contains_key(&depot) {
            return Err(invalid("depot is missing from demands"));
        }
        let mut external = Vec::with_capacity(dimension);
        external.push(depot);
        external.extend(demand_rows.keys().copied().filter(|&id| id != depot));
        let demand = external.iter().map(|id| demand_rows[id][0]).collect();
        let name = input
            .headers
            .get("NAME")
            .copied()
            .unwrap_or_default()
            .to_owned();
        let mut instance = match input.header("EDGE_WEIGHT_TYPE")? {
            "EUC_2D" | "COORD_POLAR" => {
                if input.sections.contains_key("EDGE_WEIGHT_SECTION") {
                    return Err(invalid("coordinate instance contains an explicit matrix"));
                }
                let rows = read_rows::<f64, 2>(input.section("NODE_COORD_SECTION")?)?;
                if !rows.keys().eq(demand_rows.keys()) {
                    return Err(invalid("coordinate and demand IDs differ"));
                }
                let coordinates = external
                    .iter()
                    .map(|id| (rows[id][0], rows[id][1]))
                    .collect();
                let metric = match input.header("EDGE_WEIGHT_TYPE")? {
                    "COORD_POLAR" => CoordinateMetric::Polar,
                    _ if rounded => CoordinateMetric::Rounded,
                    _ => CoordinateMetric::Euclidean,
                };
                Self::from_coordinates(
                    name,
                    capacity,
                    demand,
                    external,
                    coordinates,
                    metric,
                    knn_limit,
                    storage,
                )
            }
            "EXPLICIT" => {
                if let Some(lines) = input.sections.get("NODE_COORD_SECTION") {
                    let rows = read_rows::<f64, 2>(lines)?;
                    if !rows.keys().eq(demand_rows.keys())
                        || rows.values().flatten().any(|value| !value.is_finite())
                    {
                        return Err(invalid(
                            "explicit matrix display coordinates require matching IDs and finite values",
                        ));
                    }
                }
                let order: HashMap<_, _> = demand_rows
                    .keys()
                    .copied()
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect();
                let permutation: Vec<_> = external.iter().map(|id| order[id]).collect();
                let weights = read_matrix(
                    input.section("EDGE_WEIGHT_SECTION")?,
                    input.header("EDGE_WEIGHT_FORMAT")?,
                    &permutation,
                )?;
                Self::build(name, capacity, demand, external, weights, None, knn_limit)
            }
            kind => Err(invalid(format!("unsupported EDGE_WEIGHT_TYPE {kind}"))),
        }?;
        instance.cost_unit = input
            .headers
            .get("EDGE_WEIGHT_UNIT")
            .map(|unit| (*unit).to_owned());
        Ok(instance)
    }
}

#[derive(Clone, Copy, Debug)]
enum CoordinateMetric {
    Rounded,
    Euclidean,
    Polar,
}

impl CoordinateMetric {
    fn integer(self) -> bool {
        !matches!(self, Self::Euclidean)
    }

    fn rank(self, points: &[(f64, f64)], i: usize, j: usize) -> f64 {
        if i == j {
            return 0.0;
        }
        let (x1, y1) = points[i.min(j)];
        let (x2, y2) = points[i.max(j)];
        match self {
            Self::Rounded | Self::Euclidean => {
                let dx = x1 - x2;
                let dy = y1 - y2;
                let distance = (dx * dx + dy * dy).sqrt();
                if self.integer() {
                    distance.round()
                } else {
                    distance
                }
            }
            Self::Polar => {
                let lat1 = x1.to_radians();
                let lat2 = x2.to_radians();
                let delta_lon = (y2 - y1).to_radians();
                let cosine = lat1.cos() * lat2.cos() * delta_lon.cos() + lat1.sin() * lat2.sin();
                (cosine.clamp(-1.0, 1.0).acos() * 6_378_100.0).round()
            }
        }
    }

    fn validate(self, rank: f64, from: i64, to: i64) -> Result<(), InstanceError> {
        if !rank.is_finite() || !(rank as f32).is_finite() {
            return Err(invalid(
                "coordinate distance is outside the finite reference range",
            ));
        }
        if matches!(self, Self::Rounded) && rank > f64::from(i16::MAX) {
            return Err(invalid(format!(
                "rounded distance between IDs {from} and {to} exceeds Java signed-short maximum 32767"
            )));
        }
        Ok(())
    }
}

/// Some upstream instance comments are encoded in Latin-1. Only comments may
/// use a different encoding, so decode all structured fields strictly.
fn decode_text(data: &[u8]) -> Result<std::borrow::Cow<'_, str>, InstanceError> {
    if let Ok(text) = std::str::from_utf8(data) {
        return Ok(text.into());
    }
    let mut decoded = String::new();
    for line in data.split_inclusive(|&byte| byte == b'\n') {
        let key = line.split(|&byte| byte == b':').next().unwrap_or_default();
        let key = std::str::from_utf8(key).map(str::trim).unwrap_or_default();
        if key == "COMMENT" {
            decoded.push_str(&String::from_utf8_lossy(line));
        } else {
            decoded.push_str(
                std::str::from_utf8(line).map_err(|_| invalid("non-UTF-8 data outside COMMENT"))?,
            );
        }
    }
    Ok(decoded.into())
}

fn square(n: usize) -> Result<usize, InstanceError> {
    n.checked_mul(n)
        .ok_or_else(|| invalid("matrix dimensions overflow usize"))
}

fn external_id(token: &str) -> Result<i64, InstanceError> {
    let value = token
        .parse()
        .map_err(|_| invalid(format!("invalid node ID {token}")))?;
    if value <= 0 {
        return Err(invalid("node IDs must be positive"));
    }
    Ok(value)
}

fn read_rows<T: std::str::FromStr + Copy + Default, const N: usize>(
    lines: &[&str],
) -> Result<BTreeMap<i64, [T; N]>, InstanceError> {
    let mut rows = BTreeMap::new();
    for line in lines {
        let mut columns = line.split_whitespace();
        let id = external_id(columns.next().ok_or_else(|| invalid("missing node ID"))?)?;
        let mut fields = [T::default(); N];
        for field in &mut fields {
            *field = columns
                .next()
                .ok_or_else(|| invalid(format!("missing field for ID {id}")))?
                .parse()
                .map_err(|_| invalid(format!("invalid field for ID {id}")))?;
        }
        if columns.next().is_some() || rows.insert(id, fields).is_some() {
            return Err(invalid(format!(
                "duplicate ID or extra columns in node row {id}"
            )));
        }
    }
    Ok(rows)
}

fn read_matrix(
    lines: &[&str],
    format: &str,
    permutation: &[usize],
) -> Result<Weights, InstanceError> {
    let n = permutation.len();
    let cells = square(n)?;
    let tokens: Vec<_> = lines
        .iter()
        .flat_map(|line| line.split_whitespace())
        .collect();
    let expected = match format {
        "FULL_MATRIX" => cells,
        "LOWER_ROW" => (cells - n) / 2,
        _ => return Err(invalid(format!("unsupported EDGE_WEIGHT_FORMAT {format}"))),
    };
    if tokens.len() != expected {
        return Err(invalid(format!(
            "{format} requires {expected} weights, found {}",
            tokens.len()
        )));
    }

    if let Some(values) = tokens
        .iter()
        .map(|token| integer_weight(token))
        .collect::<Option<Vec<_>>>()
    {
        return Ok(Weights::Integer(permute_weights(
            &values,
            format,
            permutation,
            0,
        )));
    }
    const MAX_EXACT_FLOAT_INTEGER: u64 = 1 << 53;
    let mut values = Vec::with_capacity(expected);
    for token in tokens {
        let value: f64 = token
            .parse()
            .map_err(|_| invalid(format!("invalid matrix weight {token}")))?;
        if !value.is_finite() || value < 0.0 {
            return Err(invalid("matrix weights must be finite and nonnegative"));
        }
        // A mixed matrix cannot demote an exact dispatch integer to an inexact f64.
        if value >= MAX_EXACT_FLOAT_INTEGER as f64
            && integer_weight(token) != Some(MAX_EXACT_FLOAT_INTEGER)
        {
            return Err(invalid(
                "floating matrix contains a weight outside exact integer precision",
            ));
        }
        values.push(value);
    }
    Ok(Weights::ExplicitFloat(permute_weights(
        &values,
        format,
        permutation,
        0.0,
    )))
}

fn integer_weight(token: &str) -> Option<u64> {
    let (whole, fractional) = token.split_once('.').unwrap_or((token, ""));
    if fractional.bytes().all(|digit| digit == b'0') {
        return whole.parse().ok();
    }
    None
}

fn permute_weights<T: Copy>(values: &[T], format: &str, permutation: &[usize], zero: T) -> Vec<T> {
    let n = permutation.len();
    let mut matrix = Vec::with_capacity(n * n);
    for &i in permutation {
        for &j in permutation {
            let value = if format == "FULL_MATRIX" {
                values[i * n + j]
            } else if i == j {
                zero
            } else {
                let high = i.max(j);
                let low = i.min(j);
                values[high * (high - 1) / 2 + low]
            };
            matrix.push(value);
        }
    }
    matrix
}

struct ParsedSections<'a> {
    headers: HashMap<&'a str, &'a str>,
    sections: HashMap<&'a str, Vec<&'a str>>,
}

impl<'a> ParsedSections<'a> {
    fn read(data: &'a str) -> Result<Self, InstanceError> {
        let mut result = Self {
            headers: HashMap::new(),
            sections: HashMap::new(),
        };
        let mut section: Option<&str> = None;
        let mut eof = false;
        for line in data.lines().map(str::trim).filter(|line| !line.is_empty()) {
            if eof {
                return Err(invalid("unexpected content after EOF"));
            }
            if line == "EOF" {
                eof = true;
            } else if line.ends_with("_SECTION") && !line.contains(':') {
                if result.sections.insert(line, Vec::new()).is_some() {
                    return Err(invalid(format!("duplicate section {line}")));
                }
                section = Some(line);
            } else if let Some(current) = section {
                result
                    .sections
                    .get_mut(current)
                    .expect("current section")
                    .push(line);
            } else if let Some((key, value)) = line.split_once(':') {
                if result.headers.insert(key.trim(), value.trim()).is_some() {
                    return Err(invalid(format!("duplicate header {key}")));
                }
            } else if result.headers.is_empty()
                && line.bytes().any(|byte| byte.is_ascii_alphabetic())
                && line
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_.".contains(&byte))
            {
                // Leuven1's published file has a bare name on the first line.
                result.headers.insert("NAME", line);
            } else {
                return Err(invalid(format!("invalid header {line}")));
            }
        }
        if !eof {
            return Err(invalid("missing EOF"));
        }
        Ok(result)
    }

    fn header(&self, name: &str) -> Result<&'a str, InstanceError> {
        self.headers
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("missing {name}")))
    }

    fn section(&self, name: &str) -> Result<&[&'a str], InstanceError> {
        self.sections
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("missing {name}")))
    }
}
