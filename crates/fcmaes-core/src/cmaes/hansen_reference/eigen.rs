// SPDX-License-Identifier: Apache-2.0
// Copyright 1996, 2003, 2007, 2013 Nikolaus Hansen.
// Rust adaptation of c-cmaes's symmetric eigenbasis calculation.
// The reference Householder and QL routines were adapted from JAMA.

/// Diagonalize a symmetric matrix in place. On return its columns are the
/// eigenvectors and the supplied diagonal has the ascending eigenvalues.
/// The reduction and ordering preserve the reference sampling orientation.
pub(super) fn decompose(matrix: &mut [Vec<f64>], diagonal: &mut [f64], off: &mut [f64]) -> bool {
    tridiagonalize(matrix, diagonal, off);
    diagonalize_tridiagonal(matrix, diagonal, off)
}

// Indexing makes the overlapping matrix operations and their order explicit.
#[allow(clippy::needless_range_loop)]
fn tridiagonalize(matrix: &mut [Vec<f64>], diagonal: &mut [f64], off: &mut [f64]) {
    let last = matrix.len() - 1;
    diagonal.copy_from_slice(&matrix[last]);
    for i in (1..=last).rev() {
        let scale = diagonal[..i].iter().fold(0.0, |sum, &x| sum + x.abs());
        let mut norm_sq = 0.0;
        if scale == 0.0 {
            off[i] = diagonal[i - 1];
            for j in 0..i {
                diagonal[j] = matrix[i - 1][j];
                matrix[i][j] = 0.0;
                matrix[j][i] = 0.0;
            }
        } else {
            for x in &mut diagonal[..i] {
                *x /= scale;
                norm_sq += *x * *x;
            }
            let tail = diagonal[i - 1];
            let mut norm = norm_sq.sqrt();
            if tail > 0.0 {
                norm = -norm;
            }
            off[i] = scale * norm;
            norm_sq -= tail * norm;
            diagonal[i - 1] = tail - norm;
            off[..i].fill(0.0);
            for j in 0..i {
                let x = diagonal[j];
                matrix[j][i] = x;
                let mut product = off[j] + matrix[j][j] * x;
                for k in j + 1..i {
                    product += matrix[k][j] * diagonal[k];
                    off[k] += matrix[k][j] * x;
                }
                off[j] = product;
            }
            let mut inner = 0.0;
            for j in 0..i {
                off[j] /= norm_sq;
                inner += off[j] * diagonal[j];
            }
            let correction = inner / (norm_sq + norm_sq);
            for j in 0..i {
                off[j] -= correction * diagonal[j];
            }
            for j in 0..i {
                let x = diagonal[j];
                let y = off[j];
                for k in j..i {
                    matrix[k][j] -= x * off[k] + y * diagonal[k];
                }
                diagonal[j] = matrix[i - 1][j];
                matrix[i][j] = 0.0;
            }
        }
        diagonal[i] = norm_sq;
    }

    for i in 0..last {
        matrix[last][i] = matrix[i][i];
        matrix[i][i] = 1.0;
        let norm_sq = diagonal[i + 1];
        if norm_sq != 0.0 {
            for k in 0..=i {
                diagonal[k] = matrix[k][i + 1] / norm_sq;
            }
            for j in 0..=i {
                let mut projection = 0.0;
                for row in &matrix[..=i] {
                    projection += row[i + 1] * row[j];
                }
                for k in 0..=i {
                    matrix[k][j] -= projection * diagonal[k];
                }
            }
        }
        for row in &mut matrix[..=i] {
            row[i + 1] = 0.0;
        }
    }
    diagonal.copy_from_slice(&matrix[last]);
    matrix[last].fill(0.0);
    matrix[last][last] = 1.0;
    off[0] = 0.0;
}

fn scaled_hypot(a: f64, b: f64) -> f64 {
    if a.abs() > b.abs() {
        let ratio = b / a;
        a.abs() * (1.0 + ratio * ratio).sqrt()
    } else if b != 0.0 {
        let ratio = a / b;
        b.abs() * (1.0 + ratio * ratio).sqrt()
    } else {
        0.0
    }
}

fn diagonalize_tridiagonal(matrix: &mut [Vec<f64>], diagonal: &mut [f64], off: &mut [f64]) -> bool {
    let n = matrix.len();
    off.copy_within(1.., 0);
    off[n - 1] = 0.0;
    let mut shift = 0.0;
    let mut scale: f64 = 0.0;
    for left in 0..n {
        scale = scale.max(diagonal[left].abs() + off[left].abs());
        let threshold = 2.22e-16 * scale;
        let Some(right) = (left..n).find(|&i| off[i].abs() <= threshold) else {
            return false;
        };
        if right > left {
            let mut converged = false;
            for _ in 0..128 {
                let first = diagonal[left];
                let mut p = (diagonal[left + 1] - first) / (2.0 * off[left]);
                let mut radius = scaled_hypot(p, 1.0);
                if p < 0.0 {
                    radius = -radius;
                }
                diagonal[left] = off[left] / (p + radius);
                diagonal[left + 1] = off[left] * (p + radius);
                let shifted_next = diagonal[left + 1];
                let displacement = first - diagonal[left];
                for value in &mut diagonal[left + 2..] {
                    *value -= displacement;
                }
                shift += displacement;

                p = diagonal[right];
                let (mut cos, mut previous_cos, mut twice_previous_cos) = (1.0, 1.0, 1.0);
                let (mut sin, mut previous_sin) = (0.0, 0.0);
                let next_off = off[left + 1];
                for i in (left..right).rev() {
                    twice_previous_cos = previous_cos;
                    previous_cos = cos;
                    previous_sin = sin;
                    let g = cos * off[i];
                    let h = cos * p;
                    radius = scaled_hypot(p, off[i]);
                    off[i + 1] = sin * radius;
                    sin = off[i] / radius;
                    cos = p / radius;
                    p = cos * diagonal[i] - sin * g;
                    diagonal[i + 1] = h + sin * (cos * g + sin * diagonal[i]);
                    for row in matrix.iter_mut() {
                        let h = row[i + 1];
                        row[i + 1] = sin * row[i] + cos * h;
                        row[i] = cos * row[i] - sin * h;
                    }
                }
                p = -sin * previous_sin * twice_previous_cos * next_off * off[left] / shifted_next;
                off[left] = sin * p;
                diagonal[left] = cos * p;
                if off[left].abs() <= threshold {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return false;
            }
        }
        diagonal[left] += shift;
        off[left] = 0.0;
    }

    for i in 0..n - 1 {
        let mut smallest = i;
        for j in i + 1..n {
            if diagonal[j] < diagonal[smallest] {
                smallest = j;
            }
        }
        if smallest != i {
            diagonal.swap(i, smallest);
            for row in matrix.iter_mut() {
                row.swap(i, smallest);
            }
        }
    }
    diagonal.iter().all(|d| d.is_finite() && *d > 0.0)
}
