use rayon::prelude::*;

use crate::helpers::accurate_sum;
use crate::types::{MixedElements, RtdResult};

/// Divergence of each word (not normalized) for given inverse ranks and alpha.
fn div_elems(inv_r1: &[f64], inv_r2: &[f64], alpha: f64) -> Vec<f64> {
    let element = |(&r1, &r2): (&f64, &f64)| {
        if alpha == f64::INFINITY {
            if r1 == r2 { 0.0 } else { r1.max(r2) }
        } else if alpha == 0.0 {
            let x_max = (1.0 / r1).max(1.0 / r2);
            let x_min = (1.0 / r1).min(1.0 / r2);
            (x_max / x_min).ln()
        } else {
            ((alpha + 1.0) / alpha)
                * (r1.powf(alpha) - r2.powf(alpha)).abs().powf(1.0 / (alpha + 1.0))
        }
    };
    inv_r1.par_iter().zip(inv_r2).map(element).collect()
}

/// The largest total divergence possible: that of two systems with the same
/// sizes and ranks but no words in common.
fn norm_div_elems(
    counts1: &[f64],
    counts2: &[f64],
    inv_r1: &[f64],
    inv_r2: &[f64],
    alpha: f64,
) -> f64 {
    let n1 = counts1.iter().filter(|&&c| c > 0.0).count() as f64;
    let n2 = counts2.iter().filter(|&&c| c > 0.0).count() as f64;

    // Inverse rank a word gets in the system it is missing from.
    let inv_r1_disjoint = 1.0 / (n2 + n1 / 2.0);
    let inv_r2_disjoint = 1.0 / (n1 + n2 / 2.0);

    // Total over the words present in one system.
    let total = |counts: &[f64], inv_ranks: &[f64], inv_disjoint: f64| {
        let term = |inv_rank: f64| {
            if alpha == f64::INFINITY {
                inv_rank
            } else if alpha == 0.0 {
                (inv_rank / inv_disjoint).ln().abs()
            } else {
                (inv_rank.powf(alpha) - inv_disjoint.powf(alpha))
                    .abs()
                    .powf(1.0 / (alpha + 1.0))
            }
        };
        let terms: Vec<f64> = counts
            .par_iter()
            .zip(inv_ranks)
            .filter(|(&count, _)| count > 0.0)
            .map(|(_, &inv_rank)| term(inv_rank))
            .collect();
        accurate_sum(&terms)
    };

    let sum = total(counts1, inv_r1, inv_r2_disjoint) + total(counts2, inv_r2, inv_r1_disjoint);
    if alpha == f64::INFINITY || alpha == 0.0 {
        sum
    } else {
        ((alpha + 1.0) / alpha) * sum
    }
}

/// Rank-turbulence divergence from counts and inverse ranks, aligned by word.
pub fn divergence(
    counts1: &[f64],
    counts2: &[f64],
    inv_r1: &[f64],
    inv_r2: &[f64],
    alpha: f64,
) -> RtdResult {
    let normalization = norm_div_elems(counts1, counts2, inv_r1, inv_r2, alpha);
    let mut divergence_elements = div_elems(inv_r1, inv_r2, alpha);
    divergence_elements.par_iter_mut().for_each(|d| *d /= normalization);

    RtdResult {
        delta_sum: accurate_sum(&divergence_elements),
        divergence_elements,
        normalization,
    }
}

pub fn inverse_ranks(ranks: &[f64]) -> Vec<f64> {
    ranks.iter().map(|r| 1.0 / r).collect()
}

/// Precompute inverse ranks from mixed elements (call once, reuse across alphas).
pub fn precompute_inverse_ranks(mixed: &MixedElements) -> (Vec<f64>, Vec<f64>) {
    (inverse_ranks(&mixed.system1.ranks), inverse_ranks(&mixed.system2.ranks))
}

/// RTD with pre-computed inverse ranks (avoids recomputing per alpha).
pub fn rank_turbulence_divergence_with_inv(
    mixed: &MixedElements,
    inv_r1: &[f64],
    inv_r2: &[f64],
    alpha: f64,
) -> RtdResult {
    divergence(&mixed.system1.counts, &mixed.system2.counts, inv_r1, inv_r2, alpha)
}

/// Compute rank-turbulence divergence between two mixed systems.
pub fn rank_turbulence_divergence(mixed: &MixedElements, alpha: f64) -> RtdResult {
    let (inv_r1, inv_r2) = precompute_inverse_ranks(mixed);
    rank_turbulence_divergence_with_inv(mixed, &inv_r1, &inv_r2, alpha)
}

/// Compute rank-turbulence divergence for multiple alpha values.
/// Precomputes inverse ranks once, then parallelizes per-alpha work with Rayon.
pub fn rank_turbulence_divergence_multi_alpha(
    mixed: &MixedElements,
    alphas: &[f64],
) -> Vec<(f64, RtdResult)> {
    let (inv_r1, inv_r2) = precompute_inverse_ranks(mixed);
    alphas
        .par_iter()
        .map(|&alpha| {
            let rtd = rank_turbulence_divergence_with_inv(mixed, &inv_r1, &inv_r2, alpha);
            (alpha, rtd)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_div_elems_infinity() {
        let inv_r1 = vec![1.0, 0.5, 0.33];
        let inv_r2 = vec![1.0, 0.33, 0.5];
        let result = div_elems(&inv_r1, &inv_r2, f64::INFINITY);

        assert_eq!(result[0], 0.0);
        assert_eq!(result[1], 0.5);
        assert_eq!(result[2], 0.5);
    }

    #[test]
    fn test_div_elems_alpha_1() {
        let inv_r1 = vec![1.0, 0.5];
        let inv_r2 = vec![0.5, 1.0];
        let result = div_elems(&inv_r1, &inv_r2, 1.0);

        // (2/1) * |1^1 - 0.5^1|^(1/2) = 2 * 0.5^0.5 = 2 * 0.7071 ≈ 1.4142
        assert!((result[0] - 2.0 * 0.5_f64.sqrt()).abs() < 1e-10);
    }
}
