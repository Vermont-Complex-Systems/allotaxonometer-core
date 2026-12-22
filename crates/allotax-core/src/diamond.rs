use std::collections::HashMap;

use crate::helpers::matlab_sort;
use crate::types::{DiamondCell, DiamondResult, MixedElements, MixedSystem, RtdResult};

const CELL_LENGTH: f64 = 1.0 / 15.0;

/// Diamond grid position of a rank: 15 cells per power of 10.
pub(crate) fn rank2coord(rank: f64) -> i32 {
    (rank.log10() / CELL_LENGTH).floor() as i32
}

pub(crate) fn side_of_diamond(x: i32, y: i32) -> &'static str {
    if x - y <= 0 { "right" } else { "left" }
}

/// Number of cells along one side of the grid, and the log10 of the largest
/// rank, rounded up so the axis labels land on whole powers of 10. Without the
/// rounding, the diamond looks tighter and more off-diagonal than it should.
pub(crate) fn grid_size(ranks1: &[f64], ranks2: &[f64]) -> (i32, f64) {
    let max_rank = ranks1.iter().chain(ranks2).copied().fold(0.0, f64::max);
    let maxlog10 = max_rank.log10().ceil().max(1.0);
    let ncells = (maxlog10 / CELL_LENGTH).floor() as i32 + 1;
    (ncells, maxlog10)
}

/// Compute diamond counts from mixed elements.
/// Also reorders mixed elements by divergence contribution (descending).
pub fn diamond_count(mixed: &MixedElements, rtd: &RtdResult) -> DiamondResult {
    let deltas = &rtd.divergence_elements;

    // Sort by divergence (descending) to get reordering indices
    let (_sorted_vals, indices) = matlab_sort(deltas, true);

    let len = indices.len();

    // Reorder everything by divergence contribution
    let mut reordered_deltas = Vec::with_capacity(len);
    let mut types = Vec::with_capacity(len);
    let mut counts1 = Vec::with_capacity(len);
    let mut counts2 = Vec::with_capacity(len);
    let mut ranks1 = Vec::with_capacity(len);
    let mut ranks2 = Vec::with_capacity(len);
    let mut probs1 = Vec::with_capacity(len);
    let mut probs2 = Vec::with_capacity(len);

    for &idx in &indices {
        reordered_deltas.push(deltas[idx]);
        types.push(mixed.system1.types[idx].clone());
        counts1.push(mixed.system1.counts[idx]);
        counts2.push(mixed.system2.counts[idx]);
        ranks1.push(mixed.system1.ranks[idx]);
        ranks2.push(mixed.system2.ranks[idx]);
        probs1.push(mixed.system1.probs[idx]);
        probs2.push(mixed.system2.probs[idx]);
    }

    // Compute deltas_loss for max_delta_loss
    let mut max_delta_loss = f64::NEG_INFINITY;
    for i in 0..len {
        let d = if ranks1[i] > ranks2[i] {
            -1.0
        } else {
            reordered_deltas[i]
        };
        if d > max_delta_loss {
            max_delta_loss = d;
        }
    }

    let (ncells, maxlog10) = grid_size(&ranks1, &ranks2);

    // Build reordered mixed elements
    let reordered_mixed = MixedElements {
        system1: MixedSystem {
            types: types.clone(),
            counts: counts1,
            probs: probs1,
            ranks: ranks1,
            totalunique: len,
        },
        system2: MixedSystem {
            types,
            counts: counts2,
            probs: probs2,
            ranks: ranks2,
            totalunique: len,
        },
    };

    // Group items by coordinate
    let mut coord_groups: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for i in 0..len {
        let x = rank2coord(reordered_mixed.system2.ranks[i]);
        let y = rank2coord(reordered_mixed.system1.ranks[i]);
        coord_groups.entry((x, y)).or_default().push(i);
    }

    // Build cell grid — only non-empty cells (empty cells are never used)
    let mut counts = Vec::with_capacity(coord_groups.len());
    for (&(i, j), items) in &coord_groups {
        let which_sys = side_of_diamond(i, j);
        let first = items[0];
        let rank_str = format!(
            "({}, {})",
            reordered_mixed.system1.ranks[first],
            reordered_mixed.system2.ranks[first]
        );

        let rank_l_vals: Vec<f64> =
            items.iter().map(|&idx| reordered_mixed.system1.ranks[idx]).collect();
        let rank_r_vals: Vec<f64> =
            items.iter().map(|&idx| reordered_mixed.system2.ranks[idx]).collect();

        let min_l = rank_l_vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_l = rank_l_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_r = rank_r_vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_r = rank_r_vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

        let types_str: String = items
            .iter()
            .map(|&idx| reordered_mixed.system1.types[idx].as_str())
            .collect::<Vec<_>>()
            .join(", ");

        counts.push(DiamondCell {
            x1: i,
            y1: j,
            coord_on_diag: (j + i) as f64 / 2.0,
            cos_dist: ((i - j) * (i - j)) as f64,
            rank: rank_str,
            rank_l: vec![min_l, max_l],
            rank_r: vec![min_r, max_r],
            value: items.len(),
            types: types_str,
            which_sys: which_sys.to_string(),
        });
    }

    DiamondResult {
        counts,
        deltas: reordered_deltas,
        max_delta_loss,
        mixed_elements: reordered_mixed,
        ncells,
        maxlog10,
    }
}
