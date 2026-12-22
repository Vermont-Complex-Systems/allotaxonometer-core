//! The chart pipeline: computes only what is drawn.
//!
//! `compute_allotax` returns every intermediate list. On millions of words, most
//! of its time goes into building text that charts never show, so here words are
//! borrowed from the input and text is built only for the entries we return.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::balance::balance_from_sizes;
use crate::combine::{merge_systems, MergedSystems};
use crate::diamond::{grid_size, rank2coord, side_of_diamond};
use crate::helpers::order_descending;
use crate::rtd::{divergence, inverse_ranks};
use crate::types::*;
use crate::wordshift::wordshift_label;

/// Words listed per diamond cell (the frontend shows the first 8).
const TYPES_PER_CELL: usize = 10;

/// Chart data for one alpha. `wordshift_limit`: 0 means no limit.
pub fn compute_allotax_display(
    system1: &InputSystem,
    system2: &InputSystem,
    alpha: f64,
    wordshift_limit: usize,
) -> AllotaxDisplayResult {
    let mut result = compute_allotax_multi_alpha_display(system1, system2, &[alpha], wordshift_limit);
    let slice = result.alpha_results.remove(0);
    AllotaxDisplayResult {
        normalization: slice.normalization,
        delta_sum: slice.delta_sum,
        diamond_counts: slice.diamond_counts,
        max_delta_loss: slice.max_delta_loss,
        wordshift: slice.wordshift,
        balance: result.balance,
        alpha,
        ncells: slice.ncells,
        maxlog10: slice.maxlog10,
    }
}

/// Chart data for several alphas, merging the two systems only once.
pub fn compute_allotax_multi_alpha_display(
    system1: &InputSystem,
    system2: &InputSystem,
    alphas: &[f64],
    wordshift_limit: usize,
) -> MultiAlphaDisplayResult {
    let merged = merge_systems(system1, system2);
    let inv_r1 = inverse_ranks(&merged.ranks1);
    let inv_r2 = inverse_ranks(&merged.ranks2);

    let alpha_results = alphas
        .par_iter()
        .map(|&alpha| {
            let rtd = divergence(&merged.counts1, &merged.counts2, &inv_r1, &inv_r2, alpha);
            alpha_slice(&merged, &rtd, alpha, wordshift_limit)
        })
        .collect();

    MultiAlphaDisplayResult {
        balance: balance_from_sizes(merged.size1, merged.size2, merged.shared),
        alpha_results,
    }
}

fn alpha_slice(
    merged: &MergedSystems,
    rtd: &RtdResult,
    alpha: f64,
    wordshift_limit: usize,
) -> AlphaDisplaySlice {
    let deltas = &rtd.divergence_elements;
    let order = order_descending(deltas);
    let (ncells, maxlog10) = grid_size(&merged.ranks1, &merged.ranks2);

    AlphaDisplaySlice {
        alpha,
        normalization: rtd.normalization,
        delta_sum: rtd.delta_sum,
        diamond_counts: diamond_cells(merged, &order),
        max_delta_loss: max_delta_loss(merged, deltas),
        wordshift: wordshift(merged, deltas, &order, wordshift_limit),
        ncells,
        maxlog10,
    }
}

/// Group words into diamond cells, listing the most divergent words first.
fn diamond_cells(merged: &MergedSystems, order: &[usize]) -> Vec<DisplayDiamondCell> {
    struct Cell<'a> {
        value: usize,
        max_rank: f64,
        types: Vec<&'a str>,
    }

    // A BTreeMap keeps the cells in the same order on every run.
    let mut cells: BTreeMap<(i32, i32), Cell> = BTreeMap::new();
    for &i in order {
        let position = (rank2coord(merged.ranks2[i]), rank2coord(merged.ranks1[i]));
        let cell = cells.entry(position).or_insert(Cell {
            value: 0,
            max_rank: 0.0,
            types: vec![],
        });
        cell.value += 1;
        cell.max_rank = cell.max_rank.max(merged.ranks1[i]);
        if cell.types.len() < TYPES_PER_CELL {
            cell.types.push(merged.types[i]);
        }
    }

    cells
        .into_iter()
        .map(|((x1, y1), cell)| DisplayDiamondCell {
            x1,
            y1,
            value: cell.value,
            types: cell.types.join(", "),
            which_sys: side_of_diamond(x1, y1).to_string(),
            coord_on_diag: (x1 + y1) as f64 / 2.0,
            cos_dist: ((x1 - y1) * (x1 - y1)) as f64,
            max_rank: cell.max_rank,
        })
        .collect()
}

/// The most divergent words, negative when more prominent in system 1.
fn wordshift(
    merged: &MergedSystems,
    deltas: &[f64],
    order: &[usize],
    limit: usize,
) -> Vec<DisplayWordshiftEntry> {
    let limit = if limit == 0 { order.len() } else { limit };
    order
        .iter()
        .take(limit)
        .map(|&i| {
            let (rank1, rank2) = (merged.ranks1[i], merged.ranks2[i]);
            DisplayWordshiftEntry {
                type_label: wordshift_label(merged.types[i], rank1, rank2),
                metric: if rank1 < rank2 { -deltas[i] } else { deltas[i] },
            }
        })
        .collect()
}

/// Largest divergence among words at least as prominent in system 1.
fn max_delta_loss(merged: &MergedSystems, deltas: &[f64]) -> f64 {
    (0..deltas.len())
        .map(|i| if merged.ranks1[i] > merged.ranks2[i] { -1.0 } else { deltas[i] })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compute_allotax, compute_allotax_multi_alpha};

    /// Overlapping systems with many tied counts, repeated words, and a
    /// word that is only in one system.
    fn systems() -> (InputSystem, InputSystem) {
        let system = |range: std::ops::Range<usize>, scale: f64| InputSystem {
            types: range.clone().map(|i| format!("w{i}")).chain(["w300".into()]).collect(),
            counts: range.map(|i| (scale / (1 + i % 700) as f64).ceil()).chain([5.0]).collect(),
        };
        (system(0..2000, 900.0), system(250..3000, 400.0))
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-12 * a.abs().max(b.abs()), "{a} != {b}");
    }

    fn assert_same_chart(lean: &AlphaDisplaySlice, full: &AlphaDisplaySlice) {
        assert_close(lean.normalization, full.normalization);
        assert_close(lean.delta_sum, full.delta_sum);
        assert_close(lean.max_delta_loss, full.max_delta_loss);
        assert_eq!((lean.ncells, lean.maxlog10), (full.ncells, full.maxlog10));

        assert_eq!(lean.wordshift.len(), full.wordshift.len());
        for (a, b) in lean.wordshift.iter().zip(&full.wordshift) {
            assert_eq!(a.type_label, b.type_label);
            assert_close(a.metric, b.metric);
        }

        let mut full_cells = full.diamond_counts.clone();
        full_cells.sort_by_key(|c| (c.x1, c.y1));
        assert_eq!(
            serde_json::to_string(&lean.diamond_counts).unwrap(),
            serde_json::to_string(&full_cells).unwrap(),
        );
    }

    #[test]
    fn matches_the_full_pipeline() {
        let (sys1, sys2) = systems();
        let alphas = [0.0, 0.17, 1.0 / 3.0, 1.0, 5.0, f64::INFINITY];
        for limit in [0, 30] {
            let lean = compute_allotax_multi_alpha_display(&sys1, &sys2, &alphas, limit);
            let full = compute_allotax_multi_alpha(&sys1, &sys2, &alphas).to_display(limit);
            for (a, b) in lean.alpha_results.iter().zip(&full.alpha_results) {
                assert_same_chart(a, b);
            }
            for (a, b) in lean.balance.iter().zip(&full.balance) {
                assert_eq!((&a.y_coord, a.frequency), (&b.y_coord, b.frequency));
            }
        }
    }

    #[test]
    fn single_alpha_matches_the_full_pipeline() {
        let (sys1, sys2) = systems();
        let lean = compute_allotax_display(&sys1, &sys2, 0.17, 30);
        let full = compute_allotax(&sys1, &sys2, 0.17).to_display(30);
        assert_close(lean.normalization, full.normalization);
        assert_eq!(lean.wordshift.len(), 30);
        assert_eq!(lean.diamond_counts.len(), full.diamond_counts.len());
    }

    #[test]
    fn same_output_on_every_run() {
        let (sys1, sys2) = systems();
        let run = || serde_json::to_string(&compute_allotax_display(&sys1, &sys2, 0.17, 0)).unwrap();
        assert_eq!(run(), run());
    }

    #[test]
    fn words_containing_commas_stay_whole() {
        let sys = InputSystem { types: vec![",".into(), "1,000".into()], counts: vec![1.0, 1.0] };
        let cells = compute_allotax_display(&sys, &sys, 1.0, 0).diamond_counts;
        assert_eq!(cells[0].types, ",, 1,000");
    }
}
