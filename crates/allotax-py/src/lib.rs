use pyo3::prelude::*;

use ::allotax_core as core;
use core::InputSystem;

/// Convert an InputSystem from Python dicts with "types" and "counts" keys.
fn parse_system(obj: &Bound<'_, PyAny>) -> PyResult<InputSystem> {
    let types: Vec<String> = obj.get_item("types")?.extract()?;
    let counts: Vec<f64> = obj.get_item("counts")?.extract()?;
    Ok(InputSystem { types, counts })
}

/// Serialize any serde-serializable struct to a Python dict.
fn to_py_dict<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<PyObject> {
    let json_str = serde_json::to_string(value)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
    let json_mod = py.import("json")?;
    let result = json_mod.call_method1("loads", (json_str,))?;
    Ok(result.into())
}

/// Compute allotaxonometer for a single alpha value.
/// Returns lean display data (no intermediate computation arrays).
///
/// Args:
///     system1: dict with "types" (list[str]) and "counts" (list[float])
///     system2: dict with "types" (list[str]) and "counts" (list[float])
///     alpha: float (divergence parameter)
///     wordshift_limit: int, optional (max wordshift entries; default 200, 0 = no limit)
///
/// Returns:
///     dict with keys: normalization, diamond_counts, max_delta_loss, wordshift, balance, alpha
#[pyfunction]
#[pyo3(signature = (system1, system2, alpha, wordshift_limit=200))]
fn compute_allotax(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alpha: f64,
    wordshift_limit: usize,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let result = py.allow_threads(|| {
        core::compute_allotax_display(&sys1, &sys2, alpha, wordshift_limit)
    });
    to_py_dict(py, &result)
}

/// Compute allotaxonometer for a single alpha, returning the full result
/// including intermediate data (mixed_elements, divergence_elements, deltas, etc.).
///
/// Args:
///     system1: dict with "types" (list[str]) and "counts" (list[float])
///     system2: dict with "types" (list[str]) and "counts" (list[float])
///     alpha: float (divergence parameter)
///
/// Returns:
///     dict with keys: mixed_elements, rtd, diamond, wordshift, balance, alpha
#[pyfunction]
fn compute_allotax_full(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let result = core::compute_allotax(&sys1, &sys2, alpha);
    to_py_dict(py, &result)
}

/// Compute allotaxonometer for multiple alpha values.
/// Returns lean display data. Shares the alpha-independent step (comb_elems) across all alphas.
///
/// Args:
///     system1: dict with "types" and "counts"
///     system2: dict with "types" and "counts"
///     alphas: list[float]
///     wordshift_limit: int, optional (max wordshift entries per alpha; default 200, 0 = no limit)
///
/// Returns:
///     dict with keys: balance, alpha_results
#[pyfunction]
#[pyo3(signature = (system1, system2, alphas, wordshift_limit=200))]
fn compute_allotax_multi_alpha(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alphas: Vec<f64>,
    wordshift_limit: usize,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let result = py.allow_threads(|| {
        core::compute_allotax_multi_alpha_display(&sys1, &sys2, &alphas, wordshift_limit)
    });
    to_py_dict(py, &result)
}

/// Compute allotaxonometer for multiple alphas, returning the full result.
///
/// Args:
///     system1: dict with "types" and "counts"
///     system2: dict with "types" and "counts"
///     alphas: list[float]
///
/// Returns:
///     dict with keys: mixed_elements, balance, alpha_results
#[pyfunction]
fn compute_allotax_multi_alpha_full(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alphas: Vec<f64>,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let result = core::compute_allotax_multi_alpha(&sys1, &sys2, &alphas);
    to_py_dict(py, &result)
}

/// Per-term RTD entry with structured fields.
#[derive(serde::Serialize)]
struct RtdEntry {
    #[serde(rename = "type")]
    type_label: String,
    rank1: f64,
    rank2: f64,
    divergence: f64,
}

/// Full RTD result: per-term entries + summary stats.
#[derive(serde::Serialize)]
struct RtdWordshiftResult {
    wordshift: Vec<RtdEntry>,
    normalization: f64,
    delta_sum: f64,
}

/// Per-alpha RTD result with wordshift entries.
#[derive(serde::Serialize)]
struct AlphaRtdSlice {
    alpha: f64,
    wordshift: Vec<RtdEntry>,
    normalization: f64,
    delta_sum: f64,
}

/// Multi-alpha RTD result.
#[derive(serde::Serialize)]
struct MultiAlphaRtdResult {
    alpha_results: Vec<AlphaRtdSlice>,
}

/// The `limit` most divergent words (0 = all), with the divergence negative
/// when the word is more prominent in system 1.
fn rtd_entries(merged: &core::MergedSystems, divergences: &[f64], limit: usize) -> Vec<RtdEntry> {
    let order = core::helpers::order_descending(divergences);
    let limit = if limit == 0 { order.len() } else { limit };
    order
        .into_iter()
        .take(limit)
        .map(|i| {
            let (rank1, rank2) = (merged.ranks1[i], merged.ranks2[i]);
            RtdEntry {
                type_label: merged.types[i].to_string(),
                rank1,
                rank2,
                divergence: if rank1 < rank2 { -divergences[i] } else { divergences[i] },
            }
        })
        .collect()
}

/// RTD for each alpha, merging the two systems only once.
fn rtd_slices(sys1: &InputSystem, sys2: &InputSystem, alphas: &[f64], limit: usize) -> Vec<AlphaRtdSlice> {
    let merged = core::merge_systems(sys1, sys2);
    let inv_r1 = core::rtd::inverse_ranks(&merged.ranks1);
    let inv_r2 = core::rtd::inverse_ranks(&merged.ranks2);

    alphas
        .iter()
        .map(|&alpha| {
            let rtd = core::rtd::divergence(&merged.counts1, &merged.counts2, &inv_r1, &inv_r2, alpha);
            AlphaRtdSlice {
                alpha,
                wordshift: rtd_entries(&merged, &rtd.divergence_elements, limit),
                normalization: rtd.normalization,
                delta_sum: rtd.delta_sum,
            }
        })
        .collect()
}

/// Compute rank-turbulence divergence between two systems.
///
/// Takes two systems (dicts with "types" and "counts"), properly merges
/// their vocabularies via comb_elems, computes RTD, and returns per-term
/// signed divergence with ranks.
///
/// Args:
///     system1: dict with "types" (list[str]) and "counts" (list[float])
///     system2: dict with "types" (list[str]) and "counts" (list[float])
///     alpha: float (divergence parameter)
///     limit: int, optional (max entries to return; default 0 = no limit)
///
/// Returns:
///     dict with keys:
///       - wordshift: list of {type, rank1, rank2, divergence}
///       - normalization: float
///       - delta_sum: float
#[pyfunction]
#[pyo3(signature = (system1, system2, alpha, limit=0))]
fn rank_turbulence_divergence(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alpha: f64,
    limit: usize,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let slice = py.allow_threads(|| rtd_slices(&sys1, &sys2, &[alpha], limit).remove(0));
    let result = RtdWordshiftResult {
        wordshift: slice.wordshift,
        normalization: slice.normalization,
        delta_sum: slice.delta_sum,
    };
    to_py_dict(py, &result)
}

/// Compute rank-turbulence divergence for multiple alpha values.
/// Shares vocabulary merging and inverse rank precomputation across all alphas.
/// The work within each alpha runs in parallel.
///
/// Args:
///     system1: dict with "types" (list[str]) and "counts" (list[float])
///     system2: dict with "types" (list[str]) and "counts" (list[float])
///     alphas: list[float] (divergence parameters)
///     limit: int, optional (max entries per alpha; default 0 = no limit)
///
/// Returns:
///     dict with keys:
///       - alpha_results: list of {alpha, wordshift, normalization, delta_sum}
#[pyfunction]
#[pyo3(signature = (system1, system2, alphas, limit=0))]
fn rank_turbulence_divergence_multi_alpha(
    py: Python<'_>,
    system1: &Bound<'_, PyAny>,
    system2: &Bound<'_, PyAny>,
    alphas: Vec<f64>,
    limit: usize,
) -> PyResult<PyObject> {
    let sys1 = parse_system(system1)?;
    let sys2 = parse_system(system2)?;
    let alpha_results = py.allow_threads(|| rtd_slices(&sys1, &sys2, &alphas, limit));
    to_py_dict(py, &MultiAlphaRtdResult { alpha_results })
}

/// Python module: `import allotax`
#[pymodule]
fn allotax(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_allotax, m)?)?;
    m.add_function(wrap_pyfunction!(compute_allotax_full, m)?)?;
    m.add_function(wrap_pyfunction!(compute_allotax_multi_alpha, m)?)?;
    m.add_function(wrap_pyfunction!(compute_allotax_multi_alpha_full, m)?)?;
    m.add_function(wrap_pyfunction!(rank_turbulence_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(rank_turbulence_divergence_multi_alpha, m)?)?;
    Ok(())
}
