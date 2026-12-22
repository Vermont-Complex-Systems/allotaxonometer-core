use rustc_hash::FxHashMap;

use crate::helpers::tiedrank;
use crate::types::{InputSystem, MixedElements, MixedSystem};

/// Two systems merged into one vocabulary. Position `i` is the same word in
/// every list. Words are borrowed from the inputs, not copied.
pub struct MergedSystems<'a> {
    /// Words of system 1 in their original order, then those only in system 2.
    pub types: Vec<&'a str>,
    /// Counts are 0 for words missing from a system.
    pub counts1: Vec<f64>,
    pub counts2: Vec<f64>,
    pub ranks1: Vec<f64>,
    pub ranks2: Vec<f64>,
    /// Number of distinct words in each system, and in both.
    pub size1: usize,
    pub size2: usize,
    pub shared: usize,
}

/// Merge two systems and rank their words. If a word is repeated within a
/// system, its last count is used.
pub fn merge_systems<'a>(sys1: &'a InputSystem, sys2: &'a InputSystem) -> MergedSystems<'a> {
    let mut position: FxHashMap<&str, usize> = FxHashMap::default();
    position.reserve(sys1.types.len());
    let mut types: Vec<&str> = Vec::with_capacity(sys1.types.len());
    let mut counts1 = Vec::with_capacity(sys1.types.len());

    for (word, &count) in sys1.types.iter().zip(&sys1.counts) {
        let i = *position.entry(word).or_insert(types.len());
        if i == types.len() {
            types.push(word);
            counts1.push(count);
        } else {
            counts1[i] = count;
        }
    }

    let size1 = types.len();
    let mut counts2 = vec![0.0; size1];
    let mut is_shared = vec![false; size1];

    for (word, &count) in sys2.types.iter().zip(&sys2.counts) {
        let i = *position.entry(word).or_insert(types.len());
        if i == types.len() {
            types.push(word);
            counts1.push(0.0);
            counts2.push(count);
        } else {
            counts2[i] = count;
            if i < size1 {
                is_shared[i] = true;
            }
        }
    }
    drop(position);

    let shared = is_shared.iter().filter(|&&s| s).count();
    let size2 = types.len() - size1 + shared;
    let (ranks1, ranks2) = rayon::join(|| tiedrank(&counts1), || tiedrank(&counts2));

    MergedSystems { types, counts1, counts2, ranks1, ranks2, size1, size2, shared }
}

/// Combine two input systems into a unified representation.
/// This is the alpha-independent step — computes the union of types,
/// aligned counts/probs, and tied ranks.
pub fn comb_elems(sys1: &InputSystem, sys2: &InputSystem) -> MixedElements {
    let merged = merge_systems(sys1, sys2);
    let types: Vec<String> = merged.types.iter().map(|t| t.to_string()).collect();
    let total1: f64 = sys1.counts.iter().sum();
    let total2: f64 = sys2.counts.iter().sum();

    MixedElements {
        system1: mixed_system(types.clone(), merged.counts1, merged.ranks1, total1),
        system2: mixed_system(types, merged.counts2, merged.ranks2, total2),
    }
}

fn mixed_system(types: Vec<String>, counts: Vec<f64>, ranks: Vec<f64>, total: f64) -> MixedSystem {
    let prob = |count: &f64| if total > 0.0 { count / total } else { 0.0 };
    MixedSystem {
        totalunique: types.len(),
        probs: counts.iter().map(prob).collect(),
        types,
        counts,
        ranks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_comb_elems_basic() {
        let sys1 = InputSystem {
            types: vec!["a".into(), "b".into(), "c".into()],
            counts: vec![10.0, 5.0, 1.0],
        };
        let sys2 = InputSystem {
            types: vec!["b".into(), "c".into(), "d".into()],
            counts: vec![8.0, 3.0, 2.0],
        };

        let mixed = comb_elems(&sys1, &sys2);

        // Union should have 4 types: a, b, c, d
        assert_eq!(mixed.system1.types.len(), 4);
        assert_eq!(mixed.system2.types.len(), 4);
        assert_eq!(mixed.system1.totalunique, 4);

        // Check that 'a' has 0 count in system2
        let a_idx = mixed.system1.types.iter().position(|t| t == "a").unwrap();
        assert_eq!(mixed.system2.counts[a_idx], 0.0);

        // Check that 'd' has 0 count in system1
        let d_idx = mixed.system1.types.iter().position(|t| t == "d").unwrap();
        assert_eq!(mixed.system1.counts[d_idx], 0.0);
    }
}
