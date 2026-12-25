pub mod boolean_matrix_factorization;
pub mod concept_learning;
pub mod conceptual_clustering;
pub mod pattern_decision_tree;
pub mod rule_learning;

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};

use crate::circuit::circuit::{Circuit, ParameterSet};
use crate::circuit::node::{Node, NodeId, Threshold};
use crate::data::database::Database;
use crate::solvers::greedy::GreedyConfig;

/// The five learning problems of the paper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Problem {
    ConceptLearning,
    RuleLearning,
    PatternDecisionTree,
    ConceptualClustering,
    BooleanMatrixFactorization,
}

impl Problem {
    pub const ALL: [Problem; 5] = [
        Problem::ConceptLearning,
        Problem::RuleLearning,
        Problem::PatternDecisionTree,
        Problem::ConceptualClustering,
        Problem::BooleanMatrixFactorization,
    ];

    /// CLI name: `cl`, `rl`, `pdt`, `cc`, `bmf`.
    pub fn short_name(self) -> &'static str {
        match self {
            Problem::ConceptLearning => "cl",
            Problem::RuleLearning => "rl",
            Problem::PatternDecisionTree => "pdt",
            Problem::ConceptualClustering => "cc",
            Problem::BooleanMatrixFactorization => "bmf",
        }
    }

    /// Whether the problem learns from class labels.
    pub fn is_supervised(self) -> bool {
        matches!(
            self,
            Problem::ConceptLearning | Problem::RuleLearning | Problem::PatternDecisionTree
        )
    }

    /// Build the circuit for `database` with `k` patterns (rules, tree tests, clusters or
    /// factors). For PDT, `k` is the number of internal nodes, rounded up to a complete
    /// tree of depth ⌈log₂(k+1)⌉.
    ///
    /// # Errors
    /// Fails if `k == 0`, or for soft gates with BMF (which has no patterns to soften).
    pub fn build_circuit(self, database: &Database, k: usize, soft: bool) -> Result<Circuit> {
        if k == 0 {
            bail!("k must be at least 1");
        }
        let m = database.num_items();
        Ok(match (self, soft) {
            (Problem::ConceptLearning, false) => concept_learning::build_circuit(m, k),
            (Problem::ConceptLearning, true) => concept_learning::build_soft_circuit(m, k),
            (Problem::RuleLearning, false) => rule_learning::build_circuit(m, k),
            (Problem::RuleLearning, true) => rule_learning::build_soft_circuit(m, k),
            (Problem::PatternDecisionTree, false) => {
                pattern_decision_tree::build_circuit(m, pattern_decision_tree::depth_for_k(k))
            }
            (Problem::PatternDecisionTree, true) => {
                pattern_decision_tree::build_soft_circuit(m, pattern_decision_tree::depth_for_k(k))
            }
            (Problem::ConceptualClustering, false) => conceptual_clustering::build_circuit(m, k),
            (Problem::ConceptualClustering, true) => {
                conceptual_clustering::build_soft_circuit(m, k)
            }
            (Problem::BooleanMatrixFactorization, false) => {
                boolean_matrix_factorization::build_circuit(database.len(), m, k)
            }
            (Problem::BooleanMatrixFactorization, true) => {
                bail!("soft gates are not supported for BMF")
            }
        })
    }

    /// Greedy settings for this problem: all-ones start for CC/BMF, OR-root optimisation
    /// for the SelectableOr-rooted circuits (CL, RL, PDT).
    pub fn greedy_config(self) -> GreedyConfig {
        GreedyConfig {
            start_all_on: matches!(
                self,
                Problem::ConceptualClustering | Problem::BooleanMatrixFactorization
            ),
            or_root_optimisation: self.is_supervised(),
            time_limit: None,
            soft_alpha_one: true,
        }
    }
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

impl FromStr for Problem {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Problem::ALL
            .into_iter()
            .find(|p| p.short_name().eq_ignore_ascii_case(s))
            .ok_or_else(|| format!("unknown problem {:?} (expected cl, rl, pdt, cc or bmf)", s))
    }
}

/// A learned pattern: the items selected by a SelectableAnd or SoftGate node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    /// The pattern node.
    pub node: NodeId,
    /// Selected items (0-based), for inputs that are Input nodes.
    pub items: Vec<usize>,
    /// For soft patterns: the threshold α.
    pub threshold: Option<usize>,
}

/// All SelectableAnd / SoftGate patterns of the circuit, in NodeId order.
pub fn patterns(circuit: &Circuit, params: &ParameterSet) -> Vec<Pattern> {
    let selected = |ps: &[NodeId], inputs: &[NodeId]| -> Vec<usize> {
        ps.iter()
            .zip(inputs)
            .filter(|&(&p, _)| params.contains(p))
            .filter_map(|(_, &x)| match circuit.nodes[x] {
                Node::Input { item } => Some(item),
                _ => None,
            })
            .collect()
    };
    circuit
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(node, n)| match n {
            Node::SelectableAnd { params: ps, inputs } => Some(Pattern {
                node,
                items: selected(ps, inputs),
                threshold: None,
            }),
            Node::SoftGate {
                params: ps,
                inputs,
                threshold,
            } => Some(Pattern {
                node,
                items: selected(ps, inputs),
                threshold: Some(match threshold {
                    Threshold::Fixed(a) => *a,
                    Threshold::Learned(ts) => ts.iter().filter(|&&t| params.contains(t)).count(),
                }),
            }),
            _ => None,
        })
        .collect()
}

/// If the root is a SelectableOr over Param nodes: which of its params are on
/// (concept selectors for CL, rule labels for RL, leaf labels for PDT).
pub fn root_selection(circuit: &Circuit, params: &ParameterSet) -> Option<Vec<bool>> {
    match &circuit.nodes[circuit.root] {
        Node::SelectableOr { params: ps, .. } => {
            Some(ps.iter().map(|&p| params.contains(p)).collect())
        }
        _ => None,
    }
}

/// Human-readable description of a learned model.
pub fn describe(problem: Problem, circuit: &Circuit, params: &ParameterSet) -> Vec<String> {
    let fmt_items = |items: &[usize]| -> String {
        if items.is_empty() {
            "∅ (matches everything)".to_string()
        } else {
            let names: Vec<String> = items.iter().map(|i| format!("i{}", i)).collect();
            format!("{{{}}}", names.join(", "))
        }
    };
    let fmt_pattern = |p: &Pattern| -> String {
        match p.threshold {
            Some(a) => format!("at least {} of {}", a, fmt_items(&p.items)),
            None => fmt_items(&p.items),
        }
    };
    let pats = patterns(circuit, params);
    let sel = root_selection(circuit, params).unwrap_or_default();
    let label = |j: usize| {
        if sel.get(j).copied().unwrap_or(false) {
            1
        } else {
            0
        }
    };
    match problem {
        Problem::ConceptLearning => {
            let lines: Vec<String> = pats
                .iter()
                .enumerate()
                .filter(|(j, _)| label(*j) == 1)
                .map(|(j, p)| format!("concept {}: {}", j + 1, fmt_pattern(p)))
                .collect();
            if lines.is_empty() {
                vec!["no concept selected: always predicts 0".to_string()]
            } else {
                lines
            }
        }
        Problem::RuleLearning => {
            let mut lines: Vec<String> = pats
                .iter()
                .enumerate()
                .map(|(j, p)| format!("rule {}: if {} then {}", j + 1, fmt_pattern(p), label(j)))
                .collect();
            lines.push(format!("default: {}", label(pats.len())));
            lines
        }
        Problem::PatternDecisionTree => {
            let d = pattern_decision_tree::depth_for_k(pats.len());
            let mut lines: Vec<String> = pats
                .iter()
                .enumerate()
                .map(|(i, p)| format!("test {}: {}", i + 1, fmt_pattern(p)))
                .collect();
            for leaf in 0..sel.len() {
                let path: Vec<String> = pattern_decision_tree::leaf_path(d, leaf)
                    .into_iter()
                    .map(|(i, left)| format!("{}test {}", if left { "" } else { "¬" }, i + 1))
                    .collect();
                lines.push(format!(
                    "leaf {}: {} → {}",
                    leaf + 1,
                    path.join(" ∧ "),
                    label(leaf)
                ));
            }
            lines
        }
        Problem::ConceptualClustering => pats
            .iter()
            .enumerate()
            .map(|(j, p)| format!("cluster {}: {}", j + 1, fmt_pattern(p)))
            .collect(),
        Problem::BooleanMatrixFactorization => {
            boolean_matrix_factorization::factors(circuit, params)
                .iter()
                .enumerate()
                .map(|(j, f)| format!("factor {}: rows {:?} × cols {:?}", j + 1, f.rows, f.cols))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_problem_from_str_round_trip() {
        for p in Problem::ALL {
            assert_eq!(p.short_name().parse::<Problem>().unwrap(), p);
        }
        assert!("xyz".parse::<Problem>().is_err());
    }

    #[test]
    fn test_patterns_lists_selected_items() {
        let c = concept_learning::build_circuit(3, 2);
        let ps = c.param_node_ids();
        // Pattern 1 params are ps[0..3]; select items 0 and 2.
        let on = ParameterSet::from_ids([ps[0], ps[2]]);
        let pats = patterns(&c, &on);
        assert_eq!(pats.len(), 2);
        assert_eq!(pats[0].items, vec![0, 2]);
        assert!(pats[1].items.is_empty());
    }

    #[test]
    fn test_build_circuit_rejects_k_zero() {
        let db = Database::new();
        assert!(Problem::ConceptLearning
            .build_circuit(&db, 0, false)
            .is_err());
    }
}
