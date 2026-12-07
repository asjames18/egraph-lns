//! # `egraph-lns`
//!
//! Anytime Joint-Share Large Neighborhood Search (LNS) DAG extractor for e-graphs
//! serialized via [`egraph_serialize::EGraph`].
//!
//! ## Features
//! - **Zero `unsafe` code** and minimal dependencies (`egraph-serialize`, `indexmap`, `rustc-hash`).
//! - **Cycle-safe DAG extraction** supporting cyclic e-graphs and negative node costs.
//! - **Dual Steiner neighborhood operators** (`joint_share_pull` + `joint_share_evict`)
//!   coupled with a time-normalized discounted UCB1 ALNS bandit and Iterated Local Search (ILS).
//! - **Anytime time budget** (`budget_ms`): returns a verified acyclic extraction within the
//!   configured budget, matching or improving upon bottom-up and `faster-greedy-dag`.
//!
//! ## Example
//! ```no_run
//! use egraph_lns::{Extractor, JointShareLnsExtractor};
//! use egraph_serialize::EGraph;
//!
//! let egraph = EGraph::from_json_file("egraph.json").unwrap();
//! let extractor = JointShareLnsExtractor::with_budget_ms(50);
//! let result = extractor.extract(&egraph, &egraph.root_eclasses);
//! result.check(&egraph);
//! println!("DAG cost: {}", result.dag_cost(&egraph, &egraph.root_eclasses));
//! ```

#![forbid(unsafe_code)]

pub use egraph_serialize::{ClassId, EGraph, NodeId};
use indexmap::IndexMap;
use rustc_hash::FxHashSet;

pub mod joint_share_lns;
pub use joint_share_lns::JointShareLnsExtractor;

/// Trait matching `egraphs-good/extraction-gym`'s `Extractor` interface.
pub trait Extractor: Sync {
    /// Extract an acyclic DAG covering `roots` from `egraph`.
    fn extract(&self, egraph: &EGraph, roots: &[ClassId]) -> ExtractionResult;
}

/// Extracted mapping from each active [`ClassId`] to its chosen [`NodeId`].
#[derive(Default, Debug, Clone)]
pub struct ExtractionResult {
    pub choices: IndexMap<ClassId, NodeId>,
}

#[derive(Clone, Copy)]
enum VisitStatus {
    Doing,
    Done,
}

impl ExtractionResult {
    /// Record the chosen e-node for `class_id`.
    pub fn choose(&mut self, class_id: ClassId, node_id: NodeId) {
        self.choices.insert(class_id, node_id);
    }

    /// Verify completeness, class membership, and acyclicity on `egraph.root_eclasses`.
    ///
    /// Panics if any root or reachable dependency is missing, mismatched, or cyclic.
    pub fn check(&self, egraph: &EGraph) {
        assert!(
            !egraph.root_eclasses.is_empty(),
            "egraph must have at least one root e-class"
        );
        for cid in &egraph.root_eclasses {
            assert!(
                self.choices.contains_key(cid),
                "missing choice for root e-class {cid:?}"
            );
        }
        assert!(
            self.find_cycles(egraph, &egraph.root_eclasses).is_empty(),
            "extracted DAG contains a cycle"
        );
        for (cid, nid) in &self.choices {
            let node = &egraph[nid];
            assert!(
                node.eclass == *cid,
                "chosen node {nid:?} belongs to {:?}, not {cid:?}",
                node.eclass
            );
        }
        let mut todo: Vec<ClassId> = egraph.root_eclasses.clone();
        let mut visited: FxHashSet<ClassId> = FxHashSet::default();
        while let Some(cid) = todo.pop() {
            if !visited.insert(cid.clone()) {
                continue;
            }
            assert!(
                self.choices.contains_key(&cid),
                "missing choice for reachable e-class {cid:?}"
            );
            for child in &egraph[&self.choices[&cid]].children {
                todo.push(egraph.nid_to_cid(child).clone());
            }
        }
    }

    /// Return any e-classes participating in cycles reachable from `roots`.
    pub fn find_cycles(&self, egraph: &EGraph, roots: &[ClassId]) -> Vec<ClassId> {
        let mut status = IndexMap::<ClassId, VisitStatus>::default();
        let mut cycles = Vec::new();
        for root in roots {
            self.cycle_dfs(egraph, root, &mut status, &mut cycles);
        }
        cycles
    }

    fn cycle_dfs(
        &self,
        egraph: &EGraph,
        class_id: &ClassId,
        status: &mut IndexMap<ClassId, VisitStatus>,
        cycles: &mut Vec<ClassId>,
    ) {
        match status.get(class_id).copied() {
            Some(VisitStatus::Done) => {}
            Some(VisitStatus::Doing) => cycles.push(class_id.clone()),
            None => {
                status.insert(class_id.clone(), VisitStatus::Doing);
                let node = &egraph[&self.choices[class_id]];
                for child in &node.children {
                    let child_cid = egraph.nid_to_cid(child);
                    self.cycle_dfs(egraph, child_cid, status, cycles);
                }
                status.insert(class_id.clone(), VisitStatus::Done);
            }
        }
    }

    /// Compute the exact shared DAG cost of all unique e-classes reachable from `roots`.
    pub fn dag_cost(&self, egraph: &EGraph, roots: &[ClassId]) -> f64 {
        let mut costs: IndexMap<ClassId, f64> = IndexMap::new();
        let mut todo: Vec<ClassId> = roots.to_vec();
        while let Some(cid) = todo.pop() {
            let node = &egraph[&self.choices[&cid]];
            if costs.insert(cid, node.cost.into_inner()).is_some() {
                continue;
            }
            for child in &node.children {
                todo.push(egraph.nid_to_cid(child).clone());
            }
        }
        costs.values().sum()
    }
}

/// Convenience function to extract a DAG from `egraph` with a given time budget in milliseconds.
pub fn extract_dag(egraph: &EGraph, budget_ms: u64) -> ExtractionResult {
    JointShareLnsExtractor::with_budget_ms(budget_ms).extract(egraph, &egraph.root_eclasses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egraph_serialize::{Cost, Node};

    fn node(op: &str, children: Vec<&str>, eclass: &str, cost: f64) -> Node {
        Node {
            op: op.into(),
            children: children.into_iter().map(Into::into).collect(),
            eclass: eclass.into(),
            cost: Cost::new(cost).unwrap(),
        }
    }

    fn make_diamond_sharing_egraph() -> EGraph {
        // Root r can pick either:
        //  - unshared pair (cost 1 + a(5) + b(5) = 11)
        //  - shared diamond (cost 2 + x(3) + y(3) where both x and y share z(1): 2+3+3+1 = 9)
        let mut eg = EGraph::default();
        eg.add_node("z0", node("z", vec![], "z", 1.0));
        eg.add_node("x0", node("x", vec!["z0"], "x", 3.0));
        eg.add_node("y0", node("y", vec!["z0"], "y", 3.0));
        eg.add_node("a0", node("a", vec![], "a", 5.0));
        eg.add_node("b0", node("b", vec![], "b", 5.0));
        eg.add_node("r_unshared", node("pair", vec!["a0", "b0"], "r", 1.0));
        eg.add_node("r_shared", node("diamond", vec!["x0", "y0"], "r", 2.0));
        eg.root_eclasses = vec!["r".into()];
        eg
    }

    #[test]
    fn extracts_optimal_shared_diamond() {
        let eg = make_diamond_sharing_egraph();
        let res = extract_dag(&eg, 20);
        res.check(&eg);
        let cost = res.dag_cost(&eg, &eg.root_eclasses);
        assert!(
            (cost - 9.0).abs() < 1e-9,
            "expected shared DAG cost 9.0, got {cost}"
        );
    }

    #[test]
    fn handles_cyclic_egraph_safely() {
        let mut eg = EGraph::default();
        eg.add_node("leaf", node("const", vec![], "c0", 2.0));
        eg.add_node("cyc_0", node("f", vec!["cyc_1"], "c0", 0.1));
        eg.add_node("cyc_1", node("g", vec!["cyc_0"], "c1", 0.1));
        eg.root_eclasses = vec!["c0".into()];
        let res = extract_dag(&eg, 10);
        res.check(&eg);
        let cost = res.dag_cost(&eg, &eg.root_eclasses);
        assert!((cost - 2.0).abs() < 1e-9, "expected cost 2.0, got {cost}");
    }
}
