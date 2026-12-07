//! Joint-Share-LNS (v3): High-performance anytime e-graph DAG extractor.
//!
//! Combines:
//! - Cycle-safe bottom-up seeding & fanout-discounted iterated reweighted bottom-up (`irw-bu`)
//! - Zero-allocation generation-stamped exact DAG-cost delta evaluation with O(deg) topo pruning
//!   and induced-subgraph cycle checking on newly activated e-classes
//! - Dual Steiner neighborhood operators: `joint_share_pull` (introduce shared subexpressions)
//!   and `joint_share_evict` (evict shared positive-cost subexpressions)
//! - Adaptive Large Neighborhood Search (ALNS) via a time-normalized discounted UCB1 operator
//!   bandit (`irw-bu`, `evict-ruin`, `random-ruin`, plus `deficit-pull` for negative-cost graphs),
//!   Iterated Local Search (ILS) trajectory acceptance, and adaptive exponential-backoff eviction.

use super::*;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const NONE: usize = usize::MAX;

/// Standalone `Extractor` implementation matching `egraphs-good/extraction-gym`.
#[derive(Debug, Clone, Copy)]
pub struct JointShareLnsExtractor {
    pub budget_ms: u64,
    pub seed: u64,
    pub max_iters: Option<usize>,
}

impl Default for JointShareLnsExtractor {
    fn default() -> Self {
        Self {
            budget_ms: 50,
            seed: 42,
            max_iters: None,
        }
    }
}

impl JointShareLnsExtractor {
    pub const fn with_budget_ms(budget_ms: u64) -> Self {
        Self {
            budget_ms,
            seed: 42,
            max_iters: None,
        }
    }

    pub const fn with_budget_and_seed(budget_ms: u64, seed: u64) -> Self {
        Self {
            budget_ms,
            seed,
            max_iters: None,
        }
    }

    pub const fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = Some(max_iters);
        self
    }
}

impl Extractor for JointShareLnsExtractor {
    fn extract(&self, egraph: &EGraph, roots: &[ClassId]) -> ExtractionResult {
        if roots.is_empty() || egraph.nodes.is_empty() {
            return ExtractionResult::default();
        }
        let cg = CompactEGraph::from_egraph(egraph, roots);
        if cg.roots.is_empty() {
            return ExtractionResult::default();
        }
        let choices =
            extract_joint_share_lns(&cg, self.budget_ms as f64, self.seed, self.max_iters);
        let mut result = ExtractionResult::default();
        for (c, &nid) in choices.iter().enumerate() {
            if nid != NONE {
                result.choose(cg.class_ids[c].clone(), cg.node_ids[nid].clone());
            }
        }
        result
    }
}

// -----------------------------------------------------------------------------
// Fast deterministic PRNG (SplitMix64-seeded Xoshiro256++)
// -----------------------------------------------------------------------------
struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    fn new(mut seed: u64) -> Self {
        let mut splitmix = || -> u64 {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() as usize) % bound
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

// -----------------------------------------------------------------------------
// Compact flat integer-indexed E-Graph (zero-clone references + flat CSR)
// -----------------------------------------------------------------------------
struct CompactEGraph<'a> {
    num_classes: usize,
    num_nodes: usize,
    roots: Vec<usize>,
    class_ids: Vec<&'a ClassId>,
    node_ids: Vec<&'a NodeId>,
    node_eclass: Vec<usize>,
    node_cost: Vec<f64>,
    child_off: Vec<usize>,
    child_data: Vec<usize>,
    eclass_nodes: Vec<Vec<usize>>,
    parent_off: Vec<usize>,
    parent_data: Vec<usize>,
    min_node_cost: f64,
}

impl<'a> CompactEGraph<'a> {
    fn from_egraph(egraph: &'a EGraph, roots: &[ClassId]) -> Self {
        let num_nodes = egraph.nodes.len();
        let mut class_map: FxHashMap<&'a ClassId, usize> =
            FxHashMap::with_capacity_and_hasher(num_nodes / 2 + 1, Default::default());
        let mut class_ids: Vec<&'a ClassId> = Vec::new();
        let mut node_ids: Vec<&'a NodeId> = Vec::with_capacity(num_nodes);
        let mut node_eclass: Vec<usize> = Vec::with_capacity(num_nodes);
        let mut node_cost: Vec<f64> = Vec::with_capacity(num_nodes);
        let mut min_node_cost = f64::INFINITY;

        // Pass 1: assign compact class IDs and node metadata (zero clones)
        for (nid, node) in egraph.nodes.iter() {
            let ec = match class_map.get(&node.eclass) {
                Some(&idx) => idx,
                None => {
                    let idx = class_ids.len();
                    class_map.insert(&node.eclass, idx);
                    class_ids.push(&node.eclass);
                    idx
                }
            };
            let cost = node.cost.into_inner();
            if cost < min_node_cost {
                min_node_cost = cost;
            }
            node_ids.push(nid);
            node_eclass.push(ec);
            node_cost.push(cost);
        }
        let num_classes = class_ids.len();

        let mut compact_roots = Vec::with_capacity(roots.len());
        for r in roots {
            if let Some(&idx) = class_map.get(r) {
                compact_roots.push(idx);
            }
        }

        // Pass 2: build flat CSR children + count parent degrees
        let mut child_off = Vec::with_capacity(num_nodes + 1);
        let mut child_data = Vec::with_capacity(num_nodes * 2);
        let mut eclass_nodes = vec![Vec::new(); num_classes];
        let mut parent_deg = vec![0usize; num_classes];
        let mut seen_ch: Vec<usize> = Vec::with_capacity(16);

        for (nid_idx, (_, node)) in egraph.nodes.iter().enumerate() {
            let ec = node_eclass[nid_idx];
            eclass_nodes[ec].push(nid_idx);
            child_off.push(child_data.len());
            seen_ch.clear();
            for ch_nid in &node.children {
                let ch_ec = match egraph.nodes.get_index_of(ch_nid) {
                    Some(ch_idx) => node_eclass[ch_idx],
                    None => class_map[egraph.nid_to_cid(ch_nid)],
                };
                if !seen_ch.contains(&ch_ec) {
                    seen_ch.push(ch_ec);
                    child_data.push(ch_ec);
                    parent_deg[ch_ec] += 1;
                }
            }
        }
        child_off.push(child_data.len());

        // Pass 3: build flat CSR parents_of_eclass
        let mut parent_off = vec![0usize; num_classes + 1];
        for c in 0..num_classes {
            parent_off[c + 1] = parent_off[c] + parent_deg[c];
        }
        let total_edges = parent_off[num_classes];
        let mut parent_data = vec![0usize; total_edges];
        let mut write_pos = parent_off[..num_classes].to_vec();
        for nid in 0..num_nodes {
            for &ch in &child_data[child_off[nid]..child_off[nid + 1]] {
                let pos = write_pos[ch];
                parent_data[pos] = nid;
                write_pos[ch] = pos + 1;
            }
        }

        Self {
            num_classes,
            num_nodes,
            roots: compact_roots,
            class_ids,
            node_ids,
            node_eclass,
            node_cost,
            child_off,
            child_data,
            eclass_nodes,
            parent_off,
            parent_data,
            min_node_cost,
        }
    }

    #[inline]
    fn children(&self, nid: usize) -> &[usize] {
        &self.child_data[self.child_off[nid]..self.child_off[nid + 1]]
    }

    #[inline]
    fn child_count(&self, nid: usize) -> usize {
        self.child_off[nid + 1] - self.child_off[nid]
    }

    #[inline]
    fn parents(&self, ec: usize) -> &[usize] {
        &self.parent_data[self.parent_off[ec]..self.parent_off[ec + 1]]
    }

    #[inline]
    fn parent_count(&self, ec: usize) -> usize {
        self.parent_off[ec + 1] - self.parent_off[ec]
    }
}

// -----------------------------------------------------------------------------
// Exact DAG evaluation & Kahn acyclicity check
// -----------------------------------------------------------------------------
struct EvalResult {
    valid: bool,
    cost: f64,
}

fn evaluate_dag(eg: &CompactEGraph, choices: &[usize]) -> EvalResult {
    let mut reach = vec![0u8; eg.num_classes];
    let mut stack = Vec::with_capacity(256);
    let mut nodes = Vec::with_capacity(256);

    for &r in &eg.roots {
        if reach[r] == 0 {
            reach[r] = 1;
            stack.push(r);
        }
    }
    while let Some(c) = stack.pop() {
        let nid = choices[c];
        if nid == NONE {
            return EvalResult {
                valid: false,
                cost: f64::INFINITY,
            };
        }
        nodes.push(c);
        for &ch in eg.children(nid) {
            if reach[ch] == 0 {
                reach[ch] = 1;
                stack.push(ch);
            }
        }
    }

    // Kahn's cycle check on reachable subgraph
    let mut indeg = vec![0usize; eg.num_classes];
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); eg.num_classes];
    let mut total = 0.0;
    for &c in &nodes {
        let nid = choices[c];
        total += eg.node_cost[nid];
        for &ch in eg.children(nid) {
            rev_adj[ch].push(c);
            indeg[c] += 1;
        }
    }
    let mut q = Vec::with_capacity(nodes.len());
    for &c in &nodes {
        if indeg[c] == 0 {
            q.push(c);
        }
    }
    let mut head = 0;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &rev_adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push(v);
            }
        }
    }
    if head != nodes.len() {
        return EvalResult {
            valid: false,
            cost: f64::INFINITY,
        };
    }
    EvalResult {
        valid: true,
        cost: total,
    }
}

// -----------------------------------------------------------------------------
// 1. Cycle-Safe Bottom-Up Extractor (supports optional discount + cost noise)
// -----------------------------------------------------------------------------
fn extract_bottom_up(
    eg: &CompactEGraph,
    ec_discount: Option<&[f64]>,
    node_mult: Option<&[f64]>,
) -> Vec<usize> {
    let mut best_cost = vec![f64::INFINITY; eg.num_classes];
    let mut best_node = vec![NONE; eg.num_classes];
    let mut depth = vec![usize::MAX; eg.num_classes];
    let mut in_q = vec![0u8; eg.num_classes];
    let mut q = VecDeque::new();

    let non_neg = eg.min_node_cost >= 0.0;

    // Seed leaves
    for nid in 0..eg.num_nodes {
        if eg.child_count(nid) == 0 {
            let ec = eg.node_eclass[nid];
            let mut c = eg.node_cost[nid];
            if let Some(nm) = node_mult {
                c *= nm[nid];
            }
            if c < best_cost[ec] {
                best_cost[ec] = c;
                best_node[ec] = nid;
                depth[ec] = 0;
                if in_q[ec] == 0 {
                    in_q[ec] = 1;
                    q.push_back(ec);
                }
            }
        }
    }

    let max_iters = eg.num_nodes.saturating_mul(12).saturating_add(10_000);
    let mut iters = 0usize;
    while let Some(ec) = q.pop_front() {
        if iters >= max_iters {
            break;
        }
        in_q[ec] = 0;
        for &pnid in eg.parents(ec) {
            iters += 1;
            let pec = eg.node_eclass[pnid];
            let mut cost = eg.node_cost[pnid];
            if let Some(nm) = node_mult {
                cost *= nm[pnid];
            }
            let mut ok = true;
            let mut max_ch_depth = 0usize;
            for &ch in eg.children(pnid) {
                if ch == pec || best_node[ch] == NONE {
                    ok = false;
                    break;
                }
                if !non_neg && depth[pec] < usize::MAX && depth[ch] >= depth[pec] {
                    ok = false;
                    break;
                }
                if depth[ch] > max_ch_depth {
                    max_ch_depth = depth[ch];
                }
                let mut cc = best_cost[ch];
                if let Some(disc) = ec_discount {
                    cc *= disc[ch];
                }
                cost += cc;
                if non_neg && cost >= best_cost[pec] {
                    ok = false;
                    break;
                }
            }
            if ok && cost < best_cost[pec] - 1e-12 {
                best_cost[pec] = cost;
                best_node[pec] = pnid;
                if depth[pec] == usize::MAX {
                    depth[pec] = max_ch_depth + 1;
                }
                if in_q[pec] == 0 {
                    in_q[pec] = 1;
                    q.push_back(pec);
                }
            }
        }
    }
    best_node
}

// -----------------------------------------------------------------------------
// 2. LNSState: Incremental Topo + Generation-Stamped Exact-Delta + Dual Pull/Evict
// -----------------------------------------------------------------------------
struct LnsState<'a, 'b> {
    eg: &'a CompactEGraph<'b>,
    choices: Vec<usize>,
    active: Vec<u8>,
    refcount: Vec<i32>,
    topo: Vec<i32>,
    topo_valid: bool,
    cur_cost: f64,
    active_list: Vec<usize>,

    // Reusable zero-allocation scratch buffers
    gen: i32,
    vis_gen: Vec<i32>,
    rc_gen: Vec<i32>,
    rc_tmp: Vec<i32>,
    dead_gen: Vec<i32>,
    dfs_stack: Vec<usize>,
    added_buf: Vec<usize>,
    dead_buf: Vec<usize>,
    dead_q: Vec<usize>,
}

impl<'a, 'b> LnsState<'a, 'b> {
    fn new(eg: &'a CompactEGraph<'b>) -> Self {
        let c = eg.num_classes;
        Self {
            eg,
            choices: vec![NONE; c],
            active: vec![0; c],
            refcount: vec![0; c],
            topo: vec![0; c],
            topo_valid: false,
            cur_cost: 0.0,
            active_list: Vec::with_capacity(c),
            gen: 1,
            vis_gen: vec![0; c],
            rc_gen: vec![0; c],
            rc_tmp: vec![0; c],
            dead_gen: vec![0; c],
            dfs_stack: Vec::with_capacity(256),
            added_buf: Vec::with_capacity(128),
            dead_buf: Vec::with_capacity(128),
            dead_q: Vec::with_capacity(128),
        }
    }

    #[inline]
    fn next_gen(&mut self) -> i32 {
        self.gen += 1;
        if self.gen >= 2_000_000_000 {
            self.vis_gen.fill(0);
            self.rc_gen.fill(0);
            self.dead_gen.fill(0);
            self.gen = 1;
        }
        self.gen
    }

    fn rebuild_from_choices(&mut self, new_choices: &[usize]) -> bool {
        self.choices.copy_from_slice(new_choices);
        self.active.fill(0);
        self.refcount.fill(0);
        self.active_list.clear();
        self.dfs_stack.clear();

        for &r in &self.eg.roots {
            if self.choices[r] == NONE {
                return false;
            }
            if self.active[r] == 0 {
                self.active[r] = 1;
                self.dfs_stack.push(r);
            }
            self.refcount[r] += 1;
        }
        while let Some(c) = self.dfs_stack.pop() {
            self.active_list.push(c);
            let nid = self.choices[c];
            if nid == NONE {
                return false;
            }
            for &ch in self.eg.children(nid) {
                if self.choices[ch] == NONE {
                    return false;
                }
                self.refcount[ch] += 1;
                if self.active[ch] == 0 {
                    self.active[ch] = 1;
                    self.dfs_stack.push(ch);
                }
            }
        }

        let mut cost = 0.0;
        for &c in &self.active_list {
            cost += self.eg.node_cost[self.choices[c]];
        }
        self.cur_cost = cost;
        self.topo_valid = self.compute_topo();
        self.topo_valid
    }

    fn compute_topo(&mut self) -> bool {
        let g = self.next_gen();
        let a_len = self.active_list.len();
        for (i, &c) in self.active_list.iter().enumerate() {
            self.rc_gen[c] = g;
            self.rc_tmp[c] = i as i32;
            self.topo[c] = 0;
        }
        let mut head = vec![NONE; a_len];
        let mut edge_cnt = 0usize;
        for &c in &self.active_list {
            edge_cnt += self.eg.child_count(self.choices[c]);
        }
        let mut to = vec![0usize; edge_cnt];
        let mut nxt = vec![NONE; edge_cnt];
        let mut outdeg = vec![0usize; a_len];
        let mut e = 0usize;
        for (i, &c) in self.active_list.iter().enumerate() {
            let nid = self.choices[c];
            let children = self.eg.children(nid);
            outdeg[i] = children.len();
            for &ch in children {
                let ch_idx = self.rc_tmp[ch] as usize;
                to[e] = i;
                nxt[e] = head[ch_idx];
                head[ch_idx] = e;
                e += 1;
            }
        }
        self.dead_q.clear();
        for (i, &deg) in outdeg.iter().enumerate() {
            if deg == 0 {
                self.topo[self.active_list[i]] = 0;
                self.dead_q.push(i);
            }
        }
        let mut qh = 0usize;
        while qh < self.dead_q.len() {
            let u = self.dead_q[qh];
            qh += 1;
            let u_rank = self.topo[self.active_list[u]];
            let mut ei = head[u];
            while ei != NONE {
                let v = to[ei];
                let vc = self.active_list[v];
                if u_rank + 1 > self.topo[vc] {
                    self.topo[vc] = u_rank + 1;
                }
                outdeg[v] -= 1;
                if outdeg[v] == 0 {
                    self.dead_q.push(v);
                }
                ei = nxt[ei];
            }
        }
        self.topo_valid = qh == a_len;
        self.topo_valid
    }

    fn eval_switch_delta(&mut self, ec: usize, new_nid: usize) -> f64 {
        let old_nid = self.choices[ec];
        if new_nid == old_nid {
            return 0.0;
        }

        let new_children = self.eg.children(new_nid);
        let mut fast_acyclic = self.topo_valid;
        for &ch in new_children {
            if ch == ec || self.choices[ch] == NONE {
                return f64::INFINITY;
            }
            if self.active[ch] == 0 || self.topo[ch] >= self.topo[ec] {
                fast_acyclic = false;
            }
        }

        self.added_buf.clear();
        self.dead_buf.clear();

        if !fast_acyclic {
            let vg = self.next_gen();
            self.dfs_stack.clear();
            for &ch in new_children {
                if self.vis_gen[ch] != vg {
                    self.vis_gen[ch] = vg;
                    self.dfs_stack.push(ch);
                }
            }
            while let Some(c) = self.dfs_stack.pop() {
                if c == ec || self.choices[c] == NONE {
                    return f64::INFINITY;
                }
                if self.active[c] == 0 {
                    self.added_buf.push(c);
                }
                if self.topo_valid && self.active[c] != 0 && self.topo[c] < self.topo[ec] {
                    continue;
                }
                let nid = self.choices[c];
                for &ch in self.eg.children(nid) {
                    if ch == ec {
                        return f64::INFINITY;
                    }
                    if self.vis_gen[ch] != vg {
                        self.vis_gen[ch] = vg;
                        self.dfs_stack.push(ch);
                    }
                }
            }

            // Verify added_buf's induced subgraph is acyclic
            if !self.added_buf.is_empty() {
                let ag = self.next_gen();
                for &a in &self.added_buf {
                    self.rc_gen[a] = ag;
                    self.rc_tmp[a] = 0;
                }
                for &a in &self.added_buf {
                    let anid = self.choices[a];
                    for &ch in self.eg.children(anid) {
                        if self.rc_gen[ch] == ag {
                            self.rc_tmp[ch] += 1;
                        }
                    }
                }
                self.dead_q.clear();
                for &a in &self.added_buf {
                    if self.rc_tmp[a] == 0 {
                        self.dead_q.push(a);
                    }
                }
                let mut aq = 0usize;
                while aq < self.dead_q.len() {
                    let u = self.dead_q[aq];
                    aq += 1;
                    let unid = self.choices[u];
                    for &ch in self.eg.children(unid) {
                        if self.rc_gen[ch] == ag {
                            self.rc_tmp[ch] -= 1;
                            if self.rc_tmp[ch] == 0 {
                                self.dead_q.push(ch);
                            }
                        }
                    }
                }
                if aq != self.added_buf.len() {
                    return f64::INFINITY;
                }
            }
        }

        // Simulate refcount changes to find newly dead e-classes
        let rg = self.next_gen();
        let dg = rg;

        for &ch in new_children {
            if self.rc_gen[ch] != rg {
                self.rc_gen[ch] = rg;
                self.rc_tmp[ch] = self.refcount[ch];
            }
            self.rc_tmp[ch] += 1;
        }
        for i in 0..self.added_buf.len() {
            let a = self.added_buf[i];
            let anid = self.choices[a];
            for &ch in self.eg.children(anid) {
                if self.rc_gen[ch] != rg {
                    self.rc_gen[ch] = rg;
                    self.rc_tmp[ch] = self.refcount[ch];
                }
                self.rc_tmp[ch] += 1;
            }
        }

        self.dead_q.clear();
        for &ch in self.eg.children(old_nid) {
            if self.rc_gen[ch] != rg {
                self.rc_gen[ch] = rg;
                self.rc_tmp[ch] = self.refcount[ch];
            }
            self.rc_tmp[ch] -= 1;
            if self.rc_tmp[ch] == 0 && self.active[ch] != 0 && ch != ec && self.dead_gen[ch] != dg {
                self.dead_gen[ch] = dg;
                self.dead_q.push(ch);
            }
        }

        let mut qh = 0usize;
        while qh < self.dead_q.len() {
            let d = self.dead_q[qh];
            qh += 1;
            self.dead_buf.push(d);
            let dnid = self.choices[d];
            for &ch in self.eg.children(dnid) {
                if self.rc_gen[ch] != rg {
                    self.rc_gen[ch] = rg;
                    self.rc_tmp[ch] = self.refcount[ch];
                }
                self.rc_tmp[ch] -= 1;
                if self.rc_tmp[ch] == 0
                    && self.active[ch] != 0
                    && ch != ec
                    && self.dead_gen[ch] != dg
                {
                    self.dead_gen[ch] = dg;
                    self.dead_q.push(ch);
                }
            }
        }

        let mut delta = self.eg.node_cost[new_nid] - self.eg.node_cost[old_nid];
        for &a in &self.added_buf {
            delta += self.eg.node_cost[self.choices[a]];
        }
        for &d in &self.dead_buf {
            delta -= self.eg.node_cost[self.choices[d]];
        }
        delta
    }

    fn commit_switch(&mut self, ec: usize, new_nid: usize, delta: f64) {
        let old_nid = self.choices[ec];
        self.choices[ec] = new_nid;
        self.cur_cost += delta;

        let mut kept_topo = self.topo_valid && self.added_buf.is_empty();
        if kept_topo {
            for &ch in self.eg.children(new_nid) {
                if self.topo[ch] >= self.topo[ec] {
                    kept_topo = false;
                    break;
                }
            }
        }
        self.topo_valid = kept_topo;

        for &ch in self.eg.children(new_nid) {
            self.refcount[ch] += 1;
        }
        for i in 0..self.added_buf.len() {
            let a = self.added_buf[i];
            self.active[a] = 1;
            self.active_list.push(a);
            let anid = self.choices[a];
            for &ch in self.eg.children(anid) {
                self.refcount[ch] += 1;
            }
        }
        for &ch in self.eg.children(old_nid) {
            self.refcount[ch] -= 1;
        }
        for i in 0..self.dead_buf.len() {
            let d = self.dead_buf[i];
            self.active[d] = 0;
            let dnid = self.choices[d];
            for &ch in self.eg.children(dnid) {
                self.refcount[ch] -= 1;
            }
        }
        if !self.dead_buf.is_empty() {
            let active = &self.active;
            self.active_list.retain(|&c| active[c] != 0);
        }
    }

    fn local_search(&mut self, deadline: Instant, mut rng: Option<&mut FastRng>) -> usize {
        let mut improvements = 0usize;
        let mut order: Vec<usize> = Vec::new();
        while Instant::now() < deadline {
            if !self.topo_valid {
                self.compute_topo();
            }
            order.clear();
            order.extend_from_slice(&self.active_list);
            if let Some(ref mut r) = rng {
                r.shuffle(&mut order);
                order.sort_by(|&a, &b| {
                    let ca = self.eg.node_cost[self.choices[a]];
                    let cb = self.eg.node_cost[self.choices[b]];
                    cb.total_cmp(&ca)
                });
            } else {
                order.sort_unstable_by(|&a, &b| {
                    let ca = self.eg.node_cost[self.choices[a]];
                    let cb = self.eg.node_cost[self.choices[b]];
                    cb.total_cmp(&ca)
                });
            }

            let mut improved = false;
            let mut step = 0usize;
            for &ec in &order {
                step += 1;
                if (step & 63) == 0 && Instant::now() >= deadline {
                    break;
                }
                if self.active[ec] == 0 {
                    continue;
                }
                let alts = &self.eg.eclass_nodes[ec];
                if alts.len() <= 1 {
                    continue;
                }
                let cur_n = self.choices[ec];
                let mut best_delta = -1e-9;
                let mut best_alt = NONE;
                for &alt in alts {
                    if alt == cur_n {
                        continue;
                    }
                    let d = self.eval_switch_delta(ec, alt);
                    if d < best_delta {
                        best_delta = d;
                        best_alt = alt;
                    }
                }
                if best_alt != NONE {
                    let d = self.eval_switch_delta(ec, best_alt);
                    if d < -1e-9 {
                        self.commit_switch(ec, best_alt, d);
                        improvements += 1;
                        improved = true;
                        if !self.topo_valid && (improvements & 7) == 0 {
                            self.compute_topo();
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
        improvements
    }

    fn joint_share_evict(&mut self, deadline: Instant, max_rounds: usize) -> usize {
        if self.active_list.len() > 10_000 {
            return 0;
        }
        let mut total_imps = 0usize;
        let mut is_root = vec![0u8; self.eg.num_classes];
        for &r in &self.eg.roots {
            is_root[r] = 1;
        }

        let mut active_parents: Vec<Vec<usize>> = vec![Vec::new(); self.eg.num_classes];
        let mut touched: Vec<usize> = Vec::with_capacity(1024);
        let mut redirect: Vec<(usize, usize)> = Vec::new();

        for _ in 0..max_rounds {
            if Instant::now() >= deadline {
                break;
            }
            touched.clear();
            for &pec in &self.active_list {
                let nid = self.choices[pec];
                for &ch in self.eg.children(nid) {
                    if is_root[ch] != 0 {
                        continue;
                    }
                    if self.refcount[ch] < 2 {
                        continue;
                    }
                    if self.eg.node_cost[self.choices[ch]] <= 1e-12 {
                        continue;
                    }
                    if active_parents[ch].is_empty() {
                        touched.push(ch);
                    }
                    if active_parents[ch].last().copied() != Some(pec) {
                        active_parents[ch].push(pec);
                    }
                }
            }
            if touched.is_empty() {
                break;
            }

            touched.sort_unstable_by(|&a, &b| {
                let ca = self.eg.node_cost[self.choices[a]];
                let cb = self.eg.node_cost[self.choices[b]];
                if (ca - cb).abs() > 1e-9 {
                    cb.total_cmp(&ca)
                } else {
                    active_parents[a].len().cmp(&active_parents[b].len())
                }
            });

            let mut round_improved = false;
            let limit = touched.len().min(80);
            for &s in &touched[..limit] {
                if Instant::now() >= deadline {
                    break;
                }
                let pars = &active_parents[s];
                if pars.len() < 2 {
                    continue;
                }

                redirect.clear();
                let mut feasible = true;
                let mut est_extra = 0.0;
                let s_cost = self.eg.node_cost[self.choices[s]];

                for &pec in pars {
                    let alts = &self.eg.eclass_nodes[pec];
                    if alts.len() <= 1 {
                        feasible = false;
                        break;
                    }
                    let cur_n = self.choices[pec];
                    let cur_nc = self.eg.node_cost[cur_n];
                    let mut best_alt = NONE;
                    let mut best_marg = f64::INFINITY;
                    for &alt in alts {
                        if alt == cur_n {
                            continue;
                        }
                        let mut bad = false;
                        let mut marg = self.eg.node_cost[alt] - cur_nc;
                        for &ch in self.eg.children(alt) {
                            if ch == s || ch == pec || self.choices[ch] == NONE {
                                bad = true;
                                break;
                            }
                            if self.active[ch] == 0 {
                                marg += self.eg.node_cost[self.choices[ch]];
                            }
                        }
                        if bad {
                            continue;
                        }
                        if marg < best_marg {
                            best_marg = marg;
                            best_alt = alt;
                            if marg <= 0.0 {
                                break;
                            }
                        }
                    }
                    if best_alt == NONE {
                        feasible = false;
                        break;
                    }
                    redirect.push((pec, best_alt));
                    est_extra += best_marg;
                    if est_extra >= s_cost - 1e-9 {
                        feasible = false;
                        break;
                    }
                }

                if !feasible {
                    continue;
                }

                let mut trial = self.choices.clone();
                for &(pec, alt) in &redirect {
                    trial[pec] = alt;
                }
                let res = evaluate_dag(self.eg, &trial);
                if res.valid && res.cost < self.cur_cost - 1e-9 {
                    self.rebuild_from_choices(&trial);
                    total_imps += 1;
                    total_imps += self.local_search(deadline, None);
                    round_improved = true;
                    break;
                }
            }

            for &s in &touched {
                active_parents[s].clear();
            }
            if !round_improved {
                break;
            }
        }
        total_imps
    }

    fn joint_share_pull(&mut self, deadline: Instant, max_rounds: usize) -> usize {
        let mut total_imps = 0usize;
        let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.eg.num_classes];
        let mut touched: Vec<usize> = Vec::with_capacity(1024);

        for _ in 0..max_rounds {
            if Instant::now() >= deadline {
                break;
            }
            touched.clear();
            for &ec in &self.active_list {
                let cur_n = self.choices[ec];
                let alts = &self.eg.eclass_nodes[ec];
                if alts.len() <= 1 {
                    continue;
                }
                for &alt in alts {
                    if alt == cur_n {
                        continue;
                    }
                    let children = self.eg.children(alt);
                    let mut bad = false;
                    for &ch in children {
                        if ch == ec || self.choices[ch] == NONE {
                            bad = true;
                            break;
                        }
                    }
                    if bad {
                        continue;
                    }
                    for &ch in children {
                        if self.active[ch] == 0 {
                            if buckets[ch].is_empty() {
                                touched.push(ch);
                            }
                            if let Some(last) = buckets[ch].last_mut() {
                                if last.0 == ec {
                                    if self.eg.node_cost[alt] < self.eg.node_cost[last.1] {
                                        last.1 = alt;
                                    }
                                    continue;
                                }
                            }
                            buckets[ch].push((ec, alt));
                        }
                    }
                }
            }

            let mut cands: Vec<usize> = touched
                .iter()
                .copied()
                .filter(|&s| buckets[s].len() >= 2)
                .collect();
            cands.sort_unstable_by(|&a, &b| {
                buckets[b].len().cmp(&buckets[a].len()).then_with(|| {
                    let ca = self.eg.node_cost[self.choices[a]];
                    let cb = self.eg.node_cost[self.choices[b]];
                    ca.total_cmp(&cb)
                })
            });

            let mut round_improved = false;
            let limit = cands.len().min(250);
            for &s in &cands[..limit] {
                if Instant::now() >= deadline {
                    break;
                }
                let mut trial = self.choices.clone();
                for &(pec, alt) in &buckets[s] {
                    trial[pec] = alt;
                }
                let res = evaluate_dag(self.eg, &trial);
                if res.valid && res.cost < self.cur_cost - 1e-9 {
                    self.rebuild_from_choices(&trial);
                    total_imps += 1;
                    total_imps += self.local_search(deadline, None);
                    round_improved = true;
                    break;
                }
            }

            for &s in &touched {
                buckets[s].clear();
            }
            if !round_improved {
                break;
            }
        }
        total_imps
    }
}

// -----------------------------------------------------------------------------
// 3. Main Joint-Share-LNS v3 Driver
// -----------------------------------------------------------------------------
fn extract_joint_share_lns(
    eg: &CompactEGraph,
    budget_ms: f64,
    seed: u64,
    max_iters: Option<usize>,
) -> Vec<usize> {
    let t0 = Instant::now();
    let budget_us = (budget_ms * 1000.0).max(0.0) as u64;
    let deadline = t0 + Duration::from_micros(budget_us);

    // Phase 1: Standard bottom-up + local polish
    let base_bu = extract_bottom_up(eg, None, None);
    let mut st = LnsState::new(eg);
    if !st.rebuild_from_choices(&base_bu) {
        return base_bu;
    }

    st.local_search(deadline, None);
    st.joint_share_pull(deadline, 6);
    let mut evict_hits = 0usize;
    if eg.min_node_cost >= 0.0 {
        evict_hits += st.joint_share_evict(deadline, 2);
    }

    let mut best_choices = st.choices.clone();
    let mut best_cost = st.cur_cost;

    let slice_ms = ((budget_ms * 0.15) as u64).max(15);

    // Phase 2: Fanout-discounted Iterated Reweighted Bottom-Up (irw-bu)
    let alphas = [0.5_f64, 1.5, 4.0, 12.0];
    let mut discount = vec![1.0_f64; eg.num_classes];
    for &alpha in &alphas {
        if Instant::now() >= deadline {
            break;
        }
        for (c, disc) in discount.iter_mut().enumerate() {
            let fan = eg.parent_count(c);
            if fan > 1 {
                *disc = 1.0 / (1.0 + alpha * (fan as f64).log2());
            } else {
                *disc = 1.0;
            }
        }
        let init = extract_bottom_up(eg, Some(&discount), None);
        if st.rebuild_from_choices(&init) {
            let slice_dl = deadline.min(Instant::now() + Duration::from_millis(slice_ms));
            st.local_search(slice_dl, None);
            st.joint_share_pull(slice_dl, 3);
            if eg.min_node_cost >= 0.0 {
                evict_hits += st.joint_share_evict(slice_dl, 2);
            }
            if st.cur_cost < best_cost - 1e-9 {
                best_cost = st.cur_cost;
                best_choices = st.choices.clone();
            }
        }
    }

    // Phase 3: Adaptive ALNS (Time-Normalized UCB1 Operator Bandit) + ILS
    let mut rng = FastRng::new(seed);
    let mut multi_alt_active: Vec<usize> = Vec::new();
    let mut node_mult = vec![1.0_f64; eg.num_nodes];
    let mut is_root = vec![0u8; eg.num_classes];
    for &r in &eg.roots {
        is_root[r] = 1;
    }

    let mut neg_eclasses: Vec<usize> = Vec::new();
    if eg.min_node_cost < 0.0 {
        for (c, &choice) in best_choices.iter().enumerate() {
            if choice != NONE && eg.node_cost[choice] < -1e-12 {
                neg_eclasses.push(c);
            }
        }
    }

    let has_neg = !neg_eclasses.is_empty();
    let num_ops = if has_neg { 2usize } else { 3usize };
    let mut op_pulls = [0usize; 3];
    let mut op_ewma_rew = [0.0_f64; 3];
    let mut op_ewma_ms = [1.0_f64; 3];
    let mut total_pulls = 0usize;

    let mut evict_backoff = if evict_hits > 0 { 1usize } else { 2usize };
    let mut evict_skip_rem = 0usize;

    let mut cur_choices = best_choices.clone();
    let mut cur_traj_cost = best_cost;
    let mut stag_steps = 0usize;
    let mut tabu_until = vec![0usize; eg.num_classes];
    let mut lns_iter = 0usize;
    let mut irw_toggle = 0usize;

    let mut banned = vec![0u8; eg.num_classes];
    let mut banned_list: Vec<usize> = Vec::new();

    while Instant::now() < deadline && max_iters.is_none_or(|limit| lns_iter < limit) {
        lns_iter += 1;
        let iter_t0 = Instant::now();

        // Time-normalized discounted UCB1 operator selection
        let op = if total_pulls < num_ops {
            total_pulls
        } else {
            let mut min_ms = 1e9_f64;
            for &ms in &op_ewma_ms[..num_ops] {
                if ms < min_ms {
                    min_ms = ms;
                }
            }
            if min_ms < 0.25 {
                min_ms = 0.25;
            }
            let mut best_op = 0usize;
            let mut best_ucb = -1e18_f64;
            let log_n = ((total_pulls as f64) + 1.0).ln();
            for k in 0..num_ops {
                let time_pen = (op_ewma_ms[k] / min_ms).max(1.0).sqrt();
                let exploit = op_ewma_rew[k] / time_pen;
                let explore = 0.45 * (log_n / (op_pulls[k] as f64)).sqrt();
                let score = exploit + explore;
                if score > best_ucb {
                    best_ucb = score;
                    best_op = k;
                }
            }
            best_op
        };

        let is_irw = !has_neg && op == 0;
        if is_irw || stag_steps >= 6 || (lns_iter % 5) == 1 {
            cur_choices.copy_from_slice(&best_choices);
            cur_traj_cost = best_cost;
            stag_steps = 0;
        }
        if !st.rebuild_from_choices(&cur_choices) {
            st.rebuild_from_choices(&best_choices);
            cur_choices.copy_from_slice(&best_choices);
            cur_traj_cost = best_cost;
            stag_steps = 0;
        }

        let mut exec_op = op;
        let mut need_random_ruin = false;

        if !has_neg && op == 0 {
            // Op 0 (non-neg): Randomized cost-perturbed fanout-discounted bottom-up
            let alpha = if (irw_toggle & 1) == 0 { 2.0 } else { 6.0 };
            irw_toggle += 1;
            for (c, disc) in discount.iter_mut().enumerate() {
                let fan = eg.parent_count(c);
                let boost = if st.active[c] != 0 {
                    st.refcount[c].max(0) as usize
                } else {
                    0
                };
                let denom = 1.0 + alpha * (1.0 + (fan as f64) + 2.0 * (boost as f64)).log2();
                *disc = 1.0 / denom;
            }
            for nm in &mut node_mult {
                *nm = 0.85 + 0.30 * rng.next_f64();
            }
            let init = extract_bottom_up(eg, Some(&discount), Some(&node_mult));
            if !st.rebuild_from_choices(&init) {
                st.rebuild_from_choices(&cur_choices);
                need_random_ruin = true;
                exec_op = 2;
            }
        } else if !has_neg && op == 1 {
            // Op 1 (non-neg): Evict-Centered Ruin
            let evict_cands: Vec<usize> = st
                .active_list
                .iter()
                .copied()
                .filter(|&c| {
                    is_root[c] == 0 && st.refcount[c] >= 2 && eg.node_cost[st.choices[c]] > 1e-12
                })
                .collect();
            if evict_cands.is_empty() {
                need_random_ruin = true;
                exec_op = 2;
            } else {
                let num_evict = if (op_pulls[1] & 1) == 1 && evict_cands.len() >= 2 {
                    2
                } else {
                    1
                };
                banned_list.clear();
                for _ in 0..num_evict {
                    let pick = evict_cands[rng.next_usize(evict_cands.len())];
                    if banned[pick] == 0 {
                        banned[pick] = 1;
                        banned_list.push(pick);
                    }
                }
                let mut affected: Vec<usize> = Vec::new();
                for &pec in &st.active_list {
                    let nid = st.choices[pec];
                    if eg.children(nid).iter().any(|&ch| banned[ch] != 0) {
                        affected.push(pec);
                    }
                }
                rng.shuffle(&mut affected);
                let mut switched = 0usize;
                for &pec in &affected {
                    if st.active[pec] == 0 {
                        continue;
                    }
                    let alts = &eg.eclass_nodes[pec];
                    if alts.len() <= 1 {
                        continue;
                    }
                    let mut best_alt = NONE;
                    let mut best_score = f64::INFINITY;
                    let tries = alts.len().min(48);
                    let scan_all = alts.len() <= 48;
                    for t in 0..tries {
                        let alt = if scan_all {
                            alts[t]
                        } else {
                            alts[rng.next_usize(alts.len())]
                        };
                        if alt == st.choices[pec] {
                            continue;
                        }
                        if eg.children(alt).iter().any(|&ch| banned[ch] != 0) {
                            continue;
                        }
                        let d = st.eval_switch_delta(pec, alt);
                        if d.is_finite() {
                            let score = d + 0.05 * rng.next_f64();
                            if score < best_score {
                                best_score = score;
                                best_alt = alt;
                            }
                        }
                    }
                    if best_alt != NONE {
                        let d = st.eval_switch_delta(pec, best_alt);
                        if d.is_finite() {
                            st.commit_switch(pec, best_alt, d);
                            switched += 1;
                        }
                    }
                }
                for &b in &banned_list {
                    banned[b] = 0;
                }
                if switched == 0 {
                    need_random_ruin = true;
                    exec_op = 2;
                }
            }
        } else if has_neg && op == 0 {
            // Op 0 (neg): Deficit-Driven Pull / WalkSAT-style Guided Escape
            let inactive_neg: Vec<usize> = neg_eclasses
                .iter()
                .copied()
                .filter(|&c| st.active[c] == 0)
                .collect();
            if inactive_neg.is_empty() {
                break;
            }
            let k_pulls = 1 + rng.next_usize(4);
            let mut pulled = 0usize;
            for _ in 0..k_pulls {
                let target = inactive_neg[rng.next_usize(inactive_neg.len())];
                if st.active[target] != 0 {
                    continue;
                }
                let pnodes = eg.parents(target);
                let mut best_pec = NONE;
                let mut best_pnid = NONE;
                let mut best_score = f64::INFINITY;
                for &pnid in pnodes {
                    let pec = eg.node_eclass[pnid];
                    if st.active[pec] == 0 || st.choices[pec] == pnid {
                        continue;
                    }
                    let d = st.eval_switch_delta(pec, pnid);
                    if !d.is_finite() {
                        continue;
                    }
                    let penalty = if tabu_until[pec] > lns_iter { 1.5 } else { 0.0 };
                    let noise = 0.35 * rng.next_f64();
                    let score = d + penalty + noise;
                    if score < best_score {
                        best_score = score;
                        best_pec = pec;
                        best_pnid = pnid;
                    }
                }
                if best_pec != NONE {
                    let d = st.eval_switch_delta(best_pec, best_pnid);
                    if d.is_finite() {
                        st.commit_switch(best_pec, best_pnid, d);
                        tabu_until[best_pec] = lns_iter + 4 + rng.next_usize(5);
                        pulled += 1;
                    }
                }
            }
            if pulled == 0 {
                need_random_ruin = true;
                exec_op = 1;
            }
        } else {
            need_random_ruin = true;
        }

        if need_random_ruin {
            multi_alt_active.clear();
            for &c in &st.active_list {
                if eg.eclass_nodes[c].len() > 1 {
                    multi_alt_active.push(c);
                }
            }
            if multi_alt_active.is_empty() {
                break;
            }

            let frac = 0.04 + 0.04 * ((lns_iter % 4) as f64);
            let k_ruin = ((multi_alt_active.len() as f64) * frac)
                .floor()
                .max(1.0)
                .min(multi_alt_active.len() as f64)
                .min(25.0) as usize;
            rng.shuffle(&mut multi_alt_active);

            let mut ruined = 0usize;
            for &ec in &multi_alt_active {
                if ruined >= k_ruin {
                    break;
                }
                if st.active[ec] == 0 {
                    continue;
                }
                let alts = &eg.eclass_nodes[ec];
                let mut best_pick = NONE;
                let mut best_score = f64::INFINITY;
                let tries = alts.len().min(16);
                for _ in 0..tries {
                    let alt = alts[rng.next_usize(alts.len())];
                    if alt == st.choices[ec] {
                        continue;
                    }
                    let d = st.eval_switch_delta(ec, alt);
                    if d.is_finite() {
                        let score = d * (0.7 + 0.6 * rng.next_f64());
                        if score < best_score {
                            best_score = score;
                            best_pick = alt;
                        }
                    }
                }
                if best_pick != NONE {
                    let d = st.eval_switch_delta(ec, best_pick);
                    if d.is_finite() {
                        st.commit_switch(ec, best_pick, d);
                        tabu_until[ec] = lns_iter + 3;
                        ruined += 1;
                    }
                }
            }
            if ruined == 0 {
                break;
            }
        }

        let slice_dl = deadline.min(Instant::now() + Duration::from_millis(slice_ms));
        st.local_search(slice_dl, Some(&mut rng));
        st.joint_share_pull(slice_dl, 2);

        if !has_neg {
            let run_evict = exec_op == 1 || evict_skip_rem == 0;
            if run_evict {
                let ev_imps = st.joint_share_evict(slice_dl, 1);
                if ev_imps > 0 {
                    evict_backoff = 1;
                    evict_skip_rem = 0;
                } else {
                    evict_skip_rem = evict_backoff;
                    evict_backoff = (evict_backoff * 2).min(8);
                }
            } else {
                evict_skip_rem -= 1;
            }
        }

        let mut reward = 0.0;
        if st.cur_cost < best_cost - 1e-9 {
            let rel = (best_cost - st.cur_cost) / best_cost.abs().max(1.0);
            reward = 1.0 + (rel * 50.0).min(2.0);
            best_cost = st.cur_cost;
            best_choices.copy_from_slice(&st.choices);
            cur_choices.copy_from_slice(&st.choices);
            cur_traj_cost = st.cur_cost;
            stag_steps = 0;
        } else {
            let tol = (best_cost.abs() * 0.015).max(1e-6);
            if st.cur_cost < cur_traj_cost - 1e-9 {
                reward = 0.35;
                cur_choices.copy_from_slice(&st.choices);
                cur_traj_cost = st.cur_cost;
                stag_steps = 0;
            } else if st.cur_cost <= cur_traj_cost + tol {
                if (st.cur_cost - cur_traj_cost).abs() > 1e-9 {
                    reward = 0.08;
                }
                cur_choices.copy_from_slice(&st.choices);
                cur_traj_cost = st.cur_cost;
                stag_steps += 1;
            } else {
                stag_steps += 1;
            }
        }

        let iter_ms = (iter_t0.elapsed().as_secs_f64() * 1000.0).max(0.05);
        if exec_op != op {
            op_pulls[op] += 1;
            total_pulls += 1;
            let a_r = if op_pulls[op] <= 3 {
                1.0 / (op_pulls[op] as f64)
            } else {
                0.15
            };
            op_ewma_rew[op] *= 1.0 - a_r;
            op_ewma_ms[op] = 0.80 * op_ewma_ms[op] + 0.20 * iter_ms;
        }
        op_pulls[exec_op] += 1;
        total_pulls += 1;
        let a_r = if op_pulls[exec_op] <= 3 {
            1.0 / (op_pulls[exec_op] as f64)
        } else {
            0.15
        };
        op_ewma_rew[exec_op] = (1.0 - a_r) * op_ewma_rew[exec_op] + a_r * reward;
        op_ewma_ms[exec_op] = if op_pulls[exec_op] == 1 {
            iter_ms
        } else {
            0.80 * op_ewma_ms[exec_op] + 0.20 * iter_ms
        };
    }

    best_choices
}
