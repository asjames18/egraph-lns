# egraph-lns

**A zero-`unsafe`, anytime Large Neighborhood Search (LNS) DAG extractor for e-graphs — 0 losses across 342 `extraction-gym` benchmarks and 20× faster than 10s MILP.**

![Cost reduction vs faster-greedy-dag](assets/cost_reduction_vs_fgd.svg)

## What Problem Does This Solve?

Modern equality-saturation compilers and ML graph optimizers (such as `egg`, `egglog`, `tensat`, and `rover`) store millions of equivalent program rewrites inside a compact **e-graph**. Picking the lowest-cost valid DAG (common-subexpression-aware program) from that e-graph is NP-hard:

- **Fast greedy heuristics** (`faster-greedy-dag`, `bottom-up`) run quickly but often miss large subexpression-sharing wins.
- **Exact MILP solvers** (`HiGHS`, `CBC`) find optimal solutions on small graphs but frequently time out or return no solution on large neural-network e-graphs.

**`egraph-lns`** bridges the gap with a safe, minimal-dependency Rust library (`#![forbid(unsafe_code)]`) that plugs directly into [`egraph-serialize`](https://github.com/egraphs-good/egraph-serialize) and [`egraphs-good/extraction-gym`](https://github.com/egraphs-good/extraction-gym).

## Highlights

- **Zero `unsafe` code** (`#![forbid(unsafe_code)]`) and minimal dependencies (`egraph-serialize`, `indexmap`, `rustc-hash`).
- **77 wins – 264 ties – 0 losses** vs `faster-greedy-dag` across all **342 valid `extraction-gym` corpus instances** in `6.89 s` total (`50 ms` budget), plus 1 extra solve (`retail.json`, 996k nodes) where greedy timed out.
- **7 wins – 7 ties – 2 narrow losses** vs 10-second `HiGHS` MILP at **20× lower time budget** (`500 ms`).
- **100% cycle-safe**, verified on 342 real corpus graphs + **80,000 random cyclic e-graphs** (including negative node costs).

![Corpus 342 results by benchmark family](assets/corpus_342_by_family.svg)

## Quick Start

Add `egraph-lns` to your `Cargo.toml`, or run the bundled CLI example on any `egraph-serialize` JSON file:

```rust
use egraph_lns::{Extractor, JointShareLnsExtractor};
use egraph_serialize::EGraph;

let egraph = EGraph::from_json_file("egraph.json")?;
let extractor = JointShareLnsExtractor::with_budget_ms(50);
let result = extractor.extract(&egraph, &egraph.root_eclasses);
result.check(&egraph);
println!("DAG cost: {}", result.dag_cost(&egraph, &egraph.root_eclasses));
```

```bash
# Run bundled example (50 ms time budget)
cargo run --release --example extract_json -- path/to/egraph.json 50

# Run unit tests & lints
cargo test
cargo clippy --all-targets -- -D warnings
```

## Benchmark Summary

Evaluated on the native Rust [`egraphs-good/extraction-gym`](https://github.com/egraphs-good/extraction-gym) harness (`100%` verified acyclic via `result.check(&egraph)`). See the full report in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).

| Benchmark Suite | Baseline | Wins – Ties – Losses | Highlight |
| --- | --- | --- | --- |
| Full `extraction-gym/data/` corpus (`342` files, `50 ms`) | `faster-greedy-dag` | **77W – 264T – 0L** | `6.89 s` total wall; solves 996k-node `retail.json` |
| Full `extraction-gym/data/` corpus (`342` files, `50 ms`) | `bottom-up` | **80W – 262T – 0L** | Zero regressions |
| 27-instance benchmark suite (`50 ms` / `500 ms`) | `faster-greedy-dag` | **18W – 9T – 0L** | Up to `-76.3%` DAG cost (`set_covering/chess`) |
| 16 MILP-scored instances (`500 ms` vs `HiGHS @ 10 s`) | Exact MILP (`10 s`) | **7W – 7T – 2L** | `20×` lower time budget |

## How It Works

1. **Zero-Clone CSR Graph (`CompactEGraph`):** Packs e-classes and e-nodes into dense integer arrays with flat compressed-sparse-row adjacency for cache-friendly traversal.
2. **Phase 1 — Cycle-Safe Bottom-Up + Exact Local Polish:** Seeds with cycle-safe bottom-up extraction, then applies exact DAG-cost delta evaluation with $O(\deg)$ topological pruning and induced-subgraph cycle checking.
3. **Phase 2 — Fanout-Discounted Iterated Reweighted Bottom-Up (`irw-bu`):** Sweeps fanout-discounting weights to surface high-sharing DAG structures quickly.
4. **Phase 3 — Adaptive LNS (Discounted UCB1) + Dual Steiner Operators:** Combines `joint_share_pull` (rewires multiple active parents onto a shared subexpression), `joint_share_evict` (evicts shared positive-cost subexpressions with backoff), and bandit-selected destroy/repair neighborhoods.

## Contributing

Contributions, new benchmark datasets, and algorithmic improvements are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE).
