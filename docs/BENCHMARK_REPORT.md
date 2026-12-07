# Joint-Share-LNS Benchmark & Packaging Report (`EXP-023`)

## Executive Summary

`JointShareLnsExtractor` is a standalone, zero-`unsafe`, zero-new-dependency anytime e-graph DAG extractor packaged in two ready-to-publish local forms (pending owner approval):
1. **Upstream PR Patch for `egraphs-good/extraction-gym`** (`pr-extraction-gym/joint-share-lns.patch` + `PR_DESCRIPTION.md`) — applies cleanly to upstream `903ba0f` (`git apply --check`), passes `cargo fmt -- --check`, `cargo clippy --tests` (0 warnings in our files), and the full upstream `cargo test --release` suite (**11/11 tests, including all 80,000 random cyclic e-graphs in `check0..check7` and all `test_data/` JSONs, in 25.87s**).
2. **Standalone Rust Crate (`egraph-lns`)** (`egraph-lns/`) — `#![forbid(unsafe_code)]`, 3 minimal dependencies (`egraph-serialize`, `indexmap`, `rustc-hash`), passes `cargo fmt -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --release` (unit + doc tests), `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`, and includes a CLI example (`examples/extract_json.rs`).

## Headline Benchmark Results (from `EXP-022` Native Rust Harness)

![Cost reduction vs upstream Rust faster-greedy-dag](plots/cost_reduction_vs_fgd.svg)

![Full 342-instance extraction-gym corpus audit by family](plots/corpus_342_by_family.svg)

| Suite | Comparison | Record (W–T–L) | Verification / Speed |
| --- | --- | --- | --- |
| Full `extraction-gym/data/` corpus (`342` valid files @ `50 ms`, 4 workers) | vs `faster-greedy-dag` | **`77W – 264T – 0L`** (+1 FGD timeout solve) | `342/342` native `result.check(&egraph)` in **`6.89 s`** wall |
| Full `extraction-gym/data/` corpus (`342` valid files @ `50 ms`) | vs `bottom-up` | **`80W – 262T – 0L`** | Zero regressions across all 14 families |
| 27-instance benchmark suite (`50 ms` & `500 ms`) | vs `faster-greedy-dag` | **`18W – 9T – 0L`** | `54/54` native `result.check(&egraph)` |
| 27-instance benchmark suite (`50 ms`) | vs `bottom-up` | **`20W – 7T – 0L`** | Zero regressions |
| 16 MILP-scored instances (`500 ms` vs `HiGHS @ 10 s`) | vs exact MILP (`10 s`) | **`7W – 7T – 2L`** | `20x` lower time budget |

## Key Engineering Finding in `EXP-023`
Running the full upstream `Makefile` CI (`make nits` + `make test`) revealed that upstream `src/test.rs` runs **80,000 random e-graphs** (`check0..check7`, 10,000 each) against every registered extractor. Without an iteration cap in test builds, a 50ms anytime solver would time out upstream GitHub Actions CI (~66+ min). Adding an optional `pub max_iters: Option<usize>` builder (`with_max_iters(2)` under `#[cfg(test)]` in `src/main.rs`) keeps production/benchmark behavior 100% unchanged while exercising all 3 solver phases across all 80,000 upstream random e-graphs in **25.87s**.

## Local Artifacts (No External Publish Performed)
- Upstream PR patch: `genesis/experiments/exp-023-pr-and-crate-package/pr-extraction-gym/joint-share-lns.patch`
- Upstream PR description: `genesis/experiments/exp-023-pr-and-crate-package/pr-extraction-gym/PR_DESCRIPTION.md`
- Standalone Rust crate: `genesis/experiments/exp-023-pr-and-crate-package/egraph-lns/`
- Reproducible SVG plots: `genesis/experiments/exp-023-pr-and-crate-package/report/plots/`
