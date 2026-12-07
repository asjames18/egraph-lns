# Contributing to egraph-lns

Contributions are welcome!

## Development Setup

Requirements: Rust stable toolchain (`rustup`, `cargo`, `clippy`).

```bash
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

## Guidelines

- **Keep `#![forbid(unsafe_code)]`:** All code must remain 100% safe Rust.
- **Preserve cycle safety:** Any new operator or heuristic must pass `result.check(&egraph)` on cyclic e-graphs and negative node costs.
- **Benchmark algorithmic changes:** Include before/after cost and wall-time numbers (e.g., on `egraphs-good/extraction-gym` instances) in your PR description.

## Opening a Pull Request

1. Fork the repo and create a feature branch.
2. Add tests covering your change.
3. Verify `cargo test` and `cargo clippy --all-targets -- -D warnings` pass cleanly.
4. Open a pull request explaining the motivation and results.
