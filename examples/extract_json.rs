use egraph_lns::{Extractor, JointShareLnsExtractor};
use egraph_serialize::EGraph;
use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: extract_json <path/to/egraph.json> [budget_ms] [seed]");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let budget_ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(42);

    let egraph = EGraph::from_json_file(&path).expect("failed to load e-graph JSON");
    let extractor = JointShareLnsExtractor::with_budget_and_seed(budget_ms, seed);

    let t0 = Instant::now();
    let result = extractor.extract(&egraph, &egraph.root_eclasses);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    result.check(&egraph);
    let dag_cost = result.dag_cost(&egraph, &egraph.root_eclasses);

    println!(
        "file={} classes={} nodes={} budget_ms={} elapsed_ms={:.2} dag_cost={:.6} acyclic=true",
        path.display(),
        egraph.classes().len(),
        egraph.nodes.len(),
        budget_ms,
        elapsed_ms,
        dag_cost
    );
}
