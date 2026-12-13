# Benchmark on molecules the scorers never saw

Write-up: [Section 7](../../../docs/07-unseen-molecule-benchmark.md). Figures 4 and 5. Tables: `results/benchmark_*.csv`.

| Path | What it is |
|---|---|
| `build_benchmark.py` | writes the GPU notebook that scores 1,178 held-out molecules with the stage-1 checkpoints of C17's four neural scorers |
| `scoring_region.py` | C17's scoring block, decoded and dedented (adapted from C17; see its provenance line) |
| `swap_rules.py` | nine rank-1 swap rules, cross-validated, with bootstrap intervals |
| `swap_threshold.py` | the margin threshold of arm b's rule and the effect of a 15-list cap |

## How it was run

`build_benchmark.py` needs C17's metadata in `ref/cosmorin-0532/` and the re-judge training sets as datasets; the notebook
ran on a hosted Kaggle GPU in about 21 minutes. The two analyses run locally on its output table:

    python src/casmi_research/benchmark/swap_rules.py runs/bench_r1/bench_r1.csv
    python src/casmi_research/benchmark/swap_threshold.py runs/bench_r1/bench_r1.csv
