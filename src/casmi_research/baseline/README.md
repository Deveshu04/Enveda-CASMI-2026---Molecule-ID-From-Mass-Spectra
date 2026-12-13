# Our identification pipeline

Write-up: [Section 2](../../../docs/02-baseline-pipeline.md). Results: `results/progression.csv`, phase `own_pipeline`.

| Path | What it is |
|---|---|
| `cells/01_setup.py` … `cells/10_simulator_rescoring.py` | the pipeline notebook, as `# %%` cell files in run order: setup, fingerprints, spectrum kernels, fingerprint network, training library and candidate pool, fragment explanation, candidates and evidence, LightGBM re-ranker, test molecules, simulator re-scoring |
| `build_notebook.py` | joins cell files into a notebook |
| `forward_model/cells/` | the forward spectrum model (bidirectional NEIMS form) and its training notebook |
| `formula/bench_formula.py`, `formula/formula_rank.py` | the formula ranker: benchmark and training, then inference with the precursor-offset estimate |
| `library/` | library-search benchmarks (`bench_library.py`, `bench_known.py`), the same search per molecule (`clean_library.py`) and as a notebook cell |
| `analysis/` | ranker and documentation ablations on the saved validation table |

## How it was run

Each notebook ran on a hosted Kaggle GPU notebook with the challenge data attached, internet off, and the datasets listed in
`docs/references.md` (PubChem tier, COCONUT annotations, ICEBERG and GLACIER packages, our contrastive models). Build the
pipeline notebook with

    python src/casmi_research/baseline/build_notebook.py runs/retrieval-ranker.ipynb src/casmi_research/baseline/cells/*.py

The scripts with a `<config.json>` argument (formula, library) ran as CPU notebooks through
`src/casmi_research/campaigns/kaggle_cpu.py`. Dataset references use the placeholder `your-username`.
