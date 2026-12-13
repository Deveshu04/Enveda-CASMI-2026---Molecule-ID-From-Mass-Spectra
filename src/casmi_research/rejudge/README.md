# Isomer re-judge ranker

Write-up: [Section 5](../../../docs/05-isomer-rejudge-ranker.md). Tests: `tests/rejudge/`.

| Path | What it is |
|---|---|
| `trainset.py`, `build_trainset_kernel.py` | held-out training molecules and their candidate sets, built in a CPU notebook |
| `rejudge_features.py` | fold-safe features from FPNet, out-of-fold CSSM, ICEBERG and GLACIER |
| `sim_shards.py`, `sim_job.py` | sharded, resumable simulator scoring (the A100 jobs `rj-ice`, `rj-gl`) |
| `train_ranker.py`, `build_train_kernel.py` | the LightGBM ranker with out-of-fold scores and cuts, trained in a CPU notebook on one or several sets |
| `gate.py` | the softmax gate that decides a promotion |
| `cells/rejudge_cell.py` | the notebook cell that re-judges each hidden-set list |

The A100 jobs that computed the features are in `src/casmi_research/campaigns/slots/rj/jobs/`; each holds byte copies of the
modules it needs, checked by `campaigns/module_copies.py`.

## How it was run

Training sets and the ranker were built in CPU notebooks; the feature jobs ran in the A100 sessions of 27 and 28 November;
the cell ran appended to community pipelines C13 and C15.
