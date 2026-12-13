# Re-scoring same-formula isomers

Write-up: [Section 4](../../../docs/04-isomer-rescoring.md).

| Path | What it is |
|---|---|
| `cells/class_swap.py` | isomer swap rules by list class (D, E, O), judged by GLACIER or another signal; `SWAP_RULES` sets the rules |
| `cells/same_formula_overlay.py` | contrastive re-ordering of unseen same-formula candidates, training-library candidates frozen |
| `cells/pubchem_isomers.py` | PubChem isomers ranked by MIST, simulated by ICEBERG, inserted at rank 3 |
| `cells/pool_insert.py` | fixed ranks for the best structures of a pool the pipeline computed but left out |
| `pcisomer_inputs.py` | inputs of the PubChem-isomer simulator benchmark |
| `simulator_finetune/` | training data for the ICEBERG and GLACIER fine-tunes (jobs in `campaigns/jobs/ft-*`) |
| `atlas/` | GLACIER simulated spectra for the whole candidate pool: worker, packing, sync, and the A100 session builders |
| `novel_structures/` | biosynthetic derivatives of contrastive parents: generation and insertion cells, and the offline analyses on natural products |
| `analysis/` | isomer benchmark and an end-to-end simulation of the overlay cell |

## How it was run

The cells are appended to a community notebook with `src/casmi_research/integration/append_cells.py` and run inside it on a
hosted Kaggle GPU notebook; they read that notebook's candidate evidence table. The ICEBERG atlas ran in the A100 session of
11 to 12 November; the GLACIER atlas ran on hosted T4 GPUs (`atlas/build_glacier_atlas.py`). The offline analyses import
two community helper modules from `ref/` that are not distributed: `frag_rescore.py` (MetFrag-lite) and
`casmi_engine/derive.py` (a structure generator); see [Datasets] in `docs/references.md`.
