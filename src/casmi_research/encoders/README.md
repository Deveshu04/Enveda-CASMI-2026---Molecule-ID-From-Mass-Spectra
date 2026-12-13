# Spectrum–structure encoders

Write-up: [Section 3](../../../docs/03-contrastive-encoders.md).

| Path | What it is |
|---|---|
| `cssm/cells/train.py` | contrastive spectrum–structure model, notebook training (mass-adjacent batches, PubChem decoys within 10 ppm, auxiliary fingerprint head) |
| `cssm/cells/run_standalone_trainer.py`, `cssm/cells/export_embeddings.py` | runs the standalone trainer inside a notebook; exports spectrum embeddings for other cells |
| `standalone/` | the same models off the notebook platform: `common.py` (models, bundle loading), `train_cssm.py` (hard-decoy mining, merged spectra, folds), `train_fwd.py`, and `cells/bundle_build.py`, which writes the array bundle these trainers read |
| `fpnet/cells/` | the fingerprint network's training notebook |
| `mist/` | MIST retraining (`mist_train.py`, `mist_data.py`), contrastive fine-tuning decoys (`mist_decoys.py`), retrieval and formula benchmarks, the released augmented encoders (`mist_aug*.py`), PubChem ranking (`mist_pubchem.py`), and a notebook cell for same-formula scores |
| `folds/` | structure clusters and five folds (`folds_build.py`), lookup of new structures (`folds_lookup.py`), the out-of-fold voter |
| `denovo/` | FRIGID generation conditioned on our encoders, its benchmarks, and decoder fine-tuning on natural products |
| `analysis/` | model comparison and the training-library score offset |

## How it was run

Notebook cells ran on hosted Kaggle GPU notebooks; `standalone/` ran in the A100 sessions of Section 8 and on notebook GPUs;
the `<config.json>` scripts ran as notebooks through `src/casmi_research/campaigns/kaggle_cpu.py`. MIST and FRIGID code and
checkpoints come from the Coley group's repositories (MIT); see `THIRD_PARTY_NOTICES.md`.
