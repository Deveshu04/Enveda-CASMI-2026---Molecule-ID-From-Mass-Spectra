# Third-party notices

This repository's own code is under the MIT licence (`LICENSE`). It uses, but does not include, the following.

| Component | Use here | Licence |
|---|---|---|
| MIST (coleygroup/mist), released encoders and code | retrained and fine-tuned encoders, the released augmented encoders as a reference (`src/casmi_research/encoders/mist/`) | MIT, Copyright (c) 2022 Samuel Goldman |
| ms-pred (coleygroup/ms-pred): ICEBERG and GLACIER | simulated spectra for isomer re-scoring, the atlas and the re-judge features | MIT, Copyright (c) 2023 Samuel Goldman |
| FRIGID (coleygroup/FRIGID) | de novo candidates (`src/casmi_research/encoders/denovo/`) | as released by its authors |
| Community notebooks C1 to C17 (`results/bases.csv`) | bases our cells were appended to; not copied, except the scoring block adapted from C17 in `src/casmi_research/benchmark/scoring_region.py` | Apache 2.0 (public notebooks on the hosting platform) |
| Public datasets listed under [Datasets] in `docs/references.md` | read at run time | as published by their owners |
| CASMI 2026 challenge data | training and evaluation; not distributed | CC BY-NC 4.0, Enveda |
| RDKit, LightGBM, PyTorch, NumPy, pandas, PyArrow, SciPy, matplotlib | dependencies | BSD-3-Clause, MIT, BSD-3-Clause, BSD-3-Clause, BSD-3-Clause, Apache 2.0, BSD-3-Clause, matplotlib licence (PSF-based) |
