# Third-party notices

This repository's own code is under the MIT licence (`LICENSE`). It uses, but does not include, the following, except the
one adapted file named below.

`src/casmi_research/benchmark/scoring_region.py` is adapted from cosmorin's casmi26-0532-repro-iter17-keep1
(https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1), licensed under the Apache License, Version 2.0
(`LICENSES/Apache-2.0.txt`). Changes: the scoring block of its e160 cell was decoded from the notebook and dedented.

| Component | Use here | Licence |
|---|---|---|
| MIST (coleygroup/mist), released encoders and code | retrained and fine-tuned encoders, the released augmented encoders as a reference (`src/casmi_research/encoders/mist/`) | MIT, Copyright (c) 2022 Samuel Goldman |
| ms-pred (coleygroup/ms-pred): ICEBERG and GLACIER [GLACIER] | simulated spectra for isomer re-scoring, the atlas and the re-judge features | MIT, Copyright (c) 2023 Samuel Goldman |
| FRIGID (coleygroup/FRIGID) | de novo candidates (`src/casmi_research/encoders/denovo/`) | Apache 2.0 |
| Community notebooks C1 to C17 (`results/bases.csv`) | bases our cells were appended to; not copied, except the scoring block adapted from C17 in `src/casmi_research/benchmark/scoring_region.py` | Apache 2.0 (public notebooks on the hosting platform); the licence text is in `LICENSES/Apache-2.0.txt` |
| Public datasets listed under [Datasets] in `docs/references.md` | read at run time | as published by their owners |
| CASMI 2026 challenge data | training and evaluation; not distributed | CC BY-NC 4.0, Enveda |
| RDKit, LightGBM, PyTorch, NumPy, pandas, PyArrow, SciPy, matplotlib | dependencies | BSD-3-Clause, MIT, BSD-3-Clause, BSD-3-Clause, BSD-3-Clause, Apache 2.0, BSD-3-Clause, matplotlib licence (PSF-based) |
