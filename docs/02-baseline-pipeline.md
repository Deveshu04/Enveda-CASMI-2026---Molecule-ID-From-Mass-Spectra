# 2. Our identification pipeline

Code: [`src/casmi_research/baseline/`](../src/casmi_research/baseline/README.md).

## Design

A complete notebook pipeline written from scratch between 29 September and 21 October 2026:

1. **Candidates.** Structures within ±10 ppm of each molecule's neutral mass (per adduct hypothesis) from the training
   library joined with COCONUT [[Sorokina2021]](references.md#sorokina2021), plus a memory-mapped PubChem tier of about
   106 million structures [[Kim2023]](references.md#kim2023) [[Datasets]](references.md#datasets).
2. **Evidence per candidate.** Spectral library match (cosine and entropy similarity [[Li2021]](references.md#li2021) to the
   consensus spectra of each structure and adduct), a fingerprint network that predicts Morgan, atom-pair and torsion
   fingerprints [[Rogers2010]](references.md#rogers2010) from the spectrum, a contrastive spectrum–structure model
   (Section 3), fragment explanation of the peaks, and PubChem documentation counts.
3. **Ranking.** A LightGBM lambdarank model [[Ke2017]](references.md#ke2017) trained on held-out simulations of the test
   setting: training molecules removed from the library and the pool, then queried as if unseen.
4. **Isomer re-scoring.** ICEBERG and GLACIER simulate the spectra of same-formula candidates and re-score them
   [[Goldman2024]](references.md#goldman2024) [[ms-pred]](references.md#mspred).

## Progression

| Version | Change | MRR@25 |
|---|---|---|
| v1 | retrieval by mass and library search, LightGBM re-ranker | 0.250 |
| v2 | PubChem candidate tier, fingerprint network | 0.269 |
| v3 | contrastive spectrum–structure model, fragment features, InChIKey14 de-duplication | 0.331 |
| v4 | PubChem documentation counts as ranker features | 0.325 |
| v5 | ensemble of three contrastive models, ICEBERG and GLACIER re-scoring of isomers | 0.359 |
| v6 | documentation applied after ranking (weight 0.15), ranker trained only on reachable answers | 0.373 |

Source: `results/progression.csv`, phase `own_pipeline`; the same runs form the left part of Fig. 2 in the README.

**Documentation belongs after the ranker, not inside it (v4 to v6).** Validation answers are well-documented library
compounds, far more than real unknowns, so a ranker that sees PubChem documentation learns to over-trust it: 0.331 fell to
0.325. Applied after ranking at a fixed small weight, with training molecules whose answer is unreachable removed from the
ranker's training set, the same signal gave 0.373.

## Measurements behind the design

**Library search has a usable confidence signal** (`library/bench_library.py`). Plain voting over library spectra, with the
query molecule's own spectra hidden and the true precursor mass, ranks the right structure first for 90.7% of 248 `enveda-np-examples` molecules (MRR 0.944) and 78.9% of 398
`enveda-180` molecules that public libraries also hold (MRR 0.866). The margin to the runner-up separates sure from unsure
matches: at a margin of 0.4 or more (64% of molecules) the first structure is right 98.7% of the time; below 0.1 (15%),
56.8%. How spectra are combined matters on noisy timsTOF data: on `enveda-180`, best single match by cosine reaches 50.3%,
entropy similarity 71.1%, per-spectrum voting 78.9%.

**A learned ranker does not beat voting on known natural products** (`library/bench_known.py`). LightGBM rankers trained on
2,490 timsTOF queries of structures that public libraries also hold, in folds by structure, all reach 91.5% at rank 1 on the
248 natural products, the same as plain voting with the measured precursor mass (91.5%, against 90.7% with the true mass); PubChem documentation alone reaches 71.8%. All 21 remaining errors are same-formula isomers,
mostly close neighbours (a methoxy group moved, another sugar linkage), whose spectra are nearly identical (cosine 0.88
against 0.93). About 8.5% error looks close to the limit of MS/MS evidence of this kind, which is why Sections 4 and 5 turn
to isomers.

**Molecular formula is close to solved without external tools** (`formula/bench_formula.py`). A small LightGBM ranker over about 68 candidate formulas
per molecule, using precursor error, subformula-explained intensity and composition, with folds grouped by formula:

| Features | NP top 1 | NP top 2 | NP top 3 | `enveda-180` top 1 |
|---|---|---|---|---|
| all, including PubChem counts | 93.5% | 96.8% | 98.0% | 96.0% |
| no PubChem counts (the saved model) | 92.8% | 96.0% | 97.2% | 95.4% |
| no PubChem counts, trained on `enveda-180` only | 68.4% | 74.8% | 77.2% | 94.5% |
| no composition | 81.5% | 89.5% | 95.6% | 90.6% |
| spectrum and mass only | 51.2% | 64.1% | 70.6% | 55.0% |

Trained only on the synthetic `enveda-180` chemistry, the ranker falls to 68.4% on natural products: the 250 natural-product
molecules carry much of the gain, and the same chemistry shift shapes every model in this repository. With the electron-mass
correction, 95.2% of true formulas in `enveda-np-examples` lie within 3 ppm. Because the hidden precursors may or may not
carry that correction, `formula/formula_rank.py` estimates the offset from the test molecules themselves; with an added
+1.6 ppm offset it still reaches 93.5% top 1 on 250 hold-outs.

## Forward spectrum model

A spectrum predictor in the bidirectional NEIMS form [[Wei2019]](references.md#wei2019): a forward head over fragment m/z,
a reverse head over neutral losses from the precursor and a learned gate, conditioned on the fingerprint, element counts,
adduct, collision energy and instrument family, and trained on all training spectra with timsTOF up-weighted. It ranks
candidates by cosine between predicted and observed spectra.
