# 3. Spectrum–structure encoders

Code: [`src/casmi_research/encoders/`](../src/casmi_research/encoders/README.md).

Three families of models map a spectrum and a candidate structure to a comparable score. All were trained on the challenge's
training spectra, on hosted notebook GPUs and in A100 sessions (Section 8).

## Contrastive spectrum–structure model (CSSM)

Spectra (top peak tokens: m/z and square-root intensity, precursor, adduct, collision energy, instrument family) and
structures (8,192-bit Morgan r2/r3, atom-pair and torsion fingerprints) are embedded in one space and trained with a
contrastive loss [[Oord2018]](references.md#oord2018). Every batch is a run of training structures that are adjacent in
exact mass, each paired with PubChem decoys within 10 ppm, so the loss asks the model to choose the true structure among
near-isobaric alternatives, the situation at test time. The spectrum tower also predicts the fingerprint as an auxiliary
task. Later versions mine the hardest decoys under the current model and read the union of two spectra of the same
structure and adduct. Validation ranks the true structure among its PubChem decoys within 5 ppm.

Four models trained on notebook GPUs (v1 to v4) and three in the first A100 session were used as an ensemble; adding the
three A100 models to the four did not improve the hidden-set score (0.475 against 0.481 on base C5,
`results/progression.csv`). A standalone trainer (`standalone/train_cssm.py`) runs the same model off the notebook platform
from a pre-built bundle of arrays, so a GPU machine needs no RDKit or PubChem tier.

## Fingerprint network (FPNet)

A spectrum-to-fingerprint network trained on the same spectra, with validation structures held out by
`crc32(inchikey14) % 40 == 0` and the natural-product examples. Candidates are scored by the likelihood of their fingerprint
bits. It is part of the pipeline of Section 2 and a feature of the re-judge ranker (Section 5).

## MIST, retrained and contrastively fine-tuned

MIST [[Goldman2023]](references.md#goldman2023) predicts a fingerprint from formula-annotated peaks. We retrained its encoder
on the challenge's training spectra (`mist/mist_train.py`), then fine-tuned it with an InfoNCE term against same-formula
training structures and PubChem decoys (4.96 million decoys over 50,109 formulas). Fine-tuning raised the mean decoy MRR of
the two encoders from 0.648 to 0.660 and from 0.628 to 0.659, at a small cost in fingerprint Tanimoto.

Retrieval of the true structure among the PubChem structures of its formula, 2,255 held-out molecules, positive mode,
all groups except natural products (MRR / top 1 / top 25; `mist/mist_retrieval.py`):

| Encoders | MRR | Top 1 | Top 25 |
|---|---|---|---|
| retrained + released (msg) | 0.535 | 0.401 | 0.839 |
| retrained + retrained from msg weights | 0.533 | 0.387 | 0.852 |
| retrained alone | 0.528 | 0.389 | 0.843 |

**Released encoders memorise their training structures** (`mist/mist_aug_bench.py`). On natural products, the released augmented MIST encoders rank
the truth first 84.5% of the time, but 74 of those 84 molecules are MassSpecGym training structures
[[Bushuiev2024]](references.md#bushuiev2024). On 151 molecules outside MassSpecGym training, our retrained and fine-tuned pair
ranks the truth first 62.3% of the time (MRR 0.752), the best released encoder 25.2% (MRR 0.335). On 1,387 natural products
of the training data outside every MassSpecGym split, the released encoder reaches 35.3% (MRR 0.433) among a median of 127
same-formula PubChem decoys.

**Selecting on the right population.** Selecting encoders on "everything but natural products" weighted synthetic chemistry
heavily. On the natural products the retrained encoder never saw, the contrastive version scored 0.454 MRR against 0.481
for the plain retrained one, with a confidence interval that includes zero. A fixed-recipe natural-product adaptation of
the released encoder (fold 0, 53 held-out molecules, 1,000 steps) left fingerprint Tanimoto unchanged (0.7339 to 0.7334,
paired 95% interval −0.014 to +0.014), so it was not adopted.

In the pipelines of Section 6, MIST re-sorting of training-library candidates of a formula added +0.004 on top of the
same-formula overlay on C6 (0.482 to 0.486; the base alone scored 0.479), the best result of an encoder on the hidden test
set (Fig. 3 in the README).

## Folds by structure cluster

Out-of-fold models need folds that keep near-duplicates apart. `folds/folds_build.py` clusters 1,054,381 structures (275,810
training structures, the candidate pool and PubChem isomers) by generic scaffold, with Butina clustering
[[Butina1999]](references.md#butina1999) for acyclic structures, into 20,331 clusters, and assigns clusters to five folds.
Training structures within Tanimoto 0.8 of another fold are dropped from that fold's training set. `folds/folds_lookup.py`
maps any new structure to a cluster (by key, scaffold or nearest centroid). Five out-of-fold CSSMs trained this way give the
re-judge ranker (Section 5) a contrastive score for every structure from a model that never saw its cluster.

## De novo generation

FRIGID [[FRIGID]](references.md#frigid) writes molecules from a predicted fingerprint and a formula with a diffusion decoder.
We conditioned it on our retrained encoders and on the formula ranker of Section 2, and fine-tuned its decoder on
natural-product structures in SAFE notation [[Noutahi2024]](references.md#noutahi2024). Generated structures matched the
answer for 4 of 40 held-out molecules with the released encoder (3 of them seen natural products) and 1 of 28 with ours
outside natural products. The best structure from the released encoders, inserted at rank 3 of the hidden-set lists when
its fingerprint similarity reached 0.5, lowered the score by 0.001 (0.481 against 0.482).
The structures absent from every list remain the largest unreached share (Section 1).
