# 4. Re-scoring same-formula isomers

Code: [`src/casmi_research/isomers/`](../src/casmi_research/isomers/README.md).

Most remaining errors among listed answers are same-formula isomers ranked in the wrong order (Section 2). This section
covers the components that re-order isomers, and the one that adds isomers a list leaves out. Their effect on each community
pipeline is in Fig. 3 and Table 1 of the README.

## Same-formula overlay for unseen structures

Our encoders score structures from their own training library 0.3 to 0.45 standard deviations above unseen structures of
the same formula (held-out molecules, `encoders/analysis/train_offset.py`), so they cannot rank the two kinds against each
other. The overlay keeps training-library candidates in their slots and, in lists without a strong library match
(`library_max < 0.9`), re-orders the remaining same-formula candidates by the contrastive ensemble, with strength `alpha`.
On base C4: alpha 0.5 left the score at 0.472, alpha 1.0 raised it to 0.476, alpha 2.0 lowered it to 0.459. On C5 and C6 the
same overlay added +0.004 and +0.003.

## Isomer swap rules judged by GLACIER

A list with at least two candidates falls into one of three classes:

- **D**: a rule after the pipeline's own ranking replaced its rank 1;
- **E**: no rule replaced it, and its rank 2 is the leader of the pipeline's second engine;
- **O**: every other list.

A rule `(class, signal, margin)` swaps ranks 1 and 2 of the lists of that class whose rank 2 beats rank 1 on the signal by
more than the margin. The signal is GLACIER's simulated-spectrum similarity [[ms-pred]](references.md#mspred), already
computed by the pipeline for each candidate. The rules adopted were `E:gl` (any margin) and `O:gl > 0.1`.

| Base | Without | `E:gl` | `E:gl, O:gl > 0.1` |
|---|---|---|---|
| C8 | 0.487 | 0.491 | 0.495 |
| C9 | 0.492 | | 0.499 |
| C10 | 0.500 | | 0.504 |
| C11 | 0.505 | | 0.509 |
| C13 | 0.509 | | 0.513 |
| C14 | 0.509 | | 0.513 |
| C15 | 0.511 | | 0.515 |
| C12 | 0.506 | | 0.506 |
| C16 | 0.531 | | 0.531 |
| C17 | 0.532 | | 0.532 (with arm b, Section 6) |

The gain repeated on seven pipelines from 14 to 29 November (+0.004 to +0.008, one to two molecules moved to rank 1 on the
scored part) and vanished on C12 and on the last two, which carry their own neural rank-1 swap. Variants that judged the
class O swap with the pipelines' neural ensemble instead of GLACIER lost (0.456 at margin 1.0 and 0.421 at margin 0.5,
against 0.491 for our C8 configuration with `E:gl` alone), as did
lowering the pipeline's own GLACIER weight (0.450); gates by formula or engine consensus were neutral and a gate by
library match cost 0.004 (`results/progression.csv`).

## Fine-tuned simulators

ICEBERG's intensity model [[Goldman2024]](references.md#goldman2024) and GLACIER were fine-tuned in an A100 session on
timsTOF spectra of `enveda-180` with a replay of natural-product spectra (`campaigns/jobs/ft-*`). On held-out benchmarks the fine-tuned ICEBERG raised
top-1 isomer ranking from 0.602 to 0.639 on natural products and from 0.815 to 0.850 on `enveda-180`. On the hidden test set
the same model lowered base C8 from 0.487 to 0.477, and the fine-tuned GLACIER to 0.462. The benchmark gains did not transfer,
a pattern Section 7 meets again.

## PubChem isomers ranked by MIST, then by simulated spectra

For molecules without a strong library match, MIST (Section 3) ranks the PubChem structures of the list's two leading
formulas within the precursor window; ICEBERG simulates the best 150 at each spectrum's adduct and collision energy, and they
are re-ranked by entropy similarity [[Li2021]](references.md#li2021) to the measured spectra. The ten best that the list
leaves out enter at rank 3. On C9 this added +0.002 (0.499 to 0.501); 300 candidates, three formulas, or every molecule gave
the same score; on C10 it cost 0.003.

## Simulated-spectra atlases

Two atlases make simulator scores available for the whole candidate pool (`atlas/`). ICEBERG spectra for the pool's 478,122
structures were simulated in resumable shards by an A100 job in the session of 11 to 12 November (Section 8). GLACIER spectra
for 710,701 pool structures were simulated on hosted T4 GPUs and finished on 17 November. Before that run, a check against
the pipeline's own GLACIER scores on four molecules with 36 to 56 isomers each gave Spearman 0.9999 to 1.0 and a mean
absolute difference of at most 5×10⁻⁵, at 117 predictions per second on two T4 GPUs (`atlas/build_glacier_atlas.py`).

## Structures outside the databases

For molecules whose answer no database holds, the contrastive models choose up to 40 mass-compatible library and COCONUT
parents, and single biosynthetic transformations of those parents propose new structures, scored by contrastive cosine plus
parent consensus (`novel_structures/`). Offline, on the 250 natural-product examples, the reach of one transformation and
the gate of the insertion rule were measured (`novel_structures/analysis/`). On the hidden test set, three derivatives at
ranks 3 to 5 lowered our C5 configuration from 0.481 to 0.478, and derivatives of PubChem parents lowered our C13
configuration from 0.513 to 0.481.
