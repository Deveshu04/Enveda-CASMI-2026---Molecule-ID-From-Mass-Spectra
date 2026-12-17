# Isomer-aware structure identification from tandem mass spectra (CASMI 2026)

Deveshu Pathak

## Abstract

Identifying the 2D structure of a small molecule from its tandem mass spectra (MS/MS) is the central bottleneck of
untargeted metabolomics: most molecules detected in biological extracts are not in any spectral library, and many are not in
any database. This repository documents eleven weeks of work on that problem in the CASMI 2026 challenge
[[Healey2026]](docs/references.md#healey2026): a retrieval and learned re-ranking pipeline written from scratch (MRR@25 0.373
on the hidden test set), contrastive spectrum–structure encoders, re-scoring of same-formula isomers with spectrum simulators,
an isomer re-judge ranker trained only on molecules its models never saw, a benchmark of rank-1 swap rules on unseen
molecules, and the A100 campaign system that trained the models. The final configuration scored **0.532 public and 0.384
private**, 285th of 7,275 teams. The gap between those two numbers is the main result: our components were worth 0.000 on
the public split and +0.014 on the private one, and the community's entire public climb from 0.487 to 0.532 was worth
+0.012 private. Every score, Table 1 and every figure are drawn from the tables in [`results/`](results/README.md); offline
measurements name the script that produced them. Negative results are reported with the positive ones.

## Highlights

- **A complete pipeline from scratch** (Section 2): candidate retrieval by mass, library search, a fingerprint network, a
  contrastive model, fragment evidence and a LightGBM re-ranker, from 0.250 to 0.373 in six versions.
- **Isomer swap rules judged by a spectrum simulator** (Section 4): +0.004 to +0.008 on seven of the ten community pipelines
  they were added to, from a rule with two parameters. On the pipelines where they read 0.000 publicly they were still
  worth +0.014 privately.
- **The public split stopped carrying information** (Section 1, Fig. 2 and Fig. 7): our own pipeline, abandoned at 0.373
  public, scored 0.364 private against 0.370 for the 0.532 stack that replaced it.
- **Measured on molecules the models never saw** (Sections 3, 5, 7): structure-cluster folds, out-of-fold encoders, a
  re-judge ranker trained only on such molecules, a retrieval benchmark that exposed released encoders' memorisation of
  their training structures (Section 3), and a benchmark of rank-1 swap rules with held-out scorer checkpoints (Section 7).
- **A record of what did not transfer** (Section 9): offline gains from fine-tuned simulators and an uncapped swap rule did
  not hold on the hidden test set.

## Problem

Given the MS/MS spectra of one molecule, return up to 25 candidate structures, best first. The score is the mean reciprocal
rank of the first correct structure (MRR@25), where a structure is correct when the first block of its InChIKey matches the
answer's. The hidden test set holds about 400 natural-product molecules measured on a timsTOF instrument; during
development about 130 of them were scored. Details: [Section 1](docs/01-problem-and-evaluation.md).

## Approach

Fig. 1 places our components in a generic identification pipeline; the table below maps each to its write-up and code.

```mermaid
flowchart LR
    S["MS/MS spectra<br/>precursor m/z, adduct"] --> C["Candidate structures<br/>spectral libraries, PubChem,<br/>natural-product databases"]
    C --> E["Evidence per candidate<br/>library match, neural scorers,<br/>documentation prior"]
    S --> E
    E --> F["Fusion and ranking<br/>top 25 structures"]
    F --> R["Ranked list<br/>MRR@25"]
    O1["Contrastive spectrum-structure<br/>encoders: CSSM, FPNet, MIST"] -.-> E
    O2["Simulator re-scoring of<br/>same-formula isomers:<br/>ICEBERG, GLACIER"] -.-> E
    O3["Same-formula overlay<br/>for unseen structures"] -.-> F
    O4["Isomer swap rules and<br/>isomer re-judge ranker"] -.-> R
    O5["PubChem-isomer insertion"] -.-> F
    classDef ours fill:#257de0,stroke:#1757ac,color:#ffffff
    classDef base fill:#ffffff,stroke:#c2c2c2,color:#191919
    class O1,O2,O3,O4,O5 ours
    class S,C,E,F,R base
```

Figure 1. Where our components (blue) enter an identification pipeline. Encoders and simulator re-scoring add evidence
per candidate; the overlay and PubChem-isomer insertion change the fused list; swap rules and the re-judge ranker act on
ranks 1 and 2 of the final list.

| Section | Component | Code |
|---|---|---|
| [2](docs/02-baseline-pipeline.md) | our pipeline, formula ranker, library-search benchmarks, forward spectrum model | [`baseline/`](src/casmi_research/baseline/README.md) |
| [3](docs/03-contrastive-encoders.md) | contrastive spectrum–structure models, fingerprint network, MIST retraining and fine-tuning, cluster folds, de novo generation | [`encoders/`](src/casmi_research/encoders/README.md) |
| [4](docs/04-isomer-rescoring.md) | same-formula overlay, simulator-judged swap rules, simulator fine-tuning, PubChem-isomer insertion, simulated-spectra atlas | [`isomers/`](src/casmi_research/isomers/README.md) |
| [5](docs/05-isomer-rejudge-ranker.md) | isomer re-judge ranker with fold-safe features | [`rejudge/`](src/casmi_research/rejudge/README.md) |
| [6](docs/06-integration.md) | attaching components to community pipelines; the reference configuration | [`integration/`](src/casmi_research/integration/README.md) |
| [7](docs/07-unseen-molecule-benchmark.md) | rank-1 swap rules on molecules the scorers never saw | [`benchmark/`](src/casmi_research/benchmark/README.md) |
| [8](docs/08-compute-campaigns.md) | unattended A100 job controller and releases | [`campaigns/`](src/casmi_research/campaigns/README.md) |
| [9](docs/09-negative-results.md) | what did not work | |

## Results

Table 1. MRR@25 on the hidden test set, public split (about 31% of it, visible during the competition) and private split
(about 69%, revealed at the end). Own pipeline: each version that improved on the previous public best. Integration: for each
community pipeline (base, see Credits), the first of our configurations that reached our best public score on it, against
that base's own score. A star marks a base score from our own unchanged run of it; the rest are the authors' published
public scores, for which we have no private figure. Selection during the competition could only use the public column.

| Stage | Configuration | Base | Public | Private | Base public | Base private |
|---|---|---|---|---|---|---|
| Own pipeline | Retrieval with learned re-ranking | | 0.250 | 0.256 | | |
| Own pipeline | PubChem candidates and fingerprint network | | 0.269 | 0.265 | | |
| Own pipeline | Contrastive model and fragment evidence | | 0.331 | 0.313 | | |
| Own pipeline | Contrastive ensemble and simulator re-scoring | | 0.359 | 0.351 | | |
| Own pipeline | Post-hoc documentation prior | | 0.373 | 0.364 | | |
| Integration | Contrastive re-scoring of ranks 2-25 | C1 | 0.456 | 0.361 | 0.456 | 0.357 |
| Integration | Contrastive ensemble vote | C2 | 0.466 | 0.355 | 0.466* |  |
| Integration | Contrastive ensemble vote | C3 | 0.469 | 0.356 | 0.467* |  |
| Integration | Same-formula overlay, strength 1.0 | C4 | 0.476 | 0.35 | 0.472* |  |
| Integration | Same-formula overlay | C5 | 0.481 | 0.35 | 0.477* |  |
| Integration | Overlay and MIST re-sorting | C6 | 0.486 | 0.353 | 0.479* |  |
| Integration | Same-formula overlay | C7 | 0.477 | 0.354 | 0.480* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C8 | 0.495 | 0.354 | 0.487 | 0.358 |
| Integration | Swap rules and PubChem-isomer insertion | C9 | 0.501 | 0.346 | 0.492* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C10 | 0.504 | 0.365 | 0.500* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C11 | 0.509 | 0.362 | 0.505* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C12 | 0.506 | 0.36 | 0.506* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C13 | 0.513 | 0.36 | 0.509* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C14 | 0.513 | 0.354 | 0.509* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C15 | 0.515 | 0.36 | 0.511* |  |
| Integration | GLACIER isomer swap rules | C16 | 0.531 | 0.362 | 0.531 | 0.364 |
| Integration | Swap rules, arm b, 30 lists | C17 | 0.532 | 0.377 | 0.532 | 0.370 |

![Figure 2](figures/fig2_progression.png)

Figure 2. Every configuration we evaluated over time (points, public split), our best so far on the public split (blue),
the strongest community pipeline we had built on by then (orange), and our best so far on the private split (green), which
nobody could see until the competition closed. The public line climbs by 0.159 after mid-October; the private line moves by
0.022 over the same period. The shaded band is our own pipeline, before any public notebook.

![Figure 3](figures/fig3_contribution.png)

Figure 3. Each community pipeline (orange: filled for our unchanged run of it, open for its published score) against every
configuration of ours built on it (small blue points) and our best on it (blue). Losing and neutral bases are included;
the right column is our best gain over the base.

![Figure 6](figures/fig6_timeline.png)

Figure 6. Timeline of the six lines of work.

![Figure 7](figures/fig7_public_private.png)

Figure 7. Every configuration on both splits. The public axis spans 0.41, the private axis 0.26, and at the right-hand end
the points pile into a vertical column: the configurations that all scored 0.531 or 0.532 publicly range from 0.362 to 0.386
privately, about three molecules of real difference with no public signal to distinguish them. Our selected submission and
our best private submission, which we did not select, are both in that column.

Figures 4 and 5, the benchmark on unseen molecules, are in [Section 7](docs/07-unseen-molecule-benchmark.md). The private
standings are final. During the organisers' verification 150 teams were removed from the competition, which moved this
work from 293rd of 7,425 to 285th of 7,275 without any score changing.

## Repository layout

```
docs/                     write-up, Sections 1 to 9, and the reference list
figures/                  Figures 1 to 6 and Table 1, generated by scripts/make_figures.py
results/                  the tables behind every figure and quoted number
scripts/make_figures.py   regenerates figures/ from results/
src/casmi_research/       code by topic: baseline, encoders, isomers, rejudge, integration, benchmark, campaigns
tests/                    repository checks, figure and table checks, re-judge tests
```

## Reproducing the work

**Figures and tables** need Python 3.12 and `requirements/analysis.txt`:

    pip install -r requirements/analysis.txt
    python scripts/make_figures.py
    pytest

**Models and notebooks** need the challenge data, which is licensed for non-commercial research and is not distributed
here, plus `requirements/training.txt`. The code ran as notebooks on a hosted notebook platform with GPUs and in booked A100
sessions; each topic's README says how, in order. Paths default to `data/` and `runs/` and are set through
`CASMI_DATA_DIR`, `CASMI_RUNS_DIR` and `CASMI_KAGGLE_USER` (`src/casmi_research/config.py`). Dataset and notebook references
in job files use the placeholder `your-username`. Community notebooks used as bases are pulled into `ref/<name>/`.

No trained weights are distributed: the models were trained on the challenge data, and each topic's README names the
notebook or job that trains them.

## Limitations

- Public-split scores come from about 130 molecules, where a difference of 0.008 is one molecule. Every selection we made
  during the competition used that split, and Fig. 7 shows how little it resolved at the top.
- Most offline measurements use held-out training molecules; `enveda-np-examples` (250 molecules) is the only set that
  matches the test set on both instrument and chemistry, and it may be easier than the hidden molecules.
- The reference configuration is a community pipeline with our cells appended; its rebuild commands were not re-run from
  this repository.
- The re-judge ranker's effect on the hidden set is unresolved (Section 5).

## Citation

GitHub's "Cite this repository" uses [`CITATION.cff`](CITATION.cff). BibTeX:

```bibtex
@software{pathak2026casmi,
  author  = {Pathak, Deveshu},
  title   = {Isomer-aware structure identification from tandem mass spectra (CASMI 2026)},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/Deveshu04/Enveda-CASMI-2026---Molecule-ID-From-Mass-Spectra},
  license = {MIT}
}
```

## Credits

**Challenge and data.** The CASMI 2026 challenge and its data are by Enveda, hosted on Kaggle
[[Healey2026]](docs/references.md#healey2026); the data is licensed CC BY-NC 4.0. CASMI was founded by Emma Schymanski and
Steffen Neumann [[Schymanski2013]](docs/references.md#schymanski2013).

**Community pipelines.** Our components were attached to public Kaggle notebooks by guhongbin [[C1]](docs/references.md#c1),
ahmedberatozer with Dmitrii Gluzdov's pipeline and sanpier's neural re-rank [[C2]](docs/references.md#c2), alexchilton
[[C3]](docs/references.md#c3) [[C4]](docs/references.md#c4) [[C6]](docs/references.md#c6) [[C7]](docs/references.md#c7)
[[C8]](docs/references.md#c8) [[C9]](docs/references.md#c9) (C9 with analyticaobscura's in-test network re-rank at the weight
published by Rogers Johnson), busyaprime
[[C5]](docs/references.md#c5), omerfarukmerey [[C10]](docs/references.md#c10), jnliang [[C11]](docs/references.md#c11),
pablodiegoo [[C12]](docs/references.md#c12), ishankarnick [[C13]](docs/references.md#c13), mathleteutd
[[C14]](docs/references.md#c14), kozykappa [[C15]](docs/references.md#c15), sanpier [[C16]](docs/references.md#c16) and
cosmorin [[C17]](docs/references.md#c17). Their notebooks are not copied here except C17's scoring block in
`src/casmi_research/benchmark/scoring_region.py`, marked as adapted. The stage-1 scorer checkpoints of the benchmark are
jnliang's; the PubChem tier and simulator packages are ahmedberatozer's and Dmitrii Gluzdov's
[[Datasets]](docs/references.md#datasets).

**Methods and software.** MIST [[Goldman2023]](docs/references.md#goldman2023), ICEBERG [[Goldman2024]](docs/references.md#goldman2024), GLACIER
[[GLACIER]](docs/references.md#glacier) [[ms-pred]](docs/references.md#mspred), FRIGID
[[FRIGID]](docs/references.md#frigid), MassSpecGym [[Bushuiev2024]](docs/references.md#bushuiev2024), PubChem
[[Kim2023]](docs/references.md#kim2023), COCONUT [[Sorokina2021]](docs/references.md#sorokina2021), LightGBM
[[Ke2017]](docs/references.md#ke2017) and RDKit [[RDKit]](docs/references.md#rdkit). Third-party licences:
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Acknowledgements

GPU time came from Kaggle's free notebook GPUs and from A100 sessions on AIKosh.

## Licence

The code is released under the [MIT licence](LICENSE). The challenge data, the community notebooks and the third-party
models keep their own licences.
