# References

Cited from the README and the documents in `docs/` by key.

## Challenge and data

<a id="healey2026"></a>**[Healey2026]** David Healey, Christoph Krettler, Tobias Kind, Marie Killian, Seth Drake, Erik DeBloois, Ivy Lightheart,
Yojana Gadiya, Pelle Simpson, Daniel Domingo-Fernandez, Viswa Colluru, August Allen, Walter Reade, Ashley Oldacre. *Enveda
CASMI 2026 - Molecule ID From Mass Spectra.* https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra, 2026.
Kaggle. Data provided by Enveda under CC BY-NC 4.0.

<a id="schymanski2013"></a>**[Schymanski2013]** E. L. Schymanski, S. Neumann. The Critical Assessment of Small Molecule Identification
(CASMI): challenges and solutions. *Metabolites* 3(3), 517–538 (2013).

<a id="kim2023"></a>**[Kim2023]** S. Kim et al. PubChem 2023 update. *Nucleic Acids Research* 51(D1), D1373–D1380 (2023).

<a id="sorokina2021"></a>**[Sorokina2021]** M. Sorokina, P. Merseburger, K. Rajan, M. A. Yirik, C. Steinbeck. COCONUT online: Collection of
Open Natural Products database. *Journal of Cheminformatics* 13, 2 (2021).

<a id="bushuiev2024"></a>**[Bushuiev2024]** R. Bushuiev et al. MassSpecGym: a benchmark for the discovery and identification of
molecules. *Advances in Neural Information Processing Systems* 37, Datasets and Benchmarks Track (2024).

## Methods and software

<a id="goldman2023"></a>**[Goldman2023]** S. Goldman, J. Wohlwend, M. Stražar, G. Haroush, R. J. Xavier, C. W. Coley. Annotating
metabolite mass spectra with domain-inspired chemical formula transformers (MIST). *Nature Machine Intelligence* 5, 965–979
(2023). Code: https://github.com/coleygroup/mist (MIT).

<a id="goldman2024"></a>**[Goldman2024]** S. Goldman, J. Li, C. W. Coley. Generating molecular fragmentation graphs with autoregressive
neural networks (ICEBERG). *Analytical Chemistry* 96, 3419–3428 (2024).

<a id="glacier"></a>**[GLACIER]** GLACIER: mass spectrum prediction as object detection. https://pmc.ncbi.nlm.nih.gov/articles/PMC13692681

<a id="mspred"></a>**[ms-pred]** S. Goldman et al. *ms-pred*: mass spectrum prediction models, including the ICEBERG and GLACIER
implementations used here. https://github.com/coleygroup/ms-pred (MIT).

<a id="frigid"></a>**[FRIGID]** M. Bohde et al. FRIGID, de novo generation of structures from MS/MS spectra (ICML 2026). Code
and checkpoints: https://github.com/coleygroup/FRIGID.

<a id="noutahi2024"></a>**[Noutahi2024]** E. Noutahi, C. Gabellini, M. Craig, J. S. C. Lim, P. Tossou. Gotta be SAFE: a new framework for
molecular design. *Digital Discovery* 3, 796–804 (2024).

<a id="wei2019"></a>**[Wei2019]** J. N. Wei, D. Belanger, R. P. Adams, D. Sculley. Rapid prediction of electron-ionization mass
spectrometry using neural networks (NEIMS). *ACS Central Science* 5(4), 700–708 (2019).

<a id="li2021"></a>**[Li2021]** Y. Li et al. Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound
identification. *Nature Methods* 18, 1524–1531 (2021).

<a id="oord2018"></a>**[Oord2018]** A. van den Oord, Y. Li, O. Vinyals. Representation learning with contrastive predictive coding.
arXiv:1807.03748 (2018).

<a id="rogers2010"></a>**[Rogers2010]** D. Rogers, M. Hahn. Extended-connectivity fingerprints. *Journal of Chemical Information and
Modeling* 50, 742–754 (2010).

<a id="butina1999"></a>**[Butina1999]** D. Butina. Unsupervised data base clustering based on Daylight's fingerprint and Tanimoto
similarity. *Journal of Chemical Information and Computer Sciences* 39, 747–750 (1999).

<a id="cormack2009"></a>**[Cormack2009]** G. V. Cormack, C. L. A. Clarke, S. Büttcher. Reciprocal rank fusion outperforms Condorcet and
individual rank learning methods. *SIGIR* (2009).

<a id="ke2017"></a>**[Ke2017]** G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural
Information Processing Systems* 30 (2017).

<a id="rdkit"></a>**[RDKit]** RDKit: open-source cheminformatics, version 2026.03.3. https://www.rdkit.org

## Community pipelines and resources

The pipelines our components were attached to (keys C1 to C17, `results/bases.csv`) and the public datasets our code reads.
Public notebooks on that platform are released under the Apache 2.0 licence.

<a id="c1"></a>**[C1]** guhongbin. casmi26 v465 v15 pop015. https://www.kaggle.com/code/guhongbin/casmi26-v465-v15-pop015

<a id="c2"></a>**[C2]** ahmedberatozer (pipeline by Dmitrii Gluzdov, neural re-rank by sanpier). casmi26-v26a-neural025-port.
https://www.kaggle.com/code/ahmedberatozer/casmi26-v26a-neural025-port

<a id="c3"></a>**[C3]** alexchilton. CASMI26 LB 0.467 | One Knob: RRF Offset 3 to 1.
https://www.kaggle.com/code/alexchilton/casmi26-lb-0-467-one-knob-rrf-offset-3-to-1

<a id="c4"></a>**[C4]** alexchilton. CASMI26 LB 0.472 | Leader-Safe, Ranks 2-25 at 0.75.
https://www.kaggle.com/code/alexchilton/casmi26-lb-0-472-leader-safe-ranks-2-25-at-0-75

<a id="c5"></a>**[C5]** busyaprime. LB 0.477 · Two 0.472 Fixes, Merged the Right Way.
https://www.kaggle.com/code/busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way

<a id="c6"></a>**[C6]** alexchilton. CASMI26 LB 0.479 | MIDX Exact Dedup Fill.
https://www.kaggle.com/code/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill

<a id="c7"></a>**[C7]** alexchilton. CASMI26 LB 0.480 | Neural Ensemble. https://www.kaggle.com/code/alexchilton/casmi26-lb-0-480-neural-ensemble

<a id="c8"></a>**[C8]** alexchilton. CASMI26 LB 0.487 | Peaks to Structures + Scorer.
https://www.kaggle.com/code/alexchilton/casmi26-lb-0-487-peaks-to-structures-scorer

<a id="c9"></a>**[C9]** alexchilton (in-test network re-rank by analyticaobscura). CASMI26 LB 0.488 | Peaks to Structures + Network.
https://www.kaggle.com/code/alexchilton/casmi26-lb-0-488-peaks-to-structures-network; used at network weight 0.35, the
setting and score (0.492) published by Rogers Johnson, https://www.kaggle.com/code/rogersjohnson/casmi26-l4-lam035

<a id="c10"></a>**[C10]** omerfarukmerey. CASMI26 0.500 | APRIOR Stack + FR after P5 Tail.
https://www.kaggle.com/code/omerfarukmerey/casmi26-0-500-aprior-stack-fr-after-p5-tail

<a id="c11"></a>**[C11]** jnliang. casmi-e068-keep1f-e180x. https://www.kaggle.com/code/jnliang/casmi-e068-keep1f-e180x

<a id="c12"></a>**[C12]** pablodiegoo. Enveda CASMI26 Starter Notebook. https://www.kaggle.com/code/pablodiegoo/enveda-casmi26-starter-notebook

<a id="c13"></a>**[C13]** ishankarnick. CASMI26 LB 0.509 | 47.7M Virtual Natural Products.
https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-509-47-7m-virtual-natural-products

<a id="c14"></a>**[C14]** mathleteutd. CASMI26 | Virtual NPs, Gated Rank 1 + Wider Fill.
https://www.kaggle.com/code/mathleteutd/casmi26-virtual-nps-gated-rank-1-wider-fill

<a id="c15"></a>**[C15]** kozykappa. casmi26-from-0-501-to-0-511-npx-e180x-vt.
https://www.kaggle.com/code/kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt

<a id="c16"></a>**[C16]** sanpier. CASMI26 LB 0.531 | Neural Rank-1 Swap. https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap

<a id="c17"></a>**[C17]** cosmorin. casmi26-0532-repro-iter17-keep1. https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1

<a id="datasets"></a>**[Datasets]** Public datasets read by our code: ahmedberatozer/casmi26-pubchem-tier (a PubChem tier),
ahmedberatozer/casmi26-iceberg and ahmedberatozer/casmi26-glacier (packaged ICEBERG and GLACIER), dmitriigluzdov/casmi26-pubchem-popularity-prior
and dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets, thedevastator/open-source-natural-product-annotations,
jnliang/casmi26-scorers-training-code and the jnliang/casmi26-scorer-* checkpoints (the held-out scorers of the benchmark),
metric/rdkit-2026-3-3-wheel. Each is at https://www.kaggle.com/datasets/<owner>/<name>. Two helper modules from the community
pipelines are imported by some analyses when present in `ref/` and are not distributed here: `frag_rescore.py`, the
MetFrag-lite re-scorer embedded in community pipelines such as romantamrazov's CASMI 2026 | Spectral Parallax
(https://www.kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax), and `casmi_engine/`.
