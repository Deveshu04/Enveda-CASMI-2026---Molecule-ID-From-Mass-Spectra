# Result tables

Every figure, Table 1 and every hidden-test-set score quoted in the README and in `docs/` are drawn from these tables;
offline measurements are quoted in `docs/` with the script that produced them. The tables hold measurements and names
only: no spectra, structures or molecule identifiers from the challenge data.

| file | rows | what it holds |
|---|---|---|
| `progression.csv` | one per evaluated configuration | date, phase (`own_pipeline` or `integration`), configuration, `score` (public split) and `private`, the community pipeline it was built on (`base_key`, see `bases.csv`), that pipeline's `base_score` and `base_private` and the source of its public score (`own_verbatim`: our unchanged run of it; `published`: the score its author published, in which case we have no private figure), and the component we added |
| `bases.csv` | one per community pipeline | key, author, title, link, licence, published score |
| `benchmark_scorers.csv` | scorer by subset | share of molecules whose correct structure each scorer ranks first among its candidate list (about 25 structures), on molecules unseen by the scorers |
| `benchmark_threshold.csv` | threshold by subset | the rank-1 swap rule of `docs/07-unseen-molecule-benchmark.md` at each margin threshold: `h` share of wrong-isomer leaders it corrects, `f` share of right leaders it displaces, `net` = 0.5 (8 h - 62 f), the expected change in correctly ranked molecules per 127 hidden-set molecules, with a 90% bootstrap interval (`net_lo`, `net_hi`) |
| `benchmark_rules.csv` | rule by subset | nine rank-1 swap rules, cross-validated (weights and threshold chosen on the other folds): `top1` of the rule's scores, then `net`, its interval, `h` and `f` as above |
| `rejudge_ranker.csv` | ranker version and cut | out-of-fold coverage and precision of the isomer re-judge ranker (Section 5), from its training logs; molecule counts of v5 and v6 are approximate |
| `workstreams.csv` | one per workstream | start, end and summary of each line of work (Fig. 6) |

Scores are MRR@25 on the CASMI 2026 hidden test set, rounded to three decimals. The public split is about 31% of that set
(roughly 130 molecules) and was the only one visible during the competition; the private split is the remaining 69% and was
revealed at the end. The private ranking was still provisional when these were taken, so the scores are final but positions
may move if a team is removed for a rules violation. The rank composition used in the benchmark weights (about 62 right
leaders and 8 answers at rank 2 per 127 molecules) was estimated from diagnostic evaluations on the public split.
