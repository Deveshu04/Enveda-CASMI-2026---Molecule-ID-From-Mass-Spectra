# Result tables

Every figure and every number quoted in the README and in `docs/` is drawn from these tables. They hold measurements and
names only: no spectra, structures or molecule identifiers from the challenge data.

| file | rows | what it holds |
|---|---|---|
| `progression.csv` | one per evaluated configuration | date, phase (`own_pipeline` or `integration`), configuration, MRR@25 on the hidden test set, the community pipeline it was built on (`base_key`, see `bases.csv`), that pipeline's score and its source (`own_verbatim`: our unchanged run of it; `published`: the score its author published), and the component we added |
| `bases.csv` | one per community pipeline | key, author, title, link, licence, published score |
| `benchmark_scorers.csv` | scorer by subset | share of molecules whose correct structure each scorer ranks first among its candidate list (about 25 structures), on molecules unseen by the scorers |
| `benchmark_threshold.csv` | threshold by subset | the rank-1 swap rule of `docs/07-unseen-molecule-benchmark.md` at each margin threshold: `h` share of wrong-isomer leaders it corrects, `f` share of right leaders it displaces, `net` = 0.5 (8 h - 62 f), the expected change in correctly ranked molecules per 127 hidden-set molecules, with a 90% bootstrap interval (`net_lo`, `net_hi`) |
| `benchmark_rules.csv` | rule by subset | nine rank-1 swap rules, cross-validated (weights and threshold chosen on the other folds): `top1` of the rule's scores, then `net`, its interval, `h` and `f` as above |
| `workstreams.csv` | one per workstream | start, end and summary of each line of work (Fig. 6) |

Scores are MRR@25 on the scored development part of the CASMI 2026 hidden test set (about 130 of about 400 molecules), as
reported at evaluation time, rounded to three decimals.
