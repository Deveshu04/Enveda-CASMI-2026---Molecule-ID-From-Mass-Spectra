# 9. What did not work

Ideas that were built, measured and rejected. Scores are from `results/progression.csv` and are public-split unless stated;
"base" is the community pipeline the change was added to, or our own configuration where stated. Every rejection below was
decided on the public split, which Section 1 shows was a poor guide at the top of the range. The last row is one we now know
we got wrong.

| Idea | Measurement | Result |
|---|---|---|
| Learned ranker for known natural products instead of plain library voting | 248 `enveda-np-examples` molecules, folds by structure | 91.5% top 1 either way (Section 2) |
| PubChem documentation as a ranker feature | hidden test set | 0.331 → 0.325 (Section 2) |
| Contrastive re-scoring of every list | hidden test set, base C1 | 0.456 → 0.403 |
| Stronger same-formula overlay (alpha 2.0) | hidden test set, base C4 | 0.472 → 0.459 |
| Seven contrastive models instead of four | hidden test set, our C5 configuration | 0.481 → 0.475 |
| Library-search rank-1 swap at margin 0.4 | hidden test set, our C6 configuration | 0.482 → 0.437 |
| Natural-product adaptation of the released MIST encoder | 53 held-out molecules, fold 0 | Tanimoto 0.7339 → 0.7334, interval includes zero (Section 3) |
| De novo structures from FRIGID at rank 3 | hidden test set, our C6 configuration | 0.482 → 0.481 (Section 3) |
| Biosynthetic derivatives of database parents | hidden test set | 0.481 → 0.478 (our C5 configuration); 0.513 → 0.481 (our C13 configuration) |
| ICEBERG and GLACIER fine-tuned on timsTOF spectra | benchmark gains, hidden test set base C8 | 0.487 → 0.477 and 0.462 (Section 4) |
| Class O swaps judged by the pipelines' neural ensemble | hidden test set, our C8 configuration with `E:gl` (0.491) | 0.456 (margin 1.0), 0.421 (margin 0.5) |
| Wider external-library rule with a MIST overlay | hidden test set, our C13 configuration | 0.513 → 0.505 |
| Isomer re-judge ranker | hidden test set, bases C13 and C15 | unchanged, with an unresolved self-test failure (Section 5) |
| Neural rank-1 swap on 30 instead of 15 simulator-blind lists | hidden test set, base C16 | unchanged (0.531) |
| Twelve-scorer unanimity swap | hidden test set, base C17 | unchanged (0.532) |
| Arm b without a cap, at fused margin 1.25 | unseen-molecule benchmark +0.67 to +1.86; base C17 | public 0.532 → 0.531, but private 0.384 → 0.386. Not a negative result after all: our best submission, rejected on its public score (Section 7) |

Three patterns run through the table:

1. **Offline gains did not transfer when the validation set was wrong for the question**, either because its chemistry
   differed from the hidden set (fine-tuned simulators) or because the models had already seen its structures (released
   encoders). The one measurement built on genuinely unseen molecules, the swap benchmark of Section 7, turned out to be
   right where the public split was wrong.
2. **Rank-1 changes are expensive.** With about eight right leaders for every answer at rank 2, every rule that moved rank 1
   on many lists lost; the rules that won (Section 4) touched few lists and used a simulator rather than the pipelines' own
   neural scorers.
3. **Absent answers dominate the remaining error.** About 40% of the scored molecules have no correct structure anywhere in
   the list (Section 1); generating new structures (FRIGID, biosynthetic derivatives) did not reach them at a useful rate.
