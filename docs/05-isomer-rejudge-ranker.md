# 5. Isomer re-judge ranker

Code: [`src/casmi_research/rejudge/`](../src/casmi_research/rejudge/README.md), A100 jobs in
[`src/casmi_research/campaigns/slots/rj/`](../src/casmi_research/campaigns/README.md).

## Question

Can a ranker trained only on molecules its models never saw re-judge rank 1 against same-formula challengers, and move it
only when it is almost surely wrong? Section 1 sets the bar: a swap rule must fire about eight times as readily on lists
whose answer is at rank 2 as on lists whose leader is right, and the pipelines' own scorers were trained on the very
molecules a validation would use.

## Training sets

`trainset.py` draws held-out training molecules and builds, for each, a candidate set like a hidden-set list: the PubChem
isomers of the true formula within the precursor window and same-mass structures from the candidate pool, ordered by a
channel score (fingerprint network z-score plus 0.25 × documentation z-score), with the truth kept wherever it falls. Six
sets (s1 to s6) were built, 19,198 molecules in total, each with a fold assignment from the structure clusters of Section 3.

Every feature is fold-safe: the molecule's own structure cluster never trained the model that scores it.

| Feature group | Source | Where computed |
|---|---|---|
| fingerprint likelihood | FPNet, fold by `crc32(molecule) % 5` | A100 job `rj-fpnet` |
| contrastive cosine | the five out-of-fold CSSMs of Section 3 | A100 job `rj-cssm` |
| simulated-spectrum similarity | ICEBERG and GLACIER, run as the pipelines run them | A100 jobs `rj-ice`, `rj-gl` (sharded, resumable) |
| precursor mass error, heavy atoms, N, O, S, P and halogen counts | candidate structure | CPU |

Each of the four model scores enters as the raw value, its rank and z-score within the candidate set, and its gap to the
best candidate. A second ranker without the simulator features covers molecules the simulators cannot score.

## Ranker and gate

A LightGBM ranker [[Ke2017]](references.md#ke2017) is trained on all sets with out-of-fold scores. At inference a softmax
over the challenger and the leader (temperature 1) gives the probability that the challenger is right; the gate promotes the
challenger to rank 1 and moves the leader to rank 2 only above a cut chosen on the out-of-fold scores, with a Wilson lower
bound on precision. Lists measured only as `[M+Na]+` and lists with a strong library match are left alone. The notebook
cell (`cells/rejudge_cell.py`) computes the same features for each hidden-set list within the notebook's time budget and
leaves the submission unchanged on any failure.

Out-of-fold coverage and precision of the gate (`results/rejudge_ranker.csv`):

| Ranker | Training molecules | Cut | Out-of-fold coverage | Out-of-fold precision |
|---|---|---|---|---|
| v5 | about 8,000 | margin 8.5 | 12.1% | 78% |
| v6 | about 12,000 | p ≥ 0.95 | 8.56% | 98.7% |
| v6 | about 12,000 | p ≥ 0.90 | 11.67% | 95.9% |
| v7 | 19,198 | p ≥ 0.85 | | 94.45% |
| v7 | 19,198 | p ≥ 0.80 | | 92.58% |

## Result on the hidden test set

Every configuration with the re-judge cell scored the same as the same pipeline without it: 0.513 on C13 (versions v5 to
v7, cuts 0.80 to 0.95) and 0.515 on C15 (v7 at 0.85 and 0.92), `results/progression.csv`.

This is not evidence that the gate never fired. In the development runs the cell's own self-test failed: GLACIER scores
recomputed inside the notebook drifted from the reference by 0.011 to 0.069 against a tolerance of 0.01, so the cell judged
no molecule there, and the scored runs do not report how often it fired. Whether the gate is inert or offsetting on hidden
molecules is therefore open. The tolerance check is the first thing to revisit. Out-of-fold precision is measured at the
training sets' own mix of right and wrong leaders, not at the hidden set's eight-to-one mix, so it does not show directly
whether the gate clears the bar of Section 1; its out-of-fold firing rates on right and wrong leaders would.
