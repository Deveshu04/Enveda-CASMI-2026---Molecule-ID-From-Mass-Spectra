# 6. Integration with community pipelines

Code: [`src/casmi_research/integration/`](../src/casmi_research/integration/README.md).

## Why integrate

From 21 October, public notebooks for this challenge [[C1]](references.md#c1) to [[C17]](references.md#c17) combined many
scorers, library tiers and rules into pipelines that our own pipeline (0.373, Section 2) did not match. We treated each
strong public pipeline as a fixed base and measured our components on top of it: the base run unchanged, then the base with
one of our cells appended, so that any difference is the effect of that cell. Seventeen bases were used in turn as better
ones appeared; `results/bases.csv` credits each, and every configuration is in `results/progression.csv`.

## How a component attaches

Our cells are appended after the last cell of a base notebook (`append_cells.py`) or right after a named cell
(`--after`). They read what the base already computed, mainly its per-candidate evidence table
(`frozen_candidate_evidence.parquet`: library match, ICEBERG and GLACIER scores), its intermediate submissions and its
in-memory scorer states, change only `submission.csv`, check that the result is well formed (one row per molecule, at most
25 distinct candidates), and leave the file as it was on any error. In a development run on the visible molecules they run as
a dry run and report what they would change.

## Measured gains

Fig. 3 and Table 1 of the README pair each base with our configurations on it. In short:

- **Contrastive re-scoring hurt at first and was neutral once restricted.** On C1, re-scoring every list at strength 0.5 lost
  (0.403 against 0.456); protecting library-matched molecules recovered part of it (0.432); restricting it to ranks 2 to 25
  left the base unchanged (0.456). The same models as a rank-fusion vote [[Cormack2009]](references.md#cormack2009) added
  +0.002 on C3.
- **The same-formula overlay and MIST re-sorting** (Sections 3 and 4) added +0.004 on C4 and C5 and +0.007 on C6, and cost
  0.003 on C7.
- **The isomer swap rules judged by GLACIER** (Section 4) added +0.004 to +0.008 on seven pipelines from C8 to C15.
- **On C16 and C17 nothing we added changed the public score.** Both bases already contain a neural rank-1 swap and, in C17,
  a twelve-scorer fusion of ranks 2 to 25 that keeps rank 1 fixed, so the lists left for our rules to correct were few.
  On the private split the same components were worth +0.014, which no measurement available at the time could see.

## Components for the last two bases

**Neural swap, arm b, after the fusion.** C16 and C17 contain a neural rank-1 swap (`_c2_run`) applied to lists that the
simulators did not score. We call the same swap again for lists that ICEBERG or GLACIER did score (arm b, at most 15 lists,
largest fused margin first), and place it after C17's ranks 2 to 25 fusion: placed before it, a swapped-down leader could fall
below rank 2, so a wrong swap would cost more than half a molecule.

**Twelve-scorer unanimity swap** (`cells/unanimity_swap.py`). On simulator-scored lists without a strong library match, a
candidate with the leader's formula takes rank 1 when all eight self-trained scorers of C17's fusion and all four of its
neural rank-1 scorers prefer it.

**Margin rule** (`build_margin_rule.py`). Arm b without the 15-list cap, on every list whose fused margin reaches 1.25, the
threshold chosen on unseen molecules in Section 7. It scored 0.531 against 0.532.

## Reference configuration

The configuration selected as final is C17 with, in order after its fusion cell: arm b of the neural swap, the twelve-scorer
unanimity swap at rank 2 (`U12_DEPTH = 2`), and the GLACIER swap rules `E:gl, O:gl > 0.1`. It scored 0.532 public, the same
as C17 unchanged, and 0.384 private against C17's 0.370.

The components compose almost additively on the private split, which is the only place their effect is visible:

| Configuration on C17 | Public | Private |
|---|---|---|
| C17 verbatim | 0.532 | 0.370 |
| + arm b after the fusion, + GLACIER swaps | 0.532 | 0.377 |
| + twelve-scorer unanimity swap at rank 2 | 0.532 | 0.378 |
| both (selected) | 0.532 | 0.384 |
| arm b uncapped at fused margin >= 1.25 (not selected) | 0.531 | 0.386 | It is rebuilt from a pulled copy of C17 with the commands in
[`integration/README.md`](../src/casmi_research/integration/README.md); the notebook it produces was not re-run from this
repository.
