# Integration with community pipelines

Write-up: [Section 6](../../../docs/06-integration.md). Figure 3 and Table 1 of the README.

| Path | What it is |
|---|---|
| `append_cells.py` | appends `# %%` cell files to a base notebook folder, with `--set NAME=VALUE` and `--after <text>` |
| `build_unanimity.py` | adds the score-export line to C17's fusion cell and inserts the unanimity swap after it |
| `build_margin_rule.py` | the margin-rule variant of the reference configuration |
| `cells/arm_b_after_fusion.py` | calls C16/C17's neural rank-1 swap again as arm b, after the fusion |
| `cells/unanimity_swap.py` | the twelve-scorer unanimity swap |
| `cells/contrastive_scores.py`, `cells/cssm_list_scores.py`, `cells/contrastive_vote.py` | contrastive scores of each listed candidate and the rank-fusion vote |

Base notebooks are pulled into `ref/<name>/` with `kaggle kernels pull <owner>/<slug> -p ref/<name> -m`; outputs go to
`runs/kernels/<slug>/`, with the account from `CASMI_KAGGLE_USER`.

## Rebuilding the reference configuration

    kaggle kernels pull cosmorin/casmi26-0532-repro-iter17-keep1 -p ref/cosmorin-0532 -m
    python src/casmi_research/integration/append_cells.py casmi26-ref-armb "C17 + arm b" \
        src/casmi_research/integration/cells/arm_b_after_fusion.py \
        --base ref/cosmorin-0532 --after "def run_neon17_e160_12arch_fdb_fusion"
    python src/casmi_research/integration/build_unanimity.py casmi26-ref-u12 "C17 + arm b + unanimity" \
        --base runs/kernels/casmi26-ref-armb --after "C2_ARM, C2_CAP = 'b', 15" --set U12_DEPTH=2
    python src/casmi_research/integration/append_cells.py casmi26-ref "C17 + arm b + unanimity + GLACIER swaps" \
        src/casmi_research/isomers/cells/class_swap.py \
        --base runs/kernels/casmi26-ref-u12 --set "SWAP_RULES=[('E', 'gl', 0.0), ('O', 'gl', 0.1)]"

The notebook these commands produce was not re-run from this repository. It differs from the one evaluated in markdown
text, in a heading cell before the swap rules, and in the unanimity cell, whose counting branch (unused in the evaluated run)
is removed here.

## How it was run

Every configuration ran as a hosted Kaggle GPU notebook (internet off, nine hours at most) on the challenge's hidden test set.
