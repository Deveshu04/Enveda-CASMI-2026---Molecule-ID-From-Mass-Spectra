# 7. A benchmark on molecules the scorers never saw

Code: [`src/casmi_research/benchmark/`](../src/casmi_research/benchmark/README.md). Tables: `results/benchmark_scorers.csv`,
`results/benchmark_rules.csv`, `results/benchmark_threshold.csv`.

## Question

The last two community pipelines move rank 1 only through a neural swap, and their scorers were trained on the training
molecules, so no validation on those molecules is honest. Is there a rank-1 swap rule worth adding, judged on molecules that
none of the scorers saw?

## Construction

One public resource makes this possible: stage-1 checkpoints of the four neural rank-1 scorers of C17 (V10, V9, V7
CrossPhys and V11), published with their training code, which never saw 7,718 training molecules held out by scaffold
[[Datasets]](references.md#datasets). 1,178 of those molecules are in our re-judge training sets (Section 5), which already
hold out-of-fold CSSM, fold-safe FPNet, GLACIER and ICEBERG scores for 25 candidates each. A GPU notebook
(`build_benchmark.py`) adds the four neural scores using C17's own scoring code (`scoring_region.py`, adapted from C17).

Two caveats are fixed in advance. Each neural scorer is one seed where the pipeline blends two, which makes the benchmark
conservative. GLACIER and ICEBERG were pretrained on public spectra that may include benchmark structures, so any rule that
uses them is judged on the two Enveda subsets only, which no public library holds.

## The scorers on unseen molecules

Fig. 4 shows how often each scorer ranks the answer first.

Figure 4. Share of molecules whose correct structure each scorer ranks first among its candidate list (about 25 structures),
on the Enveda timsTOF set (114 molecules), the Enveda natural-product examples (97) and all eight sources (1,116 to 1,178).

![Figure 4](../figures/fig4_benchmark.png)

The neural scorers are strong on the synthetic timsTOF chemistry (V10 0.76, V9 0.75) and weak on natural products (0.27 and
0.23), where GLACIER (0.55) leads, followed by our retrieval channel (0.52) and ICEBERG (0.45). The hidden test set is mostly natural products.

## Swap rules, decided before the results were read

A rule may replace the leader with a same-formula challenger. Let `h(t)` be the share of molecules where, with a wrong
isomer leading and the truth in the list, the rule at threshold `t` puts the truth first, and `f(t)` the share where it
displaces a right leader. With the rank composition of Section 1 (about 62 right leaders and 8 answers at rank 2 per 127
molecules), the expected change is `net(t) = 0.5 (8 h − 62 f)` molecules per 127. The decision rule, fixed before reading:
build a configuration only if the cross-validated net is at least 0.75 and the lower end of its 90% bootstrap interval is
above 0.

Nine rules were compared (`swap_rules.py`, `results/benchmark_rules.csv`). The rule of arm b (our second call of C17's
neural swap, Section 6), all six production scores with the four neural scorers agreeing, reached +1.19 [+0.82, +1.50] on the 208 Enveda molecules and passed; on the 96
natural-product examples alone it reached +0.27 [−0.38, +0.79], not significant. The best rule adds our out-of-fold CSSM to
the six scores, with weights fitted on the other folds: +1.38 [+1.01, +1.70] on the 208 Enveda molecules and +0.78 [+0.02,
+1.40] on the natural products, the only rule whose interval excludes zero there. Because nine rules were compared on four
subsets, these estimates are optimistic.

A further finding explains why arm b with a cap of 15 lists changed nothing measurable: the rule also fires on about 30% of
lists whose answer is absent, and the cap of 15 fills mostly with those.

## Threshold, and what happened on the hidden test set

Fig. 5 shows the expected net gain of the uncapped rule against its margin threshold.

Figure 5. Net molecules ranked first per 127 against the minimum fused margin of the challenger over the leader, with 90%
bootstrap intervals, for arm b's rule without a cap. The dashed line is the margin used on the hidden test set, where the
uncapped rule scored 0.531 against 0.532 for the same pipeline with the 15-list cap.

![Figure 5](../figures/fig5_threshold.png)

At a margin of 1.25 the benchmark estimated +1.86 on the timsTOF set and +0.67 on natural products, with no right leader
displaced among the 208 Enveda molecules. On the public split the uncapped rule scored 0.531 against 0.532 for the same
pipeline with the cap, so we read the benchmark as having failed to transfer and did not select it.

**The private split says the benchmark was right.** The uncapped rule scored 0.386 there against 0.384 for the capped
version we selected, making it the best of all 166 submissions we made. A 0.001 difference on about 130 public molecules
overruled a 208-molecule measurement on structures the scorers had never seen, and it was the 0.001 that was noise. The
benchmark counted rank-1 gains and
losses only, so it could not see an answer pushed from rank 2 to rank 3, and its molecules differ from the hidden set in
chemistry and in the scorers' seeds. A benchmark on unseen training molecules is necessary for honest selection here, but it
was not sufficient: the same gap between offline and hidden-set results appeared for the fine-tuned simulators (Section 4).
