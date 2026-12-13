# Provenance: original. The swap called here (`_c2_run`) is the neural rank-1 swap cell of community pipelines C16 and C17
# (sanpier, https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap); this cell calls it again with other arguments.
# %% [markdown]
# ## Ours: neural rank-1 swap arm b, after the ranks 2-25 fusion
#
# The cell below calls the neural rank-1 swap above again, unchanged except `C2_ARM = 'b'`, after the ranks 2-25 fusion so that a swapped leader stays at rank 2: on lists that ICEBERG or GLACIER scored, the agreed challenger with the largest fused margin takes rank 1 (cap 15).
# %%
# ours: the neural rank-1 swap above, run again after the ranks 2-25 fusion as arm b (lists ICE or GL scored, cap 15)
C2_ARM, C2_CAP = 'b', 15
try:
    _c2_run()
except Exception:
    _c2tb.print_exc()
    if not IS_RERUN:
        raise
    print('[c2b] unexpected error: submission.csv left as it was', flush=True)
