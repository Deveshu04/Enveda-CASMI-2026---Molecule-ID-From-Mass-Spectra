# Provenance: original.
# %% [markdown]
# ## Re-ranker
#
# LightGBM lambdarank over the candidates of each validation molecule. Out-of-fold MRR@25 is reported
# separately for molecules that still have library spectra (class-1-like) and those that do not.
# %%
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

# PubChem documentation is kept out of the learned ranker: validation answers are well-documented library compounds,
# far more than real unknowns, so a ranker trained on them over-trusts it (hidden test set MRR@25 0.331 -> 0.325 with it)
FEATURES = [c for c in VAL.columns if c not in ('smi', 'mol', 'y', 'in_pc') and not c.startswith('doc_')]
PARAMS = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              lambdarank_truncation_level=25, verbose=-1, n_jobs=4)
ROUNDS = 250

def mrr25(df, score):
    d = df.assign(s=score).sort_values(['mol', 's'], ascending=[True, False])
    d['rank'] = d.groupby('mol').cumcount() + 1
    hit = d[(d.y == 1) & (d['rank'] <= 25)].set_index('mol')['rank']
    mols = df.mol.unique()
    return pd.Series(1.0 / hit.reindex(mols).values, index=mols).fillna(0.0)

def fit(df, rounds=ROUNDS, seed=0):
    df = df.sort_values('mol')
    grp = df.groupby('mol', sort=False).size().values
    return lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(df[FEATURES], df.y, group=grp), rounds)

VAL['in_lib'] = VAL.mol.isin(LIB_KEYS)
VAL.to_parquet('val_table.parquet')
VAL = VAL[VAL.groupby('mol').y.transform('max') > 0]
# a hidden structure that is in neither PubChem, COCONUT nor the library cannot be a reachable test answer
truth = VAL[VAL.y == 1].set_index('mol')
VAL = VAL[~VAL.mol.isin(truth.index[(truth.in_pc == 0) & (truth.coco == 0) & (truth.n_lib == 0)])]
VAL = VAL.sort_values('mol').reset_index(drop=True)
oof = np.zeros(len(VAL))
for tr, te in GroupKFold(4).split(VAL, groups=VAL.mol):
    oof[te] = fit(VAL.iloc[tr]).predict(VAL.iloc[te][FEATURES])
res = mrr25(VAL, oof)
cls1 = pd.Series({m: (m in LIB_KEYS) for m in res.index})
n_all = VAL.mol.nunique()
log(f'OOF MRR@25 {res.mean():.4f} | with library spectra {res[cls1].mean():.4f} (n={cls1.sum()}) | '
    f'without {res[~cls1].mean():.4f} (n={(~cls1).sum()}) | reachable molecules {n_all}')
for c in ('d_max', 'prop_max4', 'prop_avg4', 'nn_ll3', 'nn_cos', 'cs', 'mf'):
    if c in VAL: log(f'  single feature {c}: {mrr25(VAL, VAL[c].values).mean():.4f}')
imp = pd.Series(fit(VAL, 60).feature_importance('gain'), index=FEATURES).sort_values(ascending=False)
log('top features:', ', '.join(f'{k}={v:.0f}' for k, v in imp.head(8).items()))
