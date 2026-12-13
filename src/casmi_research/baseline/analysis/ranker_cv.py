"""Provenance: original.

Offline ranker experiments on the saved validation table (val_table.parquet)."""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold

PATH = sys.argv[1] if len(sys.argv) > 1 else 'out/main5/val_table.parquet'
VAL = pd.read_parquet(PATH)
VAL = VAL[VAL.groupby('mol').y.transform('max') > 0].sort_values('mol').reset_index(drop=True)
BASE = [c for c in VAL.columns if c not in ('smi', 'mol', 'y', 'in_lib')]
PARAMS = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, lambdarank_truncation_level=25, verbose=-1, n_jobs=4)

def mrr(df, score):
    d = df[['mol', 'y']].assign(s=score).sort_values(['mol', 's'], ascending=[True, False])
    d['rank'] = d.groupby('mol').cumcount() + 1
    hit = d[(d.y == 1) & (d['rank'] <= 25)].set_index('mol')['rank']
    return pd.Series(1.0 / hit.reindex(df.mol.unique()).values, index=df.mol.unique()).fillna(0.0)

def cv(features, params=PARAMS, rounds=250, folds=4, seed=0):
    oof = np.zeros(len(VAL))
    for tr, te in GroupKFold(folds).split(VAL, groups=VAL.mol):
        d = VAL.iloc[tr]
        m = lgb.train({**params, 'seed': seed}, lgb.Dataset(d[features], d.y, group=d.groupby('mol', sort=False).size().values), rounds)
        oof[te] = m.predict(VAL.iloc[te][features])
    r = mrr(VAL, oof)
    lib = VAL.groupby('mol').in_lib.first().reindex(r.index)
    # test mix: roughly 13 % of molecules have library spectra
    return dict(all=r.mean(), lib=r[lib].mean(), nolib=r[~lib].mean(), weighted=0.13 * r[lib].mean() + 0.87 * r[~lib].mean())

if __name__ == '__main__':
    print('rows', len(VAL), 'molecules', VAL.mol.nunique())
    print('baseline', cv(BASE))
    for drop in (['mf', 'mf_rel', 'mf_rk'], ['cs', 'cs_rel', 'cs_rk'], ['n_lib', 'coco']):
        print('without', drop[0], cv([c for c in BASE if c not in drop]))
