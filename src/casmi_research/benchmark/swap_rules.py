"""Provenance: original.

Rank-1 swap rules on casmi26-bench-r1's held-out molecules (the decision rule was fixed before the results were read).

    python src/casmi_research/benchmark/swap_rules.py runs/bench_r1/bench_r1.csv

Each molecule with its truth in the 25-candidate list is used twice:
  right leader: the truth leads; a swap to any other candidate is a loss          -> f(t)
  wrong leader: the same-formula decoy with the best channel score leads          -> h(t) when the swap picks the truth
net(t) = 0.5 * (N2 * h(t) - N1 * f(t)) molecules per 127 of the hidden test set, which holds about N1 = 62 right leaders and
N2 = 8 answers at rank 2 per 127 molecules.
"""
import sys
import numpy as np
import pandas as pd

N1, N2 = 62, 8
N4 = ['v10', 'v9', 'cp', 'v11']
PROD4 = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
PROD6 = dict(ice=0.25, gl=0.25, v10=0.22, v9=0.10, cp=0.10, v11=0.08)


def zscores(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2 or x[ok].std() < 1e-9:
        return np.zeros(len(x))
    return np.where(ok, (x - x[ok].mean()) / x[ok].std(), 0.0)


def molecules(df, cols):
    out = []
    for mid, g in df.groupby('mid', sort=False):
        g = g.sort_values('channel_rank')
        if not g.truth.any():
            continue
        g = g.head(25) if g.head(25).truth.any() else pd.concat([g[~g.truth].head(24), g[g.truth]])
        t = int(np.flatnonzero(g.truth.to_numpy())[0])
        same = (g.formula == g.formula.iloc[t]).to_numpy()
        if same.sum() < 2 or g[N4].iloc[t].isna().any():
            continue
        Z = np.column_stack([zscores(g[c]) for c in cols])
        scored = np.isfinite(g[N4].to_numpy(float)).all(1)
        decoy = next(i for i in range(len(g)) if same[i] and i != t)
        out.append(dict(mid=mid, lib=g.lib.iloc[0], role=g.role.iloc[0], Z=Z, t=t, decoy=decoy, pool=np.flatnonzero(same & scored)))
    return out


def margins(M, w, agree=None):
    """Per molecule: best challenger margin over a right leader; best challenger margin over the decoy leader and whether it is the truth."""
    w = np.asarray(w, float)
    R = []
    for m in M:
        s, row = m['Z'] @ w, []
        for lead in (m['t'], m['decoy']):
            c = [i for i in m['pool'] if i != lead and (agree is None or (m['Z'][i, agree] > m['Z'][lead, agree]).all())]
            if not c:
                row += [-np.inf, False]
                continue
            b = max(c, key=lambda i: s[i])
            row += [s[b] - s[lead], b == m['t']]
        R.append((row[0], row[2], row[3]))
    return np.array([(a, b, c) for a, b, c in R], float)


def net(R, t):
    f, h = np.mean(R[:, 0] > t), np.mean((R[:, 1] > t) & (R[:, 2] > 0))
    return 0.5 * (N2 * h - N1 * f), h, f


def best_threshold(R):
    ts = np.unique(np.round(np.concatenate([R[:, 0], R[:, 1]])[np.isfinite(np.concatenate([R[:, 0], R[:, 1]]))], 3))
    ts = np.append(ts[ts > 0], [1e9])
    v = [net(R, t)[0] for t in ts]
    return float(ts[int(np.argmax(v))])


def fit(M, seed=0):
    """Pairwise logistic weights: truth minus same-formula decoy."""
    from sklearn.linear_model import LogisticRegression
    X = np.vstack([m['Z'][m['t']] - m['Z'][[i for i in m['pool'] if i != m['t']]] for m in M if len(m['pool']) > 1])
    sw = np.concatenate([np.full(len(m['pool']) - 1, 1.0 / (len(m['pool']) - 1)) for m in M if len(m['pool']) > 1])
    lr = LogisticRegression(fit_intercept=False, C=1.0, max_iter=500).fit(np.vstack([X, -X]), np.r_[np.ones(len(X)), np.zeros(len(X))], np.r_[sw, sw])
    w = lr.coef_[0]
    return w / np.abs(w).sum()


def cross(M, w=None, agree=None, k=5, reps=4):
    """Cross-validated net: weights (when w is None) and threshold from the other folds, applied to the held-out fold."""
    n, tot = len(M), []
    for r in range(reps):
        fold = np.random.default_rng(r).permutation(n) % k
        fired = np.zeros((n, 2))
        for j in range(k):
            tr = [M[i] for i in range(n) if fold[i] != j]
            te = np.flatnonzero(fold == j)
            wj = fit(tr) if w is None else w
            t = best_threshold(margins(tr, wj, agree))
            R = margins([M[i] for i in te], wj, agree)
            fired[te, 0], fired[te, 1] = R[:, 0] > t, (R[:, 1] > t) & (R[:, 2] > 0)
        tot.append(fired)
    F = np.mean(tot, axis=0)
    per = 0.5 * (N2 * F[:, 1] - N1 * F[:, 0])
    b = [per[np.random.default_rng(1000 + i).integers(0, n, n)].mean() for i in range(2000)]
    return per.mean(), np.percentile(b, 5), np.percentile(b, 95), F[:, 1].mean(), F[:, 0].mean()


def main(path):
    df = pd.read_csv(path)
    df['truth'] = df.truth.astype(bool)
    print(df.shape, 'molecules', df.mid.nunique(), df.drop_duplicates('mid').lib.value_counts().to_dict())
    sets = {'all': lambda m: True, 'enveda': lambda m: m['lib'].startswith('enveda'), 'np-examples': lambda m: m['lib'] == 'enveda-np-examples',
            'other': lambda m: not m['lib'].startswith('enveda')}
    rules = [('neural4, production weights', N4, [PROD4[c] for c in N4], None), ('neural4, all agree', N4, [PROD4[c] for c in N4], [0, 1, 2, 3]),
             ('neural4, fitted', N4, None, None), ('neural4 + CSSM, fitted', N4 + ['cssm'], None, None),
             ('neural4 + CSSM + FPNet, fitted', N4 + ['cssm', 'fpnet'], None, None),
             ('six, production weights', list(PROD6), list(PROD6.values()), None), ('six, neural agree', list(PROD6), list(PROD6.values()), [2, 3, 4, 5]),
             ('six, fitted', list(PROD6), None, None), ('six + CSSM, fitted', list(PROD6) + ['cssm'], None, None)]
    for sname, keep in sets.items():
        print(f'\n== {sname}')
        for name, cols, w, agree in rules:
            M = [m for m in molecules(df, cols) if keep(m)]
            if len(M) < 60:
                print(f'   {len(M)} molecules: skipped')
                break
            top = np.mean([m['pool'][int(np.argmax((m['Z'] @ (fit(M) if w is None else np.asarray(w)))[m['pool']]))] == m['t'] for m in M])
            v = cross(M, w, agree)
            print(f'   {name:32s} n {len(M):4d} top-1 {top:.3f}  net {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]  h {v[3]:.3f} f {v[4]:.4f}')


if __name__ == '__main__':
    main(sys.argv[1])
