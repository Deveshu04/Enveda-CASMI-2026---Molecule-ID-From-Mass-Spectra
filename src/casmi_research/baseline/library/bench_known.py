"""Provenance: original.

A ranker for a known structure measured on timsTOF: python bench_known.py <config.json>. Queries are the timsTOF spectra of enveda-np-examples and of
enveda-180 structures that public libraries also hold, with their own rows hidden. Candidates are the library structures within +-10 ppm of the
measured mass. Features are the spectrum similarities per candidate, where the candidate's spectra come from, and PubChem documentation counts.
Rankers are fitted across folds of structures, and enveda-np-examples, the group that matches the test, decides. The saved model is for later use."""
import json, os, sys, time, zlib
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from bench_library import clean, mass_of, match, weights
from clean_library import ADD, E

PPM = 10.0
DOCS = ('lsid', 'lpmid', 'lpatent', 'lsynonyms', 'lmesh', 'n_depositors', 'n_vendors', 'lotus_refs')


def features(mol):
    query, window = QUERIES[mol], WINDOWS[mol]
    per = {}
    n_q = len(query)
    for q, (spec, sign, adduct) in enumerate(query):
        for c in window:
            if SIGN[c] != sign:
                continue
            cos, ent, peaks = match(spec, SPEC[c])
            d = per.setdefault(KEY[c], dict(n=0, hit=0, ent={}, cos={}, same={}, peaks={}))
            d['n'] += 1
            d['hit'] += ent >= 0.5
            if ent > d['ent'].get(q, -1.0):
                d['ent'][q], d['peaks'][q] = ent, peaks
            d['cos'][q] = max(cos, d['cos'].get(q, -1.0))
            if ADDUCT[c] == adduct:
                d['same'][q] = max(ent, d['same'].get(q, -1.0))
    if MOL_KEY[mol] not in per:
        return None
    best = {}
    for k, d in per.items():
        for q, v in d['ent'].items():
            if v > best.get(q, (-1.0, None))[0]:
                best[q] = (v, k)
    votes = pd.Series([b[1] for b in best.values()]).value_counts().to_dict()
    target = TARGET[mol]
    rows = []
    for k, d in per.items():
        ents = list(d['ent'].values())
        info = STRUCT[k]
        rows.append(dict(mol=mol, key=k, truth=k == MOL_KEY[mol], votes=votes.get(k, 0) / n_q, ent_mean=sum(ents) / n_q, ent_max=max(ents), ent_min=min(ents) if len(ents) == n_q else 0.0,
                         same_mean=sum(d['same'].values()) / n_q, same_max=max(d['same'].values(), default=0.0), cos_mean=sum(d['cos'].values()) / n_q, cos_max=max(d['cos'].values()),
                         peaks=np.mean(list(d['peaks'].values())), covered=len(ents) / n_q, lib_n=np.log1p(d['n']), lib_hit=d['hit'] / d['n'], ppm=abs(info['mass'] - target) / target * 1e6,
                         n_libs=info['n_libs'], public=info['public'], enveda_only=info['enveda_only'], total=np.log1p(info['total']), n_cand=len(per), n_q=n_q, **{f: info[f] for f in DOCS}, in_pubchem=info['in_pubchem'], np_flag=info['np_flag']))
    return rows


def rank_of(d, column):
    r = d[column].groupby(d.mol).rank(ascending=False, method='min')
    return r[d.truth.values].set_axis(d.mol[d.truth.values].values)


def line(name, r):
    print(f'{name:34s} n {len(r):5d} mrr {(1 / r.clip(upper=1000)).mean():.4f} top1 {(r == 1).mean():.4f} rank2 {(r == 2).mean():.4f} lower {(r >= 3).mean():.4f}', flush=True)


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    pf = pq.ParquetFile(cfg['train'])
    meta = pf.read(columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz']).to_pandas()
    masses = {f: mass_of(f) for f in meta.molecular_formula.unique()}
    meta['mass'] = meta.molecular_formula.map(masses)
    is_np, is_env = (meta.ingest_lib == 'enveda-np-examples').values, (meta.ingest_lib == 'enveda-180').values
    public_keys = set(meta.inchikey14[~(is_np | is_env)])
    env_keys = set(meta.inchikey14[is_env]) & public_keys
    query_mask = (is_np | (is_env & meta.inchikey14.isin(env_keys).values)) & meta.adduct.isin(ADD).values
    shift = np.where(meta.ionization_mode.values == 'positive', E, 0.0)
    q = meta[query_mask]
    GROUP = {k: 'enveda' for k in env_keys}
    GROUP.update({k: 'np' for k in meta.inchikey14[is_np]})
    neutral = q.precursor_mz.values - shift[query_mask] - q.adduct.map(ADD).values
    TARGET = pd.Series(neutral, index=q.inchikey14.values).groupby(level=0).median().to_dict()
    centers = np.sort(np.fromiter(TARGET.values(), float))
    m = meta.mass.values
    i = np.searchsorted(centers, m)
    near = np.minimum(np.abs(m - centers[np.clip(i, 0, len(centers) - 1)]), np.abs(m - centers[np.clip(i - 1, 0, len(centers) - 1)])) <= m * PPM * 1e-6
    keep = np.flatnonzero((near & ~is_np) | query_mask)
    print(f'{len(TARGET)} molecules, {len(keep):,} rows to read {time.time() - T0:.0f}s', flush=True)
    SPEC, start = {}, 0
    prec, shifts = meta.precursor_mz.values, shift
    for g in range(pf.num_row_groups):
        rg = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        a, b = np.searchsorted(keep, [start, start + rg.num_rows])
        if b > a:
            sub = rg.take(keep[a:b] - start).to_pandas()
            for row, mz, it in zip(keep[a:b], sub.ms2_mzs, sub.ms2_normalized_intensities):
                x, y = clean(np.asarray(mz, float) - (shifts[row] if query_mask[row] else 0.0), it, prec[row])
                SPEC[row] = (x, y) + weights(x, y)
        start += rg.num_rows
    print(f'{len(SPEC):,} spectra read {time.time() - T0:.0f}s', flush=True)
    KEY, ADDUCT, SIGN = meta.inchikey14.values, meta.adduct.values, meta.ionization_mode.values
    # what is known about each structure, leaving out the hidden rows of the query itself comes below
    kept = meta.iloc[keep]
    ik = np.load(cfg['pc_ik14'], mmap_mode='r')
    wanted = np.array(sorted(kept.inchikey14.unique()), dtype=ik.dtype)
    rows_in = np.flatnonzero(np.isin(ik, wanted))
    print(f'{len(rows_in):,} PubChem rows of {len(wanted):,} structures {time.time() - T0:.0f}s', flush=True)
    docs = pd.DataFrame({'key': np.asarray(ik[rows_in]).astype(str), 'np_flag': np.load(f"{cfg['pc_dir']}/pc_np.npy", mmap_mode='r')[rows_in].astype(float)})
    for f in DOCS:
        docs[f] = np.load(f"{cfg['pc_dir']}/pc_{f}.npy", mmap_mode='r')[rows_in].astype(float)
    docs = docs.groupby('key').max()
    lib = kept[~kept.ingest_lib.isin(['enveda-np-examples'])]
    by = lib.groupby('inchikey14')
    STRUCT = {}
    for k, g in by:
        libs = set(g.ingest_lib)
        row = docs.loc[k] if k in docs.index else None
        STRUCT[k] = dict(mass=float(g.mass.iloc[0]), n_libs=len(libs), public=float(bool(libs - {'enveda-180'})), enveda_only=float(libs == {'enveda-180'}), total=len(g), in_pubchem=float(row is not None),
                         np_flag=float(row.np_flag) if row is not None else 0.0, **{f: float(row[f]) if row is not None else 0.0 for f in DOCS})
    QUERIES, WINDOWS, MOL_KEY = {}, {}, {}
    order = keep[np.argsort(m[keep])]
    order = order[~is_np[order]]
    order = order[np.isfinite(m[order])]
    sm = m[order]
    for k, g in q.groupby('inchikey14'):
        rows = [r for r in g.index if r in SPEC]
        if not rows:
            continue
        own = set(rows)
        QUERIES[k] = [(SPEC[r], SIGN[r], ADDUCT[r]) for r in rows]
        a, b = np.searchsorted(sm, [TARGET[k] * (1 - PPM * 1e-6), TARGET[k] * (1 + PPM * 1e-6)])
        WINDOWS[k] = [r for r in order[a:b] if r not in own and not (GROUP[k] == 'enveda' and is_env[r] and KEY[r] == k)]
        MOL_KEY[k] = k
    print(f'{len(QUERIES)} queries, median window {np.median([len(v) for v in WINDOWS.values()]):.0f} spectra {time.time() - T0:.0f}s', flush=True)
    tables = []
    with get_context('fork').Pool(cfg.get('workers', 4)) as pool:
        for n, got in enumerate(pool.imap_unordered(features, list(QUERIES), chunksize=8)):
            if got:
                tables.append(pd.DataFrame(got))
            if (n + 1) % 500 == 0:
                print(f'{n + 1}/{len(QUERIES)} {time.time() - T0:.0f}s', flush=True)
    d = pd.concat(tables, ignore_index=True)
    d['group'] = d.mol.map(GROUP)
    for f in ('votes', 'ent_mean', 'ent_max', 'same_mean', 'cos_mean', 'lsid', 'lsynonyms'):
        d[f + '_rank'] = d.groupby('mol')[f].rank(ascending=False, method='min')
        d[f + '_gap'] = d[f] - d.groupby('mol')[f].transform('max')
    d['vote_key'] = d.votes + d.ent_mean * 1e-3
    d.to_parquet('/kaggle/working/known_candidates.parquet')
    print(f'{d.mol.nunique()} molecules, median {d.groupby("mol").size().median():.0f} candidates {time.time() - T0:.0f}s', flush=True)
    import lightgbm as lgb
    spectral = [c for c in d.columns if c.startswith(('votes', 'ent_', 'same_', 'cos_')) or c in ('peaks', 'covered', 'lib_n', 'lib_hit', 'ppm', 'n_cand', 'n_q')]
    source = ['n_libs', 'public', 'enveda_only', 'total']
    documents = [c for c in d.columns if c.startswith(DOCS) or c in ('in_pubchem', 'np_flag')]
    fold = {k: zlib.crc32(k.encode()) % 5 for k in d.mol.unique()}
    d['fold'] = d.mol.map(fold)
    parts = {g: d[d.group == g] for g in ('np', 'enveda')}
    for g, p in parts.items():
        print(f'=== {g}', flush=True)
        line('vote', rank_of(p, 'vote_key'))
        line('ent_mean', rank_of(p, 'ent_mean'))
        line('lsid alone', rank_of(p, 'lsid'))
    def fit(train, feats, rounds=300):
        train = train.sort_values('mol')
        return lgb.train(dict(objective='lambdarank', learning_rate=0.04, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.7, lambda_l2=1.0, verbosity=-1, seed=0), lgb.Dataset(train[feats], label=train.truth.astype(int), group=train.groupby('mol', sort=True).size().values), rounds)
    for name, feats in (('spectra', spectral), ('spectra + source', spectral + source), ('spectra + documents', spectral + documents), ('all', spectral + source + documents)):
        for train_on, mask in (('np and enveda', np.ones(len(d), bool)), ('np', (d.group == 'np').values)):
            s = pd.Series(0.0, index=d.index)
            for f in range(5):
                s[d.fold == f] = fit(d[(d.fold != f) & mask], feats).predict(d.loc[d.fold == f, feats])
            d['score'] = s
            for g in ('np', 'enveda'):
                line(f'{name}, on {train_on} -> {g}', rank_of(d[d.group == g], 'score'))
    model = fit(d, spectral + source + documents)
    model.save_model('/kaggle/working/known_model.txt')
    json.dump(dict(feats=spectral + source + documents), open('/kaggle/working/known_model.json', 'w'))
    print(pd.Series(model.feature_importance('gain'), spectral + source + documents).sort_values(ascending=False).head(15).round(0).to_dict(), flush=True)
    os._exit(0)
