"""Provenance: original.

Library search for a known structure measured on a new instrument, with no trained model: python bench_library.py <config.json>.
Queries are the timsTOF spectra of enveda-np-examples and of a sample of enveda-180 structures that public libraries also hold. Their own
rows are hidden, the same structures' spectra from the other libraries stay, and every library structure within +-10 ppm is a candidate.
Spectrum pairs are scored by cosine and entropy similarity, and spectrum scores are aggregated per candidate in several ways."""
import json, os, re, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
import pyarrow.parquet as pq

MONO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.99491461956, S=31.972071, P=30.97376163, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
            Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965, Na=22.9897692809, K=38.96370668, Fe=55.9349375, Co=58.933195)
PPM, TOP, TOL_DA, TOL_PPM = 10.0, 100, 0.01, 20.0
META = ['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'instrument_type', 'precursor_mz']
AGG = ('cos_max', 'cos_mean', 'ent_max', 'ent_mean', 'ent_any_max', 'ent_any_mean', 'cos_any_max', 'ent_sum', 'vote')


def mass_of(formula):
    if not isinstance(formula, str) or set('+-') & set(formula):
        return np.nan
    try:
        return sum(MONO[a] * int(n or 1) for a, n in re.findall(r'([A-Z][a-z]*)(\d*)', formula))
    except KeyError:
        return np.nan


def clean(mz, it, precursor):
    """Most intense peaks below the precursor, sorted by m/z."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    keep = (mz < precursor - 1.5) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) > TOP:
        top = np.argpartition(it, -TOP)[-TOP:]
        mz, it = mz[top], it[top]
    o = np.argsort(mz)
    return mz[o], it[o]


def weights(mz, it):
    """(unit vector for cosine, unit-sum vector for entropy)."""
    if not len(mz):
        return it, it
    root = np.sqrt(it)
    p = it / it.sum()
    h = -(p * np.log(p)).sum()
    w = it ** (0.25 + h * 0.25) if h < 3 else it
    return root / np.linalg.norm(root), w / w.sum()


def xlogx(x):
    return x * np.log(np.maximum(x, 1e-12))


def match(a, b):
    """(cosine, entropy similarity, matched peaks) over peaks matched one to one."""
    if not len(a[0]) or not len(b[0]):
        return 0.0, 0.0, 0
    i = np.clip(np.searchsorted(b[0], a[0]), 1, max(len(b[0]) - 1, 1))
    if len(b[0]) == 1:
        j = np.zeros(len(a[0]), int)
    else:
        j = np.where(np.abs(b[0][i - 1] - a[0]) <= np.abs(b[0][i] - a[0]), i - 1, i)
    ok = np.abs(b[0][j] - a[0]) <= np.maximum(TOL_DA, a[0] * TOL_PPM * 1e-6)
    if not ok.any():
        return 0.0, 0.0, 0
    qi, lj = np.flatnonzero(ok), j[ok]
    order = np.argsort(-(a[2][qi] * b[2][lj]))
    _, first = np.unique(lj[order], return_index=True)
    qi, lj = qi[order[first]], lj[order[first]]
    x, y = a[3][qi], b[3][lj]
    return float(a[2][qi] @ b[2][lj]), float((xlogx(x + y) - xlogx(x) - xlogx(y)).sum() / np.log(4)), len(qi)


def similarity(a, b):
    """(cosine, entropy similarity) over peaks matched one to one."""
    return match(a, b)[:2]


def search(mol):
    q_rows, cand = QUERIES[mol], WINDOWS[mol]
    table = {}
    for q in q_rows:
        for c in cand:
            if SIGN[c] != SIGN[q]:
                continue
            cos, ent = similarity(SPEC[q], SPEC[c])
            table.setdefault(KEY[c], {}).setdefault(q, []).append((cos, ent, ADDUCT[c] == ADDUCT[q], c))
    if MOL_KEY[mol] not in table:
        return None
    n = len(q_rows)
    rows = []
    for k, per_q in table.items():
        same_cos, same_ent, any_cos, any_ent = {}, {}, {}, {}
        for q, hits in per_q.items():
            any_cos[q], any_ent[q] = max(h[0] for h in hits), max(h[1] for h in hits)
            same = [h for h in hits if h[2]]
            if same:
                same_cos[q], same_ent[q] = max(h[0] for h in same), max(h[1] for h in same)
        rows.append(dict(key=k, form=FORM[next(iter(per_q.values()))[0][3]], cos_max=max(same_cos.values(), default=0.0), cos_mean=sum(same_cos.values()) / n,
                         ent_max=max(same_ent.values(), default=0.0), ent_mean=sum(same_ent.values()) / n, ent_any_max=max(any_ent.values()),
                         ent_any_mean=sum(any_ent.values()) / n, cos_any_max=max(any_cos.values()), ent_sum=max(same_ent.values(), default=0.0) + sum(same_ent.values()) / n))
    d = pd.DataFrame(rows)
    best_per_q = {}
    for k, per_q in table.items():
        for q, hits in per_q.items():
            v = max(h[1] for h in hits)
            if v > best_per_q.get(q, (-1, None))[0]:
                best_per_q[q] = (v, k)
    votes = pd.Series([v[1] for v in best_per_q.values()]).value_counts()
    d['vote'] = d.key.map(votes).fillna(0.0) / n + d.ent_max * 1e-3
    truth = d[d.key == MOL_KEY[mol]].iloc[0]
    same_form = d[d.form == truth.form]
    out = dict(mol=mol, group=GROUP[mol], n_q=n, n_cand=len(d), n_form=len(same_form), truth_same_adduct=bool(truth.ent_max > 0), truth_lib_spectra=sum(len(h) for h in table[MOL_KEY[mol]].values()) // n,
               instruments=sorted({str(INSTRUMENT[h[3]]) for per in table[MOL_KEY[mol]].values() for h in per}))
    for a in AGG:
        out[a] = 1 + int((d[a] > truth[a]).sum())
        out[a + '_form'] = 1 + int((same_form[a] > truth[a]).sum())
    o = d.sort_values('ent_sum', ascending=False)
    out['top_ent_sum'], out['margin'] = float(o.ent_sum.iloc[0]), float(o.ent_sum.iloc[0] - (o.ent_sum.iloc[1] if len(o) > 1 else 0.0))
    out['top_ent_max'], out['truth_ent_max'] = float(d.ent_max.max()), float(truth.ent_max)
    return out


def report(rows, suffix=''):
    x = pd.DataFrame(rows)
    table = {}
    for a in AGG:
        r = x[a + suffix]
        table[a] = dict(n=len(r), mrr=(np.where(r <= 25, 1 / r, 0.0)).mean(), top1=(r == 1).mean(), top3=(r <= 3).mean(), top25=(r <= 25).mean())
    print(pd.DataFrame(table).T.round(3).to_string(), flush=True)


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    pf = pq.ParquetFile(cfg['train'])
    meta = pf.read(columns=META).to_pandas()
    masses = {f: mass_of(f) for f in meta.molecular_formula.unique()}
    meta['mass'] = meta.molecular_formula.map(masses)
    print(f'{len(meta):,} rows {time.time() - T0:.0f}s', flush=True)
    hidden = meta.ingest_lib == 'enveda-np-examples'
    public = set(meta.inchikey14[~meta.ingest_lib.isin(['enveda-np-examples', 'enveda-180'])])
    both = np.array(sorted(set(meta.inchikey14[meta.ingest_lib == 'enveda-180']) & public))
    picked = np.random.default_rng(0).choice(both, min(cfg['enveda'], len(both)), replace=False)
    query_mask = hidden | ((meta.ingest_lib == 'enveda-180') & meta.inchikey14.isin(picked))
    query = meta[query_mask]
    print(query.groupby('ingest_lib').inchikey14.nunique().to_dict(), f'{len(query):,} query rows', flush=True)
    GROUP = {}
    for k, lib in zip(query.inchikey14, query.ingest_lib):
        GROUP[k] = 'np' if lib == 'enveda-np-examples' else 'enveda'
    mol_mass = query.groupby('inchikey14').mass.first().dropna()
    centers = np.sort(mol_mass.values)
    m = meta.mass.values
    i = np.searchsorted(centers, m)
    near = np.minimum(np.abs(m - centers[np.clip(i, 0, len(centers) - 1)]), np.abs(m - centers[np.clip(i - 1, 0, len(centers) - 1)])) <= m * PPM * 1e-6
    # a library row may be a candidate of several molecules; rows of the hidden libraries are excluded per molecule below
    keep = np.flatnonzero((near & ~hidden.values) | query_mask.values)
    print(f'{len(keep):,} rows to read {time.time() - T0:.0f}s', flush=True)
    SPEC, start = {}, 0
    keep_set = np.sort(keep)
    for g in range(pf.num_row_groups):
        rg = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        a, b = np.searchsorted(keep_set, [start, start + rg.num_rows])
        if b > a:
            sub = rg.take(keep_set[a:b] - start).to_pandas()
            for row, mz, it in zip(keep_set[a:b], sub.ms2_mzs, sub.ms2_normalized_intensities):
                mz, it = clean(mz, it, meta.precursor_mz.values[row])
                SPEC[row] = (mz, it) + weights(mz, it)
        start += rg.num_rows
    print(f'{len(SPEC):,} spectra read {time.time() - T0:.0f}s', flush=True)
    KEY, FORM, ADDUCT, SIGN, INSTRUMENT, LIB = (meta[c].values for c in ('inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'instrument_type', 'ingest_lib'))
    QUERIES = {k: [r for r in g.index if r in SPEC] for k, g in query.groupby('inchikey14')}
    rows_by_mass = meta.iloc[keep][['mass']].dropna().sort_values('mass')
    MB, RB = rows_by_mass.mass.values, rows_by_mass.index.values
    WINDOWS, MOL_KEY = {}, {}
    for k, mass in mol_mass.items():
        a, b = np.searchsorted(MB, [mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)])
        own = set(QUERIES.get(k, []))
        WINDOWS[k] = [r for r in RB[a:b] if r not in own and LIB[r] != 'enveda-np-examples']
        MOL_KEY[k] = k
    mols = [k for k in mol_mass.index if QUERIES.get(k)]
    print(f'{len(mols)} molecules, median {np.median([len(WINDOWS[k]) for k in mols]):.0f} library spectra per window {time.time() - T0:.0f}s', flush=True)
    with get_context('fork').Pool(cfg.get('workers', 4)) as pool:
        got = []
        for i, r in enumerate(pool.imap_unordered(search, mols, chunksize=4)):
            if r is not None:
                got.append(r)
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(mols)} {time.time() - T0:.0f}s', flush=True)
    json.dump(got, open(cfg['out'], 'w'))
    print(f'{len(got)} of {len(mols)} molecules have a same-sign library spectrum of the truth {time.time() - T0:.0f}s', flush=True)
    for group in ('np', 'enveda'):
        part = [r for r in got if r['group'] == group]
        print(f'=== {group}, every candidate in the window (median {np.median([r["n_cand"] for r in part]):.0f} structures)', flush=True)
        report(part)
        print(f'=== {group}, candidates of the true formula (median {np.median([r["n_form"] for r in part]):.0f} structures)', flush=True)
        report(part, '_form')
        x = pd.DataFrame(part)
        x['hit'] = x.ent_sum == 1
        print('truth has a same-adduct library spectrum', round(x.truth_same_adduct.mean(), 3), 'hit rate', x.groupby('truth_same_adduct').hit.mean().round(3).to_dict(), flush=True)
        print('hit rate by top ent_sum', x.groupby(pd.cut(x.top_ent_sum, [0, .4, .6, .8, 1.0, 1.2, 1.5, 2.0]), observed=True).hit.agg(['size', 'mean']).round(3).to_dict('index'), flush=True)
        print('hit rate by margin', x.groupby(pd.cut(x.margin, [-.01, .02, .05, .1, .2, .4, 2.0]), observed=True).hit.agg(['size', 'mean']).round(3).to_dict('index'), flush=True)
    os._exit(0)
