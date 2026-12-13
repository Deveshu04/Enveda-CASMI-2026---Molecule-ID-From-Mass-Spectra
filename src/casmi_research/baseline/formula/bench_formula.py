"""Provenance: original.

Formula of a timsTOF molecule from its spectra alone: python bench_formula.py <config.json>. Every formula within +-10 ppm of the neutral mass
is a candidate, scored by its precursor error, the intensity its subformulas explain at several tolerances and its composition. PubChem counts
only choose which formulas are kept when there are too many, and are printed as a baseline. Positive enveda rows lose one electron mass, as the
hidden test. A ranker is fitted across folds of true formulas, the ranks of the true formula are printed for each group and single feature,
and a model on every molecule is saved for formula_rank.py."""
import json, os, re, sys, time, zlib
from multiprocessing import get_context
import numpy as np, pandas as pd
import pyarrow.parquet as pq

H, E = 1.00782503207, 0.00054858
EL = dict(C=12.0, H=H, N=14.0030740048, O=15.99491461956, P=30.97376163, S=31.972071, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473)
NAMES = list(EL)
Na, K = 22.9897692809, 38.96370668
# adduct -> (neutral mass to precursor, a fragment's subformula to its m/z)
ADD = {'[M+H]+': (H - E, H - E), '[M+Na]+': (Na - E, H - E), '[M+K]+': (K - E, H - E), '[M+NH4]+': (EL['N'] + 4 * H - E, H - E), '[M-H2O+H]+': (-EL['O'] - H - E, H - E),
       '[M-2H2O+H]+': (-2 * EL['O'] - 3 * H - E, H - E), '[M-H]-': (-H + E, -H + E), '[M-H2O-H]-': (-EL['O'] - 3 * H + E, -H + E), '[M+Cl]-': (EL['Cl'] + E, -H + E),
       '[M+CH2O2-H]-': (12.0 + H + 2 * EL['O'] + E, -H + E)}
PPM, TOP_PEAKS, MAX_SPECTRA, MAX_FORMULAS = 10.0, 60, 6, 400
TOLS = (3.0, 5.0, 10.0, 20.0)
hets = np.array(np.meshgrid(np.arange(4), np.arange(5), np.arange(7), np.arange(5), np.arange(4), np.arange(3), np.arange(16), np.arange(36), indexing='ij')).reshape(8, -1).T
HET_NAMES = ['P', 'S', 'F', 'Cl', 'Br', 'I', 'N', 'O']
HET_MASS = hets @ np.array([EL[n] for n in HET_NAMES])
order = np.argsort(HET_MASS)
hets, HET_MASS = hets[order], HET_MASS[order]


def parse(formula):
    if not isinstance(formula, str) or set('+-') & set(formula):
        return None
    v = dict.fromkeys(NAMES, 0)
    for a, n in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
        if a not in v:
            return None
        v[a] += int(n or 1)
    return v


def candidates(target):
    """Element counts [C, H, P, S, F, Cl, Br, I, N, O] of chemically plausible formulas within PPM of the neutral mass."""
    tol = target * PPM * 1e-6
    n = np.searchsorted(HET_MASS, target + tol)
    rem, het = target - HET_MASS[:n], hets[:n]
    found = []
    for k in range(int(0.012 * target) + 2):
        c = np.floor((rem + tol) / 12.0).astype(int) - k
        hn = np.rint((rem - 12.0 * c) / H).astype(int)
        err = np.abs(rem - 12.0 * c - hn * H)
        P, S, F, Cl, Br, I, N, O = het.T
        halo = F + Cl + Br + I
        ok = (c >= 1) & (hn >= 0) & (err <= tol) & (hn + halo <= 2 * c + 2 + N + P) & ((hn + N + P + halo) % 2 == 0)
        ok &= (N <= 1.5 * c) & (O <= 1.5 * c) & (P <= 0.5 * c) & (S <= 0.8 * c) & (halo <= 1.5 * c) & (hn <= 3.5 * c)
        if ok.any():
            found.append(np.column_stack([c[ok], hn[ok], het[ok]]))
    return np.concatenate(found) if found else np.zeros((0, 10), int)


def fragment_masses(c, h, row):
    """Masses without hydrogen of all combinations of a formula's heavy atoms, and the most hydrogens each may carry."""
    P, S, F, Cl, Br, I, N, O = row
    counts = [c, P, S, F, Cl, Br, I, N, O]
    masses = [12.0, EL['P'], EL['S'], EL['F'], EL['Cl'], EL['Br'], EL['I'], EL['N'], EL['O']]
    size = np.prod([x + 1 for x in counts], dtype=float)
    if size > 150_000:
        return None, None
    grid = np.meshgrid(*[np.arange(x + 1) for x in counts], indexing='ij', sparse=True)
    m = sum(g * w for g, w in zip(grid, masses)).ravel()
    cap = np.minimum(h, (2 * grid[0] + grid[7] + grid[1] + 3) + 0 * sum(grid)).ravel()
    return m, cap


def explained(spectra, c, h, row):
    """Per tolerance, mean over spectra of the intensity whose peak has a subformula; number of explained peaks; signed median residual."""
    M, cap = fragment_masses(c, h, row)
    if M is None:
        return None
    fractions, peaks, residuals = [], [], []
    for mz, it, ion in spectra:
        need = ((mz - ion)[:, None] - M[None, :]) / H
        count = np.rint(need)
        resid = (need - count) * H
        resid[(count < 0) | (count > cap[None, :])] = np.inf
        j = np.abs(resid).argmin(1)
        best = resid[np.arange(len(mz)), j] / mz * 1e6
        a = np.abs(best)
        fractions.append([float(it[a <= t].sum()) for t in TOLS])
        peaks.append(float((a <= TOLS[1]).mean()))
        if (a <= TOLS[2]).any():
            residuals.append(float(np.median(best[a <= TOLS[2]])))
    f = np.mean(fractions, 0)
    return dict(exp3=f[0], exp5=f[1], exp10=f[2], exp20=f[3], tight=f[0] / max(f[3], 1e-6), peaks5=float(np.mean(peaks)), frag_ppm=float(np.median(residuals)) if residuals else 99.0)


def prepared(mz, it, precursor, adduct, shift=0.0):
    """(most intense peaks up to precursor + 2 Da with unit-sum intensities, precursor, adduct) or None; shift is taken off both masses."""
    mz, it = np.asarray(mz, float) - shift, np.asarray(it, float)
    keep = (it > 0) & (mz < precursor + 2)
    mz, it = mz[keep], it[keep]
    if len(mz) > TOP_PEAKS:
        top = np.argpartition(it, -TOP_PEAKS)[-TOP_PEAKS:]
        mz, it = mz[top], it[top]
    return (mz, it / it.sum(), float(precursor - shift), adduct) if len(mz) else None


def add_ranks(d):
    for f in ('exp3', 'exp5', 'exp10', 'exp20', 'abs_ppm', 'isomers'):
        d[f + '_rank'] = d.groupby('key')[f].rank(ascending=f == 'abs_ppm', method='min')
        d[f + '_gap'] = d[f] - d.groupby('key')[f].transform('min' if f == 'abs_ppm' else 'max')
    return d


def run(key):
    rows = MOLS[key]
    targets, spectra = [], []
    for r in rows[:MAX_SPECTRA]:
        mz, it, prec, adduct = SPEC[r]
        targets.append(prec - ADD[adduct][0])
        spectra.append((mz, it, ADD[adduct][1]))
    target = float(np.median(targets))
    cand = candidates(target)
    truth = TRUTH.get(key)
    t_vec = [truth[n] for n in ('C', 'H', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'N', 'O')] if truth else None
    positive = float(np.mean([SPEC[r][3].endswith('+') for r in rows[:MAX_SPECTRA]]))
    if not len(cand):
        return None
    masses = cand @ np.array([EL[n] for n in ('C', 'H', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'N', 'O')])
    a, b = np.searchsorted(PC, masses - 2e-5), np.searchsorted(PC, masses + 2e-5)
    iso = b - a
    ppm = (target - masses) / masses * 1e6
    prefer = np.lexsort((np.abs(ppm), ~(iso > 0)))[:MAX_FORMULAS]
    cand, masses, iso, ppm = cand[prefer], masses[prefer], iso[prefer], ppm[prefer]
    out = []
    for row, m, n, p in zip(cand, masses, iso, ppm):
        e = explained(spectra, int(row[0]), int(row[1]), row[2:])
        if e is None:
            continue
        C, Hn, P, S, F, Cl, Br, I, N, O = (int(x) for x in row)
        hetero = N + O + P + S + F + Cl + Br + I
        e.update(key=key, truth=list(row) == t_vec, positive=positive, ppm=float(p), abs_ppm=abs(float(p)), isomers=float(np.log1p(n)), has=float(n > 0), mass=float(m), C=C, Hn=Hn, N=N, O=O, P=P, S=S, F=F, Cl=Cl, Br=Br, I=I,
                 hc=Hn / C, oc=O / C, nc=N / C, hetc=hetero / C, halo=F + Cl + Br + I, dbe=C - (Hn + F + Cl + Br + I) / 2 + (N + P) / 2 + 1, n_spectra=len(spectra))
        out.append(e)
    return out or None


def ranks(d, score, higher=True):
    s = d[score] if higher else -d[score]
    r = s.groupby(d.key).rank(ascending=False, method='min')
    return r[d.truth.values].set_axis(d.key[d.truth.values].values)


def line(name, r, group, keys):
    r = r.reindex(keys)
    found = r.notna().mean()
    r = r.fillna(1e9)
    print(f'{group:8s} {name:18s} n {len(keys):5d} in list {found:.3f} top1 {(r == 1).mean():.3f} top2 {(r <= 2).mean():.3f} top3 {(r <= 3).mean():.3f} top5 {(r <= 5).mean():.3f} top10 {(r <= 10).mean():.3f}', flush=True)


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    PC = np.load(cfg['pc_mass'], mmap_mode='r')
    pf = pq.ParquetFile(cfg['train'])
    meta = pf.read(columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz']).to_pandas()
    meta = meta[meta.ingest_lib.isin(['enveda-np-examples', 'enveda-180']) & meta.adduct.isin(ADD)]
    parsed = {f: parse(f) for f in meta.molecular_formula.unique()}
    meta = meta[meta.molecular_formula.map(lambda f: parsed[f] is not None)]
    rng = np.random.default_rng(0)
    np_keys = meta.inchikey14[meta.ingest_lib == 'enveda-np-examples'].unique()
    ev_keys = rng.choice(meta.inchikey14[meta.ingest_lib == 'enveda-180'].unique(), cfg['enveda'], replace=False)
    chosen = pd.concat([meta[(meta.ingest_lib == 'enveda-np-examples')], meta[(meta.ingest_lib == 'enveda-180') & meta.inchikey14.isin(ev_keys)]])
    chosen = chosen.sample(frac=1.0, random_state=0)
    wanted = np.sort(chosen.index.values)
    SPEC, start = {}, 0
    for g in range(pf.num_row_groups):
        rg = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        a, b = np.searchsorted(wanted, [start, start + rg.num_rows])
        if b > a:
            sub = rg.take(wanted[a:b] - start).to_pandas()
            for row, mz, it in zip(wanted[a:b], sub.ms2_mzs, sub.ms2_normalized_intensities):
                r = chosen.loc[row]
                got = prepared(mz, it, r.precursor_mz, r.adduct, E if r.ionization_mode == 'positive' else 0.0)
                if got is not None:
                    SPEC[row] = got
        start += rg.num_rows
    print(f'{len(SPEC):,} spectra read {time.time() - T0:.0f}s', flush=True)
    MOLS, TRUTH, GROUP = {}, {}, {}
    for row, r in chosen.iterrows():
        if row in SPEC:
            MOLS.setdefault(r.inchikey14, []).append(row)
            TRUTH[r.inchikey14] = parsed[r.molecular_formula]
            GROUP[r.inchikey14] = 'np' if r.ingest_lib == 'enveda-np-examples' else 'enveda'
    keys = list(MOLS)
    tables = []
    with get_context('fork').Pool(cfg.get('workers', 4)) as pool:
        for i, got in enumerate(pool.imap_unordered(run, keys, chunksize=4)):
            if got:
                tables.append(pd.DataFrame(got))
            if (i + 1) % 100 == 0:
                print(f'{i + 1}/{len(keys)} {time.time() - T0:.0f}s', flush=True)
    d = pd.concat(tables, ignore_index=True)
    d['group'] = d.key.map(GROUP)
    d = add_ranks(d)
    d.to_parquet('/kaggle/working/formula_candidates.parquet')
    print(f'{d.key.nunique()} molecules, median {d.groupby("key").size().median():.0f} formulas, {time.time() - T0:.0f}s', flush=True)
    print('truth precursor error, median and spread, by group', d[d.truth].groupby('group').ppm.agg(['median', lambda v: float(np.median(np.abs(v - np.median(v)))), lambda v: float((v.abs() <= 3).mean()), lambda v: float((v.abs() <= 5).mean())]).round(3).to_dict('index'), flush=True)
    groups = {g: list(d.key[d.group == g].unique()) for g in ('np', 'enveda')}
    for g, ks in groups.items():
        part = d[d.group == g]
        line('smallest error', ranks(part, 'abs_ppm', False), g, ks)
        for f in ('exp3', 'exp5', 'exp10', 'exp20', 'isomers'):
            line(f, ranks(part, f), g, ks)
    import lightgbm as lgb
    feats = [c for c in d.columns if c not in ('key', 'truth', 'group', 'positive') and not c.startswith(('isomers', 'has'))]
    def fit(train):
        train = train.sort_values('key')
        data = lgb.Dataset(train[feats], label=train.truth.astype(int), group=train.groupby('key', sort=True).size().values)
        return lgb.train(dict(objective='lambdarank', metric='ndcg', learning_rate=0.05, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.7, verbosity=-1, seed=0), data, 400)
    truth_rows = d[d.truth]
    fold = {k: zlib.crc32(','.join(str(x) for x in v).encode()) % 5 for k, v in zip(truth_rows.key, truth_rows[['C', 'Hn', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']].values)}
    d = d[d.key.isin(fold)].copy()
    d['fold'] = d.key.map(fold)
    d['cv'], d['np_only'], d['from_enveda'] = 0.0, 0.0, 0.0
    model = None
    for f in range(5):
        tr, te = d[d.fold != f], d.fold == f
        model = fit(tr)
        d.loc[te, 'cv'] = model.predict(d.loc[te, feats])
        d.loc[te, 'np_only'] = fit(tr[tr.group == 'np']).predict(d.loc[te, feats])
        d.loc[te, 'from_enveda'] = fit(tr[tr.group == 'enveda']).predict(d.loc[te, feats])
    for g, ks in groups.items():
        part = d[d.group == g]
        for f in ('cv', 'np_only', 'from_enveda'):
            line(f, ranks(part, f), g, ks)
    print(pd.Series(model.feature_importance('gain'), feats).sort_values(ascending=False).head(15).round(0).to_dict(), flush=True)
    fit(d).save_model('/kaggle/working/formula_model.txt')
    medians = {sign: float(truth_rows.ppm[(truth_rows.positive >= 0.5) == (sign == 'positive')].median()) for sign in ('positive', 'negative')}
    json.dump(dict(feats=feats, medians=medians), open('/kaggle/working/formula_model.json', 'w'))
    print('model saved, truth precursor error by sign', medians, flush=True)
    json.dump({k: float(v) for k, v in ranks(d, 'cv').items()}, open('/kaggle/working/formula_ranks.json', 'w'))
    os._exit(0)
