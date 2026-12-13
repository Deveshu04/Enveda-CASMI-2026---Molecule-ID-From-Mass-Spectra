"""Provenance: original.

Training structures of each test molecule ranked by its spectra alone, in a process of its own: python clean_library.py <config.json>. Every
training structure within +-10 ppm of the molecule's neutral mass is a candidate. Each test spectrum votes for the structure holding its most similar
library spectrum (entropy similarity, same ionization mode), and votes are broken by the mean of the similarities. The output json maps
molecule -> dict(smiles=[...], votes=[...], mean=[...], margin=...), best first, with margin the gap in mean plus best similarity to the runner-up."""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from bench_library import clean, mass_of, similarity, weights

H, E, O = 1.00782503207, 0.00054858, 15.99491461956
ADD = {'[M+H]+': H - E, '[M+Na]+': 22.9897692809 - E, '[M+K]+': 38.96370668 - E, '[M+NH4]+': 14.0030740048 + 4 * H - E, '[M-H2O+H]+': -O - H - E, '[M-2H2O+H]+': -2 * O - 3 * H - E,
       '[M-H]-': -H + E, '[M-H2O-H]-': -O - 3 * H + E, '[M+Cl]-': 34.96885268 + E, '[M+CH2O2-H]-': 12.0 + H + 2 * O + E}
PPM, TOP_LIST = 10.0, 25


def rank(mol):
    per = {}
    n = len(QUERIES[mol])
    for q, (spec, sign) in enumerate(QUERIES[mol]):
        for c in WINDOWS[mol]:
            if SIGN[c] == sign:
                v = similarity(spec, SPEC[c])[1]
                if v > per.setdefault(KEY[c], {}).get(q, -1.0):
                    per[KEY[c]][q] = v
    if not per:
        return mol, None
    best = {}
    for k, hits in per.items():
        for q, v in hits.items():
            if v > best.get(q, (-1.0, None))[0]:
                best[q] = (v, k)
    votes = pd.Series([b[1] for b in best.values()]).value_counts().to_dict()
    table = pd.DataFrame([dict(key=k, votes=votes.get(k, 0) / n, mean=sum(h.values()) / n, top=max(h.values())) for k, h in per.items()]).sort_values(['votes', 'mean', 'top'], ascending=False)
    head = table.iloc[:TOP_LIST]
    both = table['mean'] + table.top
    second = both.iloc[1] if len(table) > 1 else 0.0
    return mol, dict(smiles=[SMILES[k] for k in head.key], votes=head.votes.round(3).tolist(), mean=head['mean'].round(3).tolist(), margin=float(both.iloc[0] - second))


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    test = pd.read_parquet(cfg['test'])
    if cfg.get('only'):
        test = test[test.molecule_id.isin(cfg['only'])]
    test = test[test.adduct.isin(ADD)]
    targets = (test.precursor_mz.values - test.adduct.map(ADD).values)
    target_of = pd.Series(targets, index=test.molecule_id.values).groupby(level=0).median()
    pf = pq.ParquetFile(cfg['train'])
    meta = pf.read(columns=['inchikey14', 'normalized_smiles', 'molecular_formula', 'ionization_mode', 'precursor_mz']).to_pandas()
    masses = {f: mass_of(f) for f in meta.molecular_formula.unique()}
    meta['mass'] = meta.molecular_formula.map(masses)
    centers = np.sort(target_of.values)
    m = meta.mass.values
    i = np.searchsorted(centers, m)
    near = np.minimum(np.abs(m - centers[np.clip(i, 0, len(centers) - 1)]), np.abs(m - centers[np.clip(i - 1, 0, len(centers) - 1)])) <= m * PPM * 1e-6
    keep = np.flatnonzero(near)
    SPEC, start = {}, 0
    for g in range(pf.num_row_groups):
        rg = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities'])
        a, b = np.searchsorted(keep, [start, start + rg.num_rows])
        if b > a:
            sub = rg.take(keep[a:b] - start).to_pandas()
            for row, mz, it in zip(keep[a:b], sub.ms2_mzs, sub.ms2_normalized_intensities):
                mz, it = clean(mz, it, meta.precursor_mz.values[row])
                SPEC[row] = (mz, it) + weights(mz, it)
        start += rg.num_rows
    print(f'{len(SPEC):,} library spectra read {time.time() - T0:.0f}s', flush=True)
    KEY, SIGN = meta.inchikey14.values, meta.ionization_mode.values
    SMILES = dict(zip(meta.inchikey14.values[keep], meta.normalized_smiles.values[keep]))
    order = keep[np.argsort(m[keep])]
    sorted_mass = m[order]
    QUERIES, WINDOWS = {}, {}
    for mol, g in test.groupby('molecule_id'):
        spectra = []
        for mz, it, prec, sign in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.ionization_mode):
            mz, it = clean(mz, it, prec)
            spectra.append(((mz, it) + weights(mz, it), sign))
        QUERIES[mol] = spectra
        t = target_of[mol]
        a, b = np.searchsorted(sorted_mass, [t * (1 - PPM * 1e-6), t * (1 + PPM * 1e-6)])
        WINDOWS[mol] = order[a:b]
    print(f'{len(QUERIES)} molecules, median {np.median([len(v) for v in WINDOWS.values()]):.0f} library spectra per window', flush=True)
    with get_context('fork').Pool(cfg.get('workers', 4)) as pool:
        out = {m: r for m, r in pool.imap_unordered(rank, list(QUERIES), chunksize=4) if r is not None}
    json.dump(out, open(cfg['out'], 'w'))
    print(f'library search: {len(out)} of {len(QUERIES)} molecules have candidates, {time.time() - T0:.0f}s', flush=True)
    os._exit(0)
