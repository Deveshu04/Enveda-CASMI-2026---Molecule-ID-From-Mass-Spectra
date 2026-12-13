"""Provenance: original.

Formulas of each test molecule ranked by the model bench_formula.py saved, in a process of its own: python formula_rank.py <config.json>. A first
pass finds the molecule's likely formulas; the median precursor error of those, per ionization mode, is moved to the one the model was trained
on, so it does not matter whether the test precursors carry the electron-mass correction. The output json maps molecule -> formulas, best first."""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
import bench_formula as b

ORDER = ('C', 'H', 'Br', 'Cl', 'F', 'I', 'N', 'O', 'P', 'S')


def hill(row):
    v = dict(C=row.C, H=row.Hn, Br=row.Br, Cl=row.Cl, F=row.F, I=row.I, N=row.N, O=row.O, P=row.P, S=row.S)
    return ''.join(f'{e}{v[e] if v[e] > 1 else ""}' for e in ORDER if v[e])


def ranked(d, model, info, top=5):
    """molecule -> best formulas, and the shift of the precursor error per ionization mode, from the candidate table of bench_formula.run."""
    d = b.add_ranks(d)
    d['score'] = model.predict(d[info['feats']])
    best = d.loc[d.groupby('key').score.idxmax()]
    sign = d.positive >= 0.5
    shift = {}
    for name, mask, best_mask in (('positive', sign, best.positive >= 0.5), ('negative', ~sign, best.positive < 0.5)):
        shift[name] = info['medians'][name] - float(best.ppm[best_mask].median()) if best_mask.any() else 0.0
        d.loc[mask, 'ppm'] += shift[name]
    d['abs_ppm'] = d.ppm.abs()
    d = b.add_ranks(d)
    d['score'] = model.predict(d[info['feats']])
    d = d.sort_values(['key', 'score'], ascending=[True, False])
    return {k: [hill(r) for r in g.head(top).itertuples()] for k, g in d.groupby('key', sort=False)}, shift


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    b.PC = np.load(cfg['pc_mass'], mmap_mode='r')
    model = lgb.Booster(model_file=cfg['model'])
    info = json.load(open(cfg['model'].replace('.txt', '.json')))
    test = pd.read_parquet(cfg['test'])
    if cfg.get('only'):
        test = test[test.molecule_id.isin(cfg['only'])]
    test = test[test.adduct.isin(b.ADD)]
    b.SPEC, b.MOLS, b.TRUTH = {}, {}, {}
    for i, (mol, mz, it, prec, adduct) in enumerate(zip(test.molecule_id, test.ms2_mzs, test.ms2_normalized_intensities, test.precursor_mz, test.adduct)):
        got = b.prepared(mz, it, prec, adduct)
        if got is not None:
            b.SPEC[i] = got
            b.MOLS.setdefault(mol, []).append(i)
    tables = []
    with get_context('fork').Pool(cfg.get('workers', 4)) as pool:
        for got in pool.imap_unordered(b.run, list(b.MOLS), chunksize=4):
            if got:
                tables.append(pd.DataFrame(got))
    d = pd.concat(tables, ignore_index=True)
    print(f'{d.key.nunique()} molecules, median {d.groupby("key").size().median():.0f} formulas, {time.time() - T0:.0f}s', flush=True)
    out, shift = ranked(d, model, info, cfg.get('top', 5))
    print('precursor error moved by', {k: round(v, 3) for k, v in shift.items()}, 'ppm', flush=True)
    json.dump(out, open(cfg['out'], 'w'))
    print(f'formula rank: {len(out)} molecules, {time.time() - T0:.0f}s', flush=True)
    os._exit(0)
