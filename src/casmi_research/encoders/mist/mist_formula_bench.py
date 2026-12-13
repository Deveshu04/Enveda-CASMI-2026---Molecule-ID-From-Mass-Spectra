"""Provenance: original.

How much of mist_retrieval.py survives without the true formula: python mist_formula_bench.py <config.json>. Every formula of the +-10 ppm
PubChem window annotates the raw spectra itself and scores its own structures, and all structures of the window then compete. Reports the rank
of the truth within its formula and across the window, and the rank of the true formula when formulas are ordered by their best structure.
"""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import pyarrow.parquet as pq
import frigid_gen as fg
from mist_data import MONO

PPM, CHUNK = 10.0, 2000
GROUPS = ('np', 'riken', 'msdial', 'spectraverse', 'pluskal_ms2', 'enveda-180')


def scan(smis):
    """formula -> packed fingerprints of its neutral structures."""
    if fg.SITE not in sys.path:
        sys.path.insert(0, fg.SITE)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            f = CalcMolFormula(m)
            if not set('+-') & set(f):
                out.setdefault(f, []).append(np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8)))
    return out


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def report(rows):
    x = pd.DataFrame(rows)
    for name, c in (('true formula', 'rank_true'), ('whole window', 'rank_all')):
        rr = np.where(x[c] <= 25, 1 / x[c], 0.0)
        print(f"{name}: MRR {rr.mean():.4f} top1 {(x[c] == 1).mean():.4f} top10 {(x[c] <= 10).mean():.4f} top25 {(x[c] <= 25).mean():.4f}; per group", pd.Series(rr).groupby(x.group.values).mean().round(3).to_dict(), flush=True)
    print('true formula rank: top1', round((x.rank_form == 1).mean(), 3), 'top2', round((x.rank_form <= 2).mean(), 3), 'top5', round((x.rank_form <= 5).mean(), 3), 'unannotated', round((x.rank_form > 1e8).mean(), 3),
          'median formulas', x.formulas.median(), 'per group top2', (x.rank_form <= 2).groupby(x.group).mean().round(3).to_dict(), flush=True)


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    pc_dir = os.path.dirname(fg.found('pc_smiles.npy')[0])
    mass = np.load(os.path.join(pc_dir, 'pc_mass.npy'), mmap_mode='r')
    off = np.load(os.path.join(pc_dir, 'pc_off.npy'), mmap_mode='r')
    buf = np.load(os.path.join(pc_dir, 'pc_smiles.npy'), mmap_mode='r')

    def window(target):
        tol = target * PPM * 1e-6
        a, b = int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))
        if b <= a:
            return []
        o = np.asarray(off[a:b + 1]).astype(np.int64)
        raw = bytes(buf[o[0]:o[-1]])
        return [raw[o[i] - o[0]:o[i + 1] - o[0]].decode('ascii') for i in range(b - a)]

    pool = get_context('fork').Pool(cfg['workers'])
    D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
    mols = pd.read_parquet(f'{D}/mols.parquet')
    root_all, fp_all = np.load(f'{D}/root.npy'), np.load(f'{D}/fp.npy')
    rng = np.random.default_rng(1)
    order = [list(rng.permutation(np.flatnonzero(mols.group.values == g))) for g in GROUPS]
    queue = [o[i] for i in range(max(map(len, order))) for o in order if i < len(o)][:cfg['molecules']]
    keys = set(mols.key.values[queue])
    table = pq.read_table(fg.found('**/train.parquet')[0], columns=['inchikey14', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'], filters=[('inchikey14', 'in', list(keys))]).to_pandas()
    spectra_of = {k: list(g.itertuples()) for k, g in table.groupby('inchikey14', sort=False)}
    del table
    print(f'{len(queue)} molecules, {len(spectra_of)} with spectra, {time.time() - T0:.0f}s', flush=True)
    fg.bootstrap()
    enc = [fg.load_encoder(fg.found(f'mist_{e}.pt')[0], 'cpu') for e in cfg['encoders']]
    rows, out_file = [], '/kaggle/working/formula_bench.json'
    for done, m in enumerate(queue):
        if time.time() - T0 > cfg['budget']:
            break
        r = mols.iloc[m]
        smis = window(float(root_all[m] @ MONO))
        pools = {}
        for part in pool.imap_unordered(scan, [smis[j:j + CHUNK] for j in range(0, len(smis), CHUNK)]):
            for f, v in part.items():
                pools.setdefault(f, []).extend(v)
        pools.setdefault(r.formula, []).append(fp_all[m])
        t = unit(np.unpackbits(fp_all[m]).astype(np.float32))
        best, truth_cos, rank_true, scores = {}, None, None, []
        for f, fps in pools.items():
            spectra = fg.annotated_spectra(spectra_of.get(r.key, []), f)
            if spectra is None:
                continue
            p = np.mean([unit(fg.encoder_probs(e, spectra, 'cpu')) for e in enc], 0)
            cos = unit(np.unpackbits(np.unique(np.array(fps), axis=0), axis=1).astype(np.float32)) @ p
            scores.append(cos)
            best[f] = float(cos.max())
            if f == r.formula:
                truth_cos = float(t @ p)
                rank_true = 1 + int((cos > truth_cos).sum())
        if truth_cos is None:
            continue
        ranked = sorted(best, key=lambda f: -best[f])
        rows.append(dict(key=r.key, group=r.group, formulas=len(pools), rank_true=rank_true, rank_all=1 + int((np.concatenate(scores) > truth_cos).sum()),
                         rank_form=ranked.index(r.formula) + 1 if r.formula in best else 10 ** 9, pool=int(sum(map(len, scores)))))
        if (done + 1) % 50 == 0:
            print(f'--- {done + 1} {time.time() - T0:.0f}s', flush=True)
            report(rows)
            json.dump(rows, open(out_file, 'w'))
    print(f'=== final {time.time() - T0:.0f}s', flush=True)
    report(rows)
    json.dump(rows, open(out_file, 'w'))
    os._exit(0)
