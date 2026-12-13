"""Provenance: original.

PubChem structures ranked by MIST, in a process of its own: python mist_pubchem.py <config.json>. For a job [molecule, target mass,
formulas], every structure of the +-10 ppm PubChem window with one of the formulas (with any neutral formula when the list is empty) is
scored by the cosine between its Morgan fingerprint and the fingerprint predicted from the spectra annotated with that formula (mean
over the encoders and the molecule's signs). The output json maps molecule -> [[smiles, formula, cosine], ...], best first, and is
rewritten as it grows."""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg

PPM, CHUNK = 10.0, 2000


def scan(args):
    if fg.SITE not in sys.path:
        sys.path.insert(0, fg.SITE)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    smis, forms = args
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = {}
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            f = CalcMolFormula(m)
            if f in forms or not (forms or set('+-') & set(f)):
                out.setdefault(f, []).append((s, np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))))
    return out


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

    pool = get_context('fork').Pool(cfg.get('workers', 4))
    fg.bootstrap()
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = [fg.load_encoder(fg.found(f'mist_{e}.pt')[0], dev) for e in cfg['encoders']]
    groups = {m: list(g.itertuples()) for m, g in pd.read_parquet(cfg['test']).groupby('molecule_id', sort=False)}
    print(f'ready {time.time() - T0:.0f}s, {len(mass):,} PubChem rows', flush=True)
    out, seen, failed = {}, 0, 0
    for i, (mol, target, forms) in enumerate(cfg['jobs']):
        if time.time() - T0 > cfg['budget']:
            continue
        smis = window(float(target))
        seen += len(smis)
        found = {}
        for part in pool.imap_unordered(scan, [(smis[j:j + CHUNK], set(forms)) for j in range(0, len(smis), CHUNK)]):
            for f, rows in part.items():
                found.setdefault(f, []).extend(rows)
        ranked = []
        for f, rows in found.items():
            try:
                F = np.unpackbits(np.array([r[1] for r in rows]), axis=1).astype(float)
                F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
                v = fg.spectrum_cosines(enc, groups.get(mol, []), f, F, dev)
                if v is not None:
                    ranked += [[rows[j][0], f, float(v[j])] for j in np.argsort(-v)[:cfg['top']]]
            except Exception as ex:
                failed += 1
                print('failed', mol, f, repr(ex)[:200], flush=True)
        out[mol] = sorted(ranked, key=lambda r: -r[2])[:cfg['top']]
        if (i + 1) % 25 == 0:
            json.dump(out, open(cfg['out'], 'w'))
            print(f'{i + 1}/{len(cfg["jobs"])} {time.time() - T0:.0f}s; mean window {seen / (i + 1):,.0f}; {np.mean([len(v) for v in out.values()]):.1f} ranked', flush=True)
    json.dump(out, open(cfg['out'], 'w'))
    print(f'mist pubchem: {len(out)} molecules, {seen:,} structures read, {failed} failures, {time.time() - T0:.0f}s', flush=True)
