"""Provenance: original.

Same-formula PubChem structures as decoys for contrastive training: python mist_decoys.py <config.json>. PubChem rows are sorted by mass, so
the isomers of a formula sit in a narrow block around its mass: up to `sample` random rows of that block are read and up to `cap` with exactly
that formula keep their Morgan fingerprints. Writes decoy_fp.npy (packed, formula after formula), decoy_start.npy and decoy_forms.json.
"""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg
from mist_data import MONO

BLOCK_PPM = 1.0
T0 = time.time()
cfg = json.load(open(sys.argv[1]))
pc_dir = os.path.dirname(fg.found('pc_smiles.npy')[0])
mass = np.load(os.path.join(pc_dir, 'pc_mass.npy'), mmap_mode='r')
off = np.load(os.path.join(pc_dir, 'pc_off.npy'), mmap_mode='r')
buf = np.load(os.path.join(pc_dir, 'pc_smiles.npy'), mmap_mode='r')


def decoys(args):
    if fg.SITE not in sys.path:
        sys.path.insert(0, fg.SITE)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    formula, target = args
    tol = target * BLOCK_PPM * 1e-6
    a, b = int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = []
    for i in a + np.random.default_rng(a).choice(b - a, min(b - a, cfg['sample']), replace=False) if b > a else []:
        m = Chem.MolFromSmiles(bytes(buf[int(off[i]):int(off[i + 1])]).decode('ascii'))
        if m is not None and CalcMolFormula(m) == formula:
            out.append(np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8)))
            if len(out) == cfg['cap']:
                break
    return formula, b - a, out


if __name__ == '__main__':
    pool = get_context('fork').Pool(cfg['workers'])
    D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
    mols = pd.read_parquet(f'{D}/mols.parquet')
    first = mols.drop_duplicates('formula').index.values
    root = np.load(f'{D}/root.npy')[first]
    jobs = [(f, float(r @ MONO)) for f, r in zip(mols.formula.values[first], root)]
    print(f'{len(mols)} molecules, {len(jobs)} formulas', flush=True)
    forms, parts, start, blocks = [], [], [0], []
    for done, (f, n, out) in enumerate(pool.imap_unordered(decoys, jobs, chunksize=16)):
        forms.append(f)
        blocks.append(n)
        if out:
            parts.append(np.stack(out))
        start.append(start[-1] + len(out))
        if (done + 1) % 5000 == 0:
            print(f'{done + 1} {time.time() - T0:.0f}s; mean block {np.mean(blocks):.0f} rows, mean {start[-1] / (done + 1):.1f} decoys, none for {np.mean(np.diff(start) == 0):.3f}', flush=True)
    os.makedirs(cfg['out'], exist_ok=True)
    np.save(f"{cfg['out']}/decoy_fp.npy", np.concatenate(parts))
    np.save(f"{cfg['out']}/decoy_start.npy", np.array(start))
    json.dump(forms, open(f"{cfg['out']}/decoy_forms.json", 'w'))
    print(f'=== {len(forms)} formulas, {start[-1]} decoys, mean block {np.mean(blocks):.0f} rows, none for {np.mean(np.diff(start) == 0):.3f}, {time.time() - T0:.0f}s', flush=True)
    os._exit(0)
