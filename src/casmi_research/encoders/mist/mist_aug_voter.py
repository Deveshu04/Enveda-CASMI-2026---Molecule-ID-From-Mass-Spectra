"""Provenance: original.

Rank-1/2 voter scores of the augmented MIST encoders, in a process of its own: python mist_aug_voter.py <config.json>.
Config: `pairs` {molecule: [rank-1 SMILES, rank-2 SMILES]}, `test` (parquet of spectra), `encoders` (mist_aug.checkpoint names),
`mode` (mist_aug featurisation), `out`. For each pair whose two candidates share an RDKit formula, the molecule's spectra are
annotated with that formula and each encoder's unit prediction is averaged; output {molecule: [cos rank 1, cos rank 2] or the
reason it has none}."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

T0 = time.time()
cfg = json.load(open(sys.argv[1]))
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import mist_aug as ma
RDLogger.DisableLog('rdApp.*')

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
names = []
for e in cfg['encoders']:
    if e.startswith('np-auto:'):
        _, slug, variant = e.split(':')
        use = json.load(open(os.path.join(ma.dataset_dir(slug), 'RESULT.json')))['use']
        if variant not in use:
            raise RuntimeError(f'variant {variant} did not pass mist-eval (passed: {use})')
        names.append(f'casmi26-mist-np-{variant}/mist_np_{variant}.ckpt')
    else:
        names.append(e)
assert names, 'no encoder'
print('encoders', names, flush=True)
models = [ma.load(e, dev) for e in names]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
rows = {m: list(g.itertuples()) for m, g in pd.read_parquet(cfg['test']).groupby('molecule_id', sort=False)}
out, why = {}, {}
for mid, pair in cfg['pairs'].items():
    try:
        mols = [Chem.MolFromSmiles(s) for s in pair]
        if any(m is None for m in mols):
            out[mid] = 'unparsable'
            continue
        forms = [CalcMolFormula(m) for m in mols]
        if forms[0] != forms[1]:
            out[mid] = 'formulas differ'
            continue
        if ma.positive_spectra(rows.get(mid, [])) is None:
            out[mid] = 'no positive spectrum'
            continue
        p = ma.molecule_prediction(models, rows[mid], forms[0], cfg['mode'], dev)
        if p is None:
            out[mid] = 'no annotated peak'
            continue
        F = np.array([gen.GetFingerprintAsNumPy(m) for m in mols], np.float32)
        out[mid] = [float(v) for v in ma.unit(F) @ p]
    except Exception as ex:
        out[mid] = 'error ' + repr(ex)[:160]
json.dump(out, open(cfg['out'], 'w'))
reasons = pd.Series([v if isinstance(v, str) else 'scored' for v in out.values()]).str[:20].value_counts().to_dict()
print(f'mist-aug voter: {len(out)} pairs, {reasons}, device {dev}, {time.time() - T0:.0f}s', flush=True)
