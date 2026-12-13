"""Provenance: original.

MIST scores of listed candidates, in a process of its own: python mist_score.py <config.json>. Within each formula group of a list,
a candidate's score is the cosine between its Morgan fingerprint and the fingerprint predicted from the spectra annotated with that
formula, averaged over the encoders and the molecule's signs. The output json maps molecule -> one score per candidate (null outside
groups of two or more)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg

T0 = time.time()
cfg = json.load(open(sys.argv[1]))
fg.bootstrap()
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
enc = [fg.load_encoder(fg.found(f'mist_{e}.pt')[0], dev) for e in cfg['encoders']]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
groups = {m: list(g.itertuples()) for m, g in pd.read_parquet(cfg['test']).groupby('molecule_id', sort=False)}
out, n_groups, failed = {}, 0, 0
for mol, smis in cfg['lists'].items():
    by_form = {}
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            by_form.setdefault(CalcMolFormula(m), []).append((i, m))
    scores = [None] * len(smis)
    for form, rows in by_form.items():
        if len(rows) < 2:
            continue
        try:
            F = np.array([gen.GetFingerprintAsNumPy(m) for _, m in rows], float)
            F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)
            cosines = fg.spectrum_cosines(enc, groups.get(mol, []), form, F, dev)
            if cosines is not None:
                for (i, _), v in zip(rows, cosines):
                    scores[i] = float(v)
                n_groups += 1
        except Exception as ex:
            failed += 1
            print('failed', mol, form, repr(ex)[:200], flush=True)
    out[mol] = scores
json.dump(out, open(cfg['out'], 'w'))
print(f'mist: {len(out)} of {len(cfg["lists"])} lists, {n_groups} formula groups, {failed} failures, {time.time() - T0:.0f}s', flush=True)
