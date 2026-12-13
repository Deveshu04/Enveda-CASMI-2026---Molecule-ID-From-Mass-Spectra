"""Provenance: original. Executes ref/casmi_engine/derive.py, the structure generator of a community pipeline (not
distributed; see [Datasets] in docs/references.md).

How often is a held-out structure one biosynthetic transformation away from a known structure?

Applies every transformation of the community generator (ref/casmi_engine/derive.py) once to each validation
structure (enveda-np-examples and a sample of the crc32 fold) and checks whether a product is a training-library
structure (validation excluded) or a COCONUT entry. A product found there is a parent from which the generator could
rebuild the held-out structure in one step.
"""
import types, zlib, numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

chem = types.SimpleNamespace(MASS={'C': 12.0, 'H': 1.007825, 'N': 14.003074, 'O': 15.994915, 'S': 31.972071, 'Cl': 34.968853})
mod = types.ModuleType('derive'); mod.__dict__['chem'] = chem
src = open('ref/casmi_engine/derive.py', encoding='utf8').read().replace('from . import chem', '')
exec(src, mod.__dict__)

t = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib']).to_pandas()
np_keys = set(t.inchikey14[t.ingest_lib == 'enveda-np-examples'])
s = t.drop_duplicates('inchikey14')
is_val = s.inchikey14.map(lambda k: zlib.crc32(k.encode()) % 40 == 0) | s.inchikey14.isin(np_keys)
library = set(s.inchikey14[~is_val])
coconut = set(pd.read_csv('data/coconut/COCONUT4MetFrag_april.csv', usecols=['inchikey']).inchikey.str[:14])
rng = np.random.default_rng(0)
val = s[is_val]
sets = {'np-examples': val[val.inchikey14.isin(np_keys)],
        'crc32 fold (1,000)': val[~val.inchikey14.isin(np_keys)].sample(1000, random_state=0)}


def parents(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return set()
    out = set()
    for name in mod._TRANSFORMS:
        for p in mod.apply_transform(m, name, max_products=32):
            try: out.add(Chem.MolToInchiKey(p)[:14])
            except Exception: pass
    return out


for label, d in sets.items():
    lib_hit, coc_hit, any_hit, self_coc = [], [], [], []
    for k, smi in zip(d.inchikey14, d.normalized_smiles):
        p = parents(smi) - {k}
        lib_hit.append(bool(p & library)); coc_hit.append(bool(p & coconut)); any_hit.append(lib_hit[-1] or coc_hit[-1])
        self_coc.append(k in coconut)
    lib_hit, coc_hit, any_hit, self_coc = map(np.array, (lib_hit, coc_hit, any_hit, self_coc))
    print(f'{label}: n={len(d)} | one-step parent in library {lib_hit.mean():.3f}, in COCONUT {coc_hit.mean():.3f}, either {any_hit.mean():.3f}'
          f' | structure itself in COCONUT {self_coc.mean():.3f}; among those not in COCONUT, parent found {any_hit[~self_coc].mean() if (~self_coc).any() else float("nan"):.3f}')
