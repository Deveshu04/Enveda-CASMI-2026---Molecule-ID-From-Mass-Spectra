"""Provenance: original.

Writes the Kaggle CPU kernel your-username/<slug>-build that runs src/casmi_research/rejudge/trainset.py, into runs/kernels/nb_<slug without casmi26->/.

    python src/casmi_research/rejudge/build_trainset_kernel.py [--n-each 2000] [--offset 0] [--slug casmi26-rejudge-trainset]
    kaggle kernels push -p runs/kernels/nb_rejudge_trainset

The kernel writes molecules.json, cands.csv, summary.json, README.md and dataset-metadata.json (id your-username/<slug>) to
/kaggle/working; the dataset is created from its downloaded output (`kaggle datasets create`). A second disjoint sample:
--offset <n_each of the first> with another --slug.
"""
import argparse, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
INPUTS = ['your-username/casmi26-folds', 'your-username/casmi26-folds-inputs', 'dmitriigluzdov/casmi26-identity-disjoint-validation-folds',
          'dmitriigluzdov/casmi26-pubchem-popularity-prior', 'metric/rdkit-2026-3-3-wheel']
CALL = '    a = ap.parse_args()\n'

ap = argparse.ArgumentParser()
ap.add_argument('--n-each', type=int, default=2000)
ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--slug', default='casmi26-rejudge-trainset')
a = ap.parse_args()

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trainset.py'), encoding='utf8').read()
assert src.count(CALL) == 1
src = src.replace(CALL, f"    a = ap.parse_args({['--n-each', str(a.n_each), '--offset', str(a.offset), '--slug', a.slug]!r})\n")
kernel = a.slug + '-build'
d = os.path.join(ROOT, 'runs', 'kernels', 'nb_' + a.slug.removeprefix('casmi26-').replace('-', '_'))
os.makedirs(d, exist_ok=True)
open(os.path.join(d, kernel + '.py'), 'w', encoding='utf8').write(src)
json.dump({'id': f'your-username/{kernel}', 'title': kernel, 'code_file': kernel + '.py', 'language': 'python', 'kernel_type': 'script',
           'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': INPUTS,
           'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'], 'kernel_sources': [], 'model_sources': []},
          open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
print(os.path.relpath(d, ROOT), f'your-username/{kernel}', f'n_each {a.n_each} offset {a.offset} -> dataset your-username/{a.slug}')
