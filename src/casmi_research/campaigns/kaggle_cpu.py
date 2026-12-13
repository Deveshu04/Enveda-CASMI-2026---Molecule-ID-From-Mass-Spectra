"""Provenance: original.

Run analysis commands on a Kaggle CPU kernel instead of this machine.

    python src/casmi_research/campaigns/kaggle_cpu.py <name> "<command>" ["<command>" ...] [--models 1,2,3,4,5] [--pack <path> ...] [--wait]

The repository's code (every .py under src/casmi_research/) is packed into the kernel script, with the community helper
modules some analyses import when they are present in ref/ (frag_rescore.py, the MetFrag-lite re-scorer embedded in
community pipelines such as romantamrazov's CASMI 2026 | Spectral Parallax; casmi_engine/), plus every --pack file or folder
(repository-relative, __pycache__ left out).
On Kaggle it is unpacked into /tmp/proj, where data/, ds_parents/ and ds_cssm*/ point at the attached competition
data and datasets, and out/ is /kaggle/working/out (the only thing kept). out/parent_formula.npy is built first if
missing. Each command runs in /tmp/proj in turn, its output in out/<i>.log. With --wait the script waits for the
kernel and downloads out/ into runs/<name>/.
"""
import argparse, base64, io, json, os, subprocess, tarfile, time

ap = argparse.ArgumentParser()
ap.add_argument('name'); ap.add_argument('commands', nargs='+')
ap.add_argument('--models', default='1,2,3,4,5', help='casmi26-cssm-v<i> datasets to attach')
ap.add_argument('--pack', action='append', default=[])
ap.add_argument('--wait', action='store_true')
A = ap.parse_args()

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode='w:gz') as tar:
    for root, dirs, files in os.walk(os.path.join('src', 'casmi_research')):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            if f.endswith('.py'):
                tar.add(os.path.join(root, f), arcname=os.path.join(root, f).replace(os.sep, '/'))
    for f in ('ref/frag_rescore.py', 'ref/casmi_engine/derive.py', 'ref/casmi_engine/engine.py'):
        if os.path.exists(f):
            tar.add(f, arcname=f)
    for p in A.pack:
        tar.add(p, arcname=p.replace(os.sep, '/'), filter=lambda t: None if '__pycache__' in t.name.split('/') else t)

RUN = r'''import base64, glob, io, os, subprocess, sys, tarfile
CODE = %r
COMMANDS = %r
PROJ, OUT = '/tmp/proj', '/kaggle/working/out'
os.makedirs(PROJ, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.chdir(PROJ)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall('.')
os.symlink(OUT, 'out')
found = lambda pat: sorted(glob.glob('/kaggle/input/**/' + pat, recursive=True))
os.makedirs('data', exist_ok=True)
for f in ('train.parquet', 'test.parquet', 'sample_submission.csv'):
    os.symlink([p for p in found(f) if 'enveda' in p.lower() or 'competitions' in p][0], 'data/' + f)
os.symlink(os.path.dirname(found('parents.parquet')[0]), 'ds_parents')
for p in found('cssm*.pt'):
    b = os.path.basename(p)
    d = 'ds_cssm5' if b.startswith('cssm_') else 'ds_' + b[:-3]
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, b)):
        os.symlink(p, os.path.join(d, b))
try:
    import rdkit
except ImportError:
    whl = [w for w in found('rdkit-*.whl') if 'cp%%d%%d-' %% sys.version_info[:2] in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
print('models:', sorted(glob.glob('ds_cssm*/*.pt')), flush=True)
if not os.path.exists('out/parent_formula.npy'):
    subprocess.run([sys.executable, '-c', "import sys, numpy as np, pandas as pd; sys.path.insert(0, 'src/casmi_research/isomers/analysis'); "
                    "from multiprocessing import Pool; from isomer_bench import formula; "
                    "s = pd.read_parquet('ds_parents/parents.parquet').smiles.tolist(); "
                    "p = Pool(); f = p.map(formula, s, chunksize=4000); "
                    "np.save('out/parent_formula.npy', pd.Series(f).fillna('').values.astype(str))"], check=True)
env = dict(os.environ, PYTHONUTF8='1', PYTHONWARNINGS='ignore')
for i, cmd in enumerate(COMMANDS):
    print(f'=== [{i}] {cmd}', flush=True)
    with open(f'out/{i}.log', 'w') as log:
        r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        log.write(r.stdout)
    print(r.stdout[-6000:], flush=True)
    print(f'=== [{i}] exit {r.returncode}', flush=True)
''' % (base64.b64encode(buf.getvalue()).decode(), A.commands)

slug = f'casmi26-cpu-{A.name}'
kdir = os.path.join('runs', A.name, 'kernel')
os.makedirs(kdir, exist_ok=True)
open(os.path.join(kdir, 'run.py'), 'w', encoding='utf8').write(RUN)
json.dump({'id': f'your-username/{slug}', 'title': slug, 'code_file': 'run.py', 'language': 'python', 'kernel_type': 'script',
           'is_private': True, 'enable_gpu': False, 'enable_internet': False,
           'dataset_sources': ['your-username/casmi26-parents', 'metric/rdkit-2026-3-3-wheel']
                              + [f'your-username/casmi26-cssm-v{i}' for i in A.models.split(',')],
           'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'], 'kernel_sources': [], 'model_sources': []},
          open(os.path.join(kdir, 'kernel-metadata.json'), 'w'), indent=2)
print(subprocess.run(['kaggle', 'kernels', 'push', '-p', kdir], capture_output=True, text=True).stdout.strip())
if A.wait:
    while True:
        time.sleep(60)
        s = subprocess.run(['kaggle', 'kernels', 'status', f'your-username/{slug}'], capture_output=True, text=True).stdout
        if any(k in s for k in ('COMPLETE', 'ERROR', 'CANCEL')):
            print(s.strip()); break
    out = os.path.join('runs', A.name)
    subprocess.run(['kaggle', 'kernels', 'output', f'your-username/{slug}', '-p', out], capture_output=True)
    for f in sorted(os.listdir(os.path.join(out, 'out')) if os.path.isdir(os.path.join(out, 'out')) else []):
        if f.endswith('.log'):
            print(f'--- {f}'); print(open(os.path.join(out, 'out', f), encoding='utf8', errors='replace').read()[-4000:])
