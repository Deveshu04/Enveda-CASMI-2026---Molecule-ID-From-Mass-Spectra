"""Provenance: original.

Dress rehearsal on Kaggle of the A100 session notebook: same cells, the bundle taken from its Kaggle copy,
the slot length shortened, and the GPU budget set to the size of the A100 slice.

    python src/casmi_research/isomers/atlas/build_dress.py <release_dir> <out_dir> <slot_minutes> <workers> <batch> [gpu_budget_gib [seed_dataset]]

seed_dataset (owner/slug): attached too, and its shards and progress and skip files are copied into the output folder
first, so the rehearsal starts from saved shards.
"""
import json, os, sys

rel, out, minutes, workers, batch = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
budget = sys.argv[6] if len(sys.argv) > 6 else '4.75'
seed = sys.argv[7] if len(sys.argv) > 7 else ''
nb = json.load(open(os.path.join(rel, 'CASMI26-A100-atlas.ipynb')))
cfg = next(c for c in nb['cells'] if c['cell_type'] == 'code')
text = ''.join(cfg['source'])
lines = text.splitlines()
assert lines[0].startswith('SESSION_END_IST = ') and lines[1].startswith('WORKERS, BATCH = ') and lines[-1].startswith('GPU_BUDGET_GIB = None')
lines[0] = f"SESSION_END_IST = time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 5.5 * 3600 + {minutes} * 60))"
lines[1] = f'WORKERS, BATCH = {workers}, {batch}'
lines[-1] = f'GPU_BUDGET_GIB = {budget}'
cfg['source'] = '\n'.join(['import time'] + lines).splitlines(True)
PRE = '''# Rehearsal only: stands in for uploading the bundle zip next to the notebook.
import glob, os, zipfile
src = os.path.dirname(sorted(glob.glob('/kaggle/input/**/MANIFEST.json', recursive=True), key=len)[0])
with zipfile.ZipFile('casmi26_a100_bundle.zip', 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(src):
        for f in files:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), src))
print(src, round(os.path.getsize('casmi26_a100_bundle.zip') / 1e6, 1), 'MB')'''
COPY = r'''
import re, shutil
seed = next((d for d in ('/kaggle/input/datasets/' + SEED, '/kaggle/input/' + SEED.split('/')[1]) if os.path.isdir(d)), None)
assert seed and os.path.isdir(os.path.join(src, 'pkg')) and os.path.commonpath([seed, src]) not in (seed, src), (SEED, seed, src)
out = os.path.join('casmi26_atlas', 'out')
os.makedirs(os.path.join(out, 'shards'), exist_ok=True)
n = 0
for root, _, files in os.walk(seed):
    for f in files:
        if re.fullmatch(r's[0-9]{5}\.npz', f):
            shutil.copy(os.path.join(root, f), os.path.join(out, 'shards', f)); n += 1
        elif re.fullmatch(r'(progress|skipped)_w.*\.jsonl', f):
            shutil.copy(os.path.join(root, f), os.path.join(out, f))
print(seed, n, 'shards copied to', os.path.join(out, 'shards'))'''
if seed:
    PRE += f'\nSEED = {seed!r}' + COPY
compile(PRE, 'pre', 'exec'); compile(''.join(cfg['source']), 'cfg', 'exec')
nb['cells'].insert(1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=PRE.splitlines(True)))
os.makedirs(out, exist_ok=True)
slug = 'casmi26-atlas-dress'
json.dump(nb, open(os.path.join(out, slug + '.ipynb'), 'w'), indent=1)
image = json.load(open('ref/c6/kernel-metadata.json'))['docker_image']
json.dump({'id': f'your-username/{slug}', 'title': 'CASMI26 atlas dress', 'code_file': slug + '.ipynb', 'language': 'python', 'kernel_type': 'notebook',
           'is_private': True, 'enable_gpu': True, 'enable_internet': False, 'dataset_sources': ['your-username/casmi26-a100-bundle'] + ([seed] if seed else []),
           'competition_sources': [], 'kernel_sources': [], 'model_sources': [], 'docker_image': image}, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=2)
print(out, 'slot', minutes, 'min; workers', workers, 'batch', batch, 'budget', budget, 'GiB')
