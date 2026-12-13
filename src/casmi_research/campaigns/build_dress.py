"""Provenance: original.

Kaggle GPU rehearsal of the campaign notebook: same cells, the bundle taken from its Kaggle copy, a short slot, 6 cores,
the rehearsal jobs, Kaggle access through the kernel's own token, throwaway record dataset.

    python src/casmi_research/campaigns/build_dress.py --slot a|b|ab [--minutes 45] [--out <kernel dir>]
        [--rel <release dir>] [--real-jobs [--swap-input OLD=NEW ...]]
    python src/casmi_research/campaigns/build_dress.py <release_dir> <out_dir> <slot_minutes> <bundle_dataset>   (Nov 12 release)

--slot a|b: notebook kernel casmi26-campaign-dress-<s> from a100/releases/session-2026-11-19<s> (release.json): the slot's
  own bundle dataset (zip rebuilt from it by an extra first cell, under the slot's zip name), its own control dataset (remote
  queue), record dataset casmi26-dress-record-<s>, the bundle's campaign/dress jobs and ship (ICEBERG on 16 structures on CPU
  with uploads to casmi26-dress-out-<s> and on the GPU, a passing check uploading to casmi26-dress-pass-<s>, and the ship
  dress-ship-<s>, which pushes the CPU kernel casmi26-dress-ship-<s>). GPU_DEVICE 0 (slot a) or 1 (slot b) of the T4 pair.
--slot ab: script kernel casmi26-campaign-dress-ab that runs both slot notebooks at the same time (jupyter nbconvert), both in
  /kaggle/working as HOME0, slot A on GPU 0 and slot B on GPU 1: two slots on one host sharing the home folder.
--rel <release dir> (one slot): rehearse that release (its release.json names the slot's notebook, zip and datasets) as
  kernel casmi26-dress-<release dir name without "session-">, folder runs/kernels/dress-<same>.
--real-jobs: run the release's own jobs and ships (JOB_DIRS, SHIP_DIRS as released), not campaign/dress. Their inputs are
  not downloaded: every input dataset of the bundle's jobs is attached to the kernel, and an extra cell sets the controller's
  config input_mounts so that {INPUTS}/<slug> is a link to the mount (the controller hashes the files as after a download).
--swap-input OLD=NEW (with --real-jobs): dataset NEW is attached and mounted where the jobs read OLD, e.g. a small slice of a
  training set. The job.json files stay as released, so the bundle's sha256 check holds; uploads go to the jobs' own datasets.
--cores N: CORES_TOTAL = N without the notebook's cap of twice the CPU count (default 6, capped), so that jobs which start
  together on the A100 also start together on the 4-CPU Kaggle machine (every job's cores are clamped to N).
Also written: <out>/remote/dress-remote-<s>/ (a job for the control dataset's queue). Before the push:
  control_ds.py <s> add --job <out>/remote/dress-remote-<s>
After the rehearsal, reset the control dataset (the A100 run must not find the dress job): control_ds.py <s> init
"""
import argparse, base64, glob, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = json.load(open(os.path.join(HERE, '..', '..', '..', 'ref', 'c6', 'kernel-metadata.json')))['docker_image']
KEEP = "KAGGLE_KEEP_ENV = ['KAGGLE_API_V1_TOKEN', 'KAGGLE_KERNEL_RUN_TYPE', 'KAGGLE_DATA_PROXY_URL']"


def kaggle_cell(nb):
    kc = next(c for c in nb['cells'] if c['cell_type'] == 'code' and 'KAGGLE_OK = False' in ''.join(c['source']))
    src = ''.join(kc['source'])
    assert "'kaggle==2.2.4'" in src
    src = src.replace("for spec in (None,", "subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--upgrade', '--disable-pip-version-check', '--no-cache-dir', 'kaggle==2.2.5', 'kagglesdk'], env=KENV, capture_output=True, text=True)\n    for spec in (None,")
    kc['source'] = src.replace("'kaggle==2.2.4'", "'kaggle==2.2.5'").splitlines(True)


def configure(nb, put):
    cfg = next(c for c in nb['cells'] if c['cell_type'] == 'code')
    lines = ''.join(cfg['source']).splitlines()
    for i, l in enumerate(lines):
        for k, v in put.items():
            if v and l.startswith(k):
                lines[i] = v
                put[k] = None
    assert not [k for k, v in put.items() if v], put
    cfg['source'] = '\n'.join(['import time'] + lines).splitlines(True)
    compile(''.join(cfg['source']), 'cfg', 'exec')


def pre_cell(nb, bundle_name, zip_name):
    pre = f'''# Rehearsal only: stands in for uploading the bundle zip next to the notebook.
import glob, os, zipfile
src = [p for p in glob.glob('/kaggle/input/**/campaign/controller.py', recursive=True) if '/{bundle_name}/' in p]
src = os.path.dirname(os.path.dirname(sorted(src, key=len)[0]))
with zipfile.ZipFile('{zip_name}', 'w', zipfile.ZIP_STORED) as z:
    for root, _, files in os.walk(src):
        for f in files:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), src))
print(src, round(os.path.getsize('{zip_name}') / 1e6, 1), 'MB')'''
    compile(pre, 'pre', 'exec')
    nb['cells'].insert(1, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=pre.splitlines(True)))


def job_inputs(bundle, swaps):
    """{input slug of a bundle job: the dataset mounted for it}."""
    used = set()
    for f in sorted(glob.glob(os.path.join(bundle, 'campaign', 'jobs', '*', 'job.json'))):
        used |= set(json.load(open(f)).get('inputs') or [])
    unknown = sorted(set(swaps) - used)
    assert not unknown, f'--swap-input {unknown}: no job of {bundle} reads it'
    return {i: swaps.get(i, i) for i in sorted(used)}


def mounts_cell(nb, inputs):
    cell = f'''# Rehearsal only: the jobs' inputs are this kernel's attached datasets, linked by the controller (config input_mounts).
import glob, os
INPUTS = {json.dumps(inputs, indent=1)}


def mounted(slug):
    owner, name = slug.split('/')
    for c in (f'/kaggle/input/datasets/{{owner}}/{{name}}', f'/kaggle/input/{{name}}'):
        if os.path.isdir(c):
            return c
    hits = sorted(p for d in range(1, 4) for p in glob.glob('/kaggle/input/' + '*/' * d + name) if os.path.isdir(p))
    assert hits, f'{{slug}} is not attached to this kernel'
    return hits[0]


INPUT_MOUNTS = {{slug: mounted(src) for slug, src in INPUTS.items()}}
for slug, path in INPUT_MOUNTS.items():
    print(slug, '->', path, sorted(os.listdir(path))[:8])'''
    compile(cell, 'mounts', 'exec')
    nb['cells'].insert(2, dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=cell.splitlines(True)))
    old, new = 'cfg = dict(slot=SLOT, root=ROOT,', 'cfg = dict(slot=SLOT, root=ROOT, input_mounts=INPUT_MOUNTS,'
    start = [c for c in nb['cells'] if c['cell_type'] == 'code' and old in ''.join(c['source'])]
    assert len(start) == 1 and ''.join(start[0]['source']).count(old) == 1, old
    start[0]['source'] = ''.join(start[0]['source']).replace(old, new).splitlines(True)
    tail = '''# Rehearsal only: the input links point into /kaggle/input; removed so that the kernel's saved output holds no link to them.
for p in glob.glob(os.path.join(ROOT, 'inputs', '*')):
    if os.path.islink(p):
        os.remove(p)
print('input links removed:', sorted(os.listdir(os.path.join(ROOT, 'inputs'))))'''
    compile(tail, 'tail', 'exec')
    nb['cells'].append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=tail.splitlines(True)))


def uncap_cores(nb):
    old = 'cores_total=min(CORES_TOTAL, 2 * os.cpu_count())'
    start = [c for c in nb['cells'] if c['cell_type'] == 'code' and old in ''.join(c['source'])]
    assert len(start) == 1, old
    start[0]['source'] = ''.join(start[0]['source']).replace(old, 'cores_total=CORES_TOTAL').splitlines(True)


def slot_nb(s, minutes, rel=None, real=False, swaps=None, cores=None):
    rel = rel or os.path.join(HERE, '..', 'releases', f'session-2026-11-19{s}')
    R = json.load(open(os.path.join(rel, 'release.json')))
    nb = json.load(open(os.path.join(rel, R['notebook'])))
    put = {'SESSION_END_IST = ': f"SESSION_END_IST = time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 5.5 * 3600 + {minutes} * 60))",
           'STOP_MARGIN_MIN, ': 'STOP_MARGIN_MIN, KILL_MARGIN_MIN, FINAL_MARGIN_MIN = 10, 9, 3',
           'CORES_TOTAL = ': f'CORES_TOTAL = {cores or 6}',
           'JOB_DIRS, SHIP_DIRS = ': "JOB_DIRS, SHIP_DIRS = ['campaign/dress/jobs'], ['campaign/dress/ship']",
           'RECORD_DATASET = ': f"RECORD_DATASET = 'your-username/casmi26-dress-record-{s}'",
           'POLL_MIN = ': 'POLL_MIN = 5',
           'KAGGLE_KEEP_ENV = ': KEEP,
           'GPU_DEVICE = ': f"GPU_DEVICE = '{'ab'.index(s)}'"}
    if real:
        del put['JOB_DIRS, SHIP_DIRS = ']
    configure(nb, put)
    if cores:
        uncap_cores(nb)
    kaggle_cell(nb)
    pre_cell(nb, R['bundle'].split('/')[1], R['zip'])
    inputs = {}
    if real:
        inputs = job_inputs(os.path.join(rel, 'bundle'), swaps or {})
        mounts_cell(nb, inputs)
    return nb, R, inputs


def remote_job(out, s):
    d = os.path.join(out, 'remote', f'dress-remote-{s}')
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    shutil.copy(os.path.join(HERE, 'tests', 'jobtest_jobs', 'jt-trivial', 'check.py'), d)
    json.dump(dict(name=f'dress-remote-{s}', kind='cpu', cores=1, needs=[], inputs=[], upload=None, priority=7,
                   cmd=['python', 'check.py', '--out', '{OUT}', '--sleep', '30', '--children', '0', '--mib', '20']),
              open(os.path.join(d, 'job.json'), 'w', newline='\n'), indent=1)
    return d


RUN_AB = r'''import base64, json, os, subprocess, sys, time
NB = json.loads(base64.b64decode('@@NB@@'))
os.chdir('/kaggle/working')
print('KAGGLE_* variables present:', sorted(k for k in os.environ if k.startswith('KAGGLE_')), flush=True)
procs = {}
for s, nb in NB.items():
    json.dump(nb, open(f'dress-{s}.ipynb', 'w'), indent=1)
    procs[s] = subprocess.Popen([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--ExecutePreprocessor.timeout=-1',
                                 '--output', f'dress-{s}.out.ipynb', f'dress-{s}.ipynb'], stdout=open(f'nbconvert-{s}.log', 'w'), stderr=subprocess.STDOUT)
    print(time.strftime('%H:%M:%S'), 'slot', s, 'notebook started', flush=True)
    time.sleep(20)
rc = {s: p.wait() for s, p in procs.items()}
for s in NB:
    out = f'dress-{s}.out.ipynb' if os.path.exists(f'dress-{s}.out.ipynb') else None
    print(f'===== slot {s}: nbconvert exit {rc[s]}', flush=True)
    if out:
        for c in json.load(open(out))['cells']:
            if c['cell_type'] == 'code':
                text = ''.join(''.join(o.get('text', '')) if o.get('output_type') == 'stream' else ''.join(o.get('traceback', [])) + json.dumps(o.get('data', {}).get('text/plain', ''))
                               for o in c.get('outputs', []))
                print('--- cell:', ''.join(c['source'])[:80].replace('\n', ' | '), '\n' + text[-2500:], flush=True)
    else:
        print(open(f'nbconvert-{s}.log').read()[-4000:])
    fin = f'casmi26_{s}/campaign/final.json'
    print('final.json', open(fin).read() if os.path.exists(fin) else 'MISSING', flush=True)
print('RESULT', rc, flush=True)
'''


def main():
    if '--slot' not in sys.argv:
        return legacy()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--slot', required=True, choices=['a', 'b', 'ab']); ap.add_argument('--minutes', type=int, default=45); ap.add_argument('--out')
    ap.add_argument('--rel'); ap.add_argument('--real-jobs', action='store_true'); ap.add_argument('--swap-input', action='append', default=[])
    ap.add_argument('--cores', type=int)
    a = ap.parse_args()
    if a.rel and len(a.slot) > 1:
        ap.error('--rel rehearses one slot')
    if a.swap_input and not a.real_jobs:
        ap.error('--swap-input needs --real-jobs')
    swaps = dict(x.split('=', 1) for x in a.swap_input)
    tag = os.path.basename(os.path.normpath(a.rel)).replace('session-', '') if a.rel else a.slot
    slug = f'casmi26-dress-{tag}' if a.rel else f'casmi26-campaign-dress-{a.slot}'
    out = a.out or os.path.join('runs', 'kernels', f'dress-{tag}')
    os.makedirs(out, exist_ok=True)
    nbs = {s: slot_nb(s, a.minutes, a.rel, a.real_jobs, swaps, a.cores) for s in a.slot}
    data = {R['bundle'] for _, R, _ in nbs.values()} | {v for _, _, inputs in nbs.values() for v in inputs.values()}
    meta = {'id': f'your-username/{slug}', 'title': slug, 'language': 'python', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
            'dataset_sources': sorted(data), 'competition_sources': [], 'kernel_sources': [], 'model_sources': [],
            'docker_image': IMAGE}
    if len(nbs) == 1:
        json.dump(nbs[a.slot][0], open(os.path.join(out, slug + '.ipynb'), 'w', newline='\n'), indent=1)
        meta.update(code_file=slug + '.ipynb', kernel_type='notebook')
    else:
        run = RUN_AB.replace('@@NB@@', base64.b64encode(json.dumps({s: nb for s, (nb, _, _) in nbs.items()}).encode()).decode())
        compile(run, 'run', 'exec')
        open(os.path.join(out, 'run.py'), 'w', newline='\n').write(run)
        meta.update(code_file='run.py', kernel_type='script')
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w', newline='\n'), indent=2)
    print(out, f'kernel your-username/{slug}, slot {a.minutes} min, datasets {meta["dataset_sources"]}')
    for s, (_, R, inputs) in nbs.items():
        if inputs:
            print(f'  slot {s}: jobs {R["jobs"]} as released, inputs mounted: {json.dumps(inputs)}')
    for s in a.slot:
        d = remote_job(out, s)
        print(f'  before the push: python src/casmi_research/campaigns/control_ds.py {s} add --job {d}')
    print(f'  push (GPU lock): kaggle kernels push -p {out} --accelerator NvidiaTeslaT4 -t {(a.minutes + 25) * 60}')
    print('  afterwards: ' + '; '.join(f'control_ds.py {s} init' for s in a.slot) + ' (removes the dress job from the queue)')


def legacy():
    rel, out, minutes, bundle = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    nb = json.load(open(os.path.join(rel, 'CASMI26-A100-campaign.ipynb')))
    configure(nb, {'SESSION_END_IST = ': f"SESSION_END_IST = time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 5.5 * 3600 + {minutes} * 60))",
                   'STOP_MARGIN_MIN, ': 'STOP_MARGIN_MIN, KILL_MARGIN_MIN, FINAL_MARGIN_MIN = 10, 9, 3',
                   'CORES_TOTAL = ': 'CORES_TOTAL = 6',
                   'JOB_DIRS, SHIP_DIRS = ': "JOB_DIRS, SHIP_DIRS = ['campaign/tests/dress_jobs'], []",
                   'RECORD_DATASET = ': "RECORD_DATASET = 'your-username/casmi26-dress-record'",
                   'BUNDLE_DATASET = ': f"BUNDLE_DATASET = '{bundle}'",
                   'POLL_MIN = ': 'POLL_MIN = 5',
                   'KAGGLE_KEEP_ENV = ': KEEP})
    kaggle_cell(nb)
    pre_cell(nb, bundle.split('/')[1], 'casmi26_a100_campaign.zip')
    os.makedirs(out, exist_ok=True)
    slug = 'casmi26-campaign-dress'
    json.dump(nb, open(os.path.join(out, slug + '.ipynb'), 'w'), indent=1)
    json.dump({'id': f'your-username/{slug}', 'title': 'CASMI26 campaign dress', 'code_file': slug + '.ipynb', 'language': 'python', 'kernel_type': 'notebook',
               'is_private': True, 'enable_gpu': True, 'enable_internet': True, 'dataset_sources': [bundle], 'competition_sources': [], 'kernel_sources': [],
               'model_sources': [], 'docker_image': IMAGE}, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=2)
    print(out, 'slot', minutes, 'min; bundle', bundle)


if __name__ == '__main__':
    main()
