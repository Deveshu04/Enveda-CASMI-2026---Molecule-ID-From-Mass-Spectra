"""Provenance: original.

Builds the 22-hour campaign delivery: one Run All notebook, one upload zip, the bundle folder, and the runbook.

    python src/casmi_research/campaigns/build_release.py --slot a|b [--end "YYYY-MM-DD HH:MM"] [--upload "<note>"]
    python src/casmi_research/campaigns/build_release.py [<release_dir> ["<slot end, IST>"] [<campaign dir> ...]] [--upload "<note>"]

--slot a|b: one of the two parallel slots of Nov 19-20. Defaults (each can be overridden by its flag):
  release dir   a100/releases/session-2026-11-19<s>                 (--rel)
  slot end      2026-11-20 08:00 IST                                (--end, or the second positional)
  ROOT          /home/aikosh/casmi26_<s> (HOME0/casmi26_<s>)        (--root-name)
  cores         120                                                 (--cores)
  control       your-username/casmi26-a100-control-<s>              (--control)
  record        your-username/casmi26-a100-campaign-<s>             (--record)
  bundle        your-username/casmi26-a100-bundle-<s>               (--bundle-dataset)
  jobs, ships   src/casmi_research/campaigns/slots/<s>/jobs, src/casmi_research/campaigns/slots/<s>/ship   (--jobs, --ship)
  files         CASMI26-A100-slot-<S>.ipynb, casmi26_a100_slot_<s>.zip (distinct names: both slots may share /home/aikosh)
The slot bundle holds the simulator package, the RDKit wheels and the offline wheelhouse (the notebook prepares {SITE} from
them, proven on Nov 12), atlas_worker.py and preflight.csv (the GPU and CPU preflight, and simulate.py), and campaign/:
controller.py, simulate.py, CONTRACT.md, templates/, jobs/ and ship/ from the slot folders, and dress/ (rehearsal jobs and
ship of this slot, run only by build_dress.py's notebook). The 478k-structure atlas (structures.csv), bench_*.json and the
other atlas_*.py scripts served only the Nov 12 jobs and are left out. Every job is checked: job.json valid for
controller.py, name = folder, names and upload datasets unique across both slots, {BUNDLE}/<path> present in the bundle,
no `pip install --user` (the A100 home, with its ~/.local site-packages, is shared by both slots), and every copy of an
src/casmi_research/rejudge/ module in a job folder byte-identical to its source (module_copies.py; checked before anything is built). The notebook sets
TMPDIR=/tmp/casmi26_<s> and, when two MIG devices are visible, CUDA_VISIBLE_DEVICES to the slot's own (A first, B second).
It holds this release's MANIFEST sha256 (also in release.json): it extracts the uploaded zip only when its MANIFEST matches,
downloads the bundle dataset otherwise, and stops before the controller starts when the bundle it ends up with is another
release's (an older zip of the same name, an older dataset version). Notebook-only changes leave MANIFEST and zip unchanged.

Without --slot: the Nov 12 release (a100/releases/session-2026-11-12b, ROOT casmi26_atlas, 250 cores, the unsuffixed
datasets, src/casmi_research/campaigns/jobs and ship, structures.csv for atlas-rest). Its MANIFEST changes on a rebuild only through files
changed on purpose since Nov 12: campaign/CONTRACT.md (two-slot section) and campaign/controller.py (hand-download zips
named <ROOT basename>_run_<job>.zip), both Nov 16; the notebook is unchanged.

The zip is deterministic (fixed timestamps and modes, sorted order): a rebuild from the same sources reproduces
bundle/MANIFEST.json and the zip byte for byte. release.json (next to the notebook, not in the bundle) records the settings
for build_dress.py.

--upload "<note>": afterwards sends bundle/ as a new version of the bundle dataset (created if missing; --dir-mode zip,
temporary dataset-metadata.json), waits until it is ready and checks that the listing holds every MANIFEST file.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, types, zipfile

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('rel_pos', nargs='?'); ap.add_argument('end_pos', nargs='?'); ap.add_argument('extra', nargs='*')
ap.add_argument('--slot', type=str.lower, choices=['a', 'b']); ap.add_argument('--rel'); ap.add_argument('--end')
ap.add_argument('--root-name'); ap.add_argument('--cores', type=int); ap.add_argument('--control'); ap.add_argument('--record')
ap.add_argument('--bundle-dataset'); ap.add_argument('--jobs'); ap.add_argument('--ship'); ap.add_argument('--upload', metavar='NOTE')
A = ap.parse_args()
SLOT = A.slot
s = SLOT or ''
REL = A.rel or A.rel_pos or (f'runs/releases/session-{s}' if SLOT else 'runs/releases/session-atlas')
END_IST = A.end or A.end_pos or ('2026-11-20 08:00' if SLOT else '2026-11-13 08:00')
ROOT_NAME = A.root_name or (f'casmi26_{s}' if SLOT else 'casmi26_atlas')
CORES = A.cores or (120 if SLOT else 250)
CONTROL = A.control or 'your-username/casmi26-a100-control' + (f'-{s}' if SLOT else '')
RECORD = A.record or 'your-username/casmi26-a100-campaign' + (f'-{s}' if SLOT else '')
BUNDLE_DS = A.bundle_dataset or 'your-username/casmi26-a100-bundle' + (f'-{s}' if SLOT else '')
NB_NAME = f'CASMI26-A100-slot-{s.upper()}.ipynb' if SLOT else 'CASMI26-A100-campaign.ipynb'
ZIP_NAME = f'casmi26_a100_slot_{s}.zip' if SLOT else 'casmi26_a100_campaign.zip'
NL = '\n' if SLOT else None
S, AT, C = 'src/casmi_research/isomers/atlas/assets/', 'src/casmi_research/isomers/atlas/', 'src/casmi_research/campaigns/'
JOBS_SRC = A.jobs or (f'{C}slots/{s}/jobs' if SLOT else C + 'jobs')
SHIP_SRC = A.ship or (f'{C}slots/{s}/ship' if SLOT else C + 'ship')
sys.path.insert(0, C)
import controller, module_copies
stale = module_copies.refusal([JOBS_SRC])
if stale:
    sys.exit(stale)

B = os.path.join(REL, 'bundle')
shutil.rmtree(B, ignore_errors=True)
os.makedirs(os.path.join(B, 'rdkit'))
with zipfile.ZipFile(S + 'casmi26-iceberg.zip') as z:
    z.extractall(os.path.join(B, 'pkg'))
for f in os.listdir(os.path.join(B, 'pkg', 'wheels')):
    if f.startswith('rdkit'):
        shutil.move(os.path.join(B, 'pkg', 'wheels', f), os.path.join(B, 'rdkit', f[:-4]))
shutil.copy(S + 'rdkit-2025.3.6-cp311-cp311-manylinux_2_28_x86_64.whl', os.path.join(B, 'rdkit'))
shutil.copytree(S + 'wheelhouse', os.path.join(B, 'wheelhouse'))
if not SLOT:
    for f in ('bench_np.json', 'bench_enveda.json'):
        shutil.copy(S + 'inputs/' + f, B)
for f in ('atlas_worker.py',) if SLOT else ('atlas_worker.py', 'atlas_bench.py', 'atlas_sync.py', 'atlas_report.py', 'atlas_finish.py'):
    shutil.copy(AT + f, B)
os.makedirs(os.path.join(B, 'campaign'))
for f in ('controller.py', 'simulate.py', 'CONTRACT.md'):
    if os.path.exists(C + f):
        shutil.copy(C + f, os.path.join(B, 'campaign'))
ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.gitkeep')
srcs = {'jobs': JOBS_SRC, 'ship': SHIP_SRC, 'templates': C + 'templates'}
for d in ('jobs', 'ship', 'templates') + tuple(A.extra):
    src = srcs.get(d, C + d)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(B, 'campaign', d), ignore=ignore)
    elif SLOT:
        os.makedirs(os.path.join(B, 'campaign', d), exist_ok=True)


def dress(slot, base):
    """Rehearsal jobs and ship of one slot (build_dress.py runs them): ICEBERG on 16 structures on CPU (uploads) and on the GPU
    (elastic), a check that passes and uploads, and a ship that pushes a trivial CPU kernel when the check passed."""
    check_py = os.path.join(C, 'tests', 'jobtest_jobs', 'jt-trivial', 'check.py')
    sim = ['python', '{BUNDLE}/campaign/simulate.py', '--structures', '{BUNDLE}/preflight.csv', '--threads', '1', '--cpu-bs', '16']
    jobs = {f'dress-sim-{slot}': dict(kind='cpu', cores=2, priority=5, upload=f'your-username/casmi26-dress-out-{slot}', upload_every_min=3,
                                      cmd=sim + ['--shard-size', '4']),
            f'dress-gpu-{slot}': dict(kind='gpu', cores=4, cores_min=2, gpu_mem_gib=6, gpu_optional=True, priority=1, upload=None,
                                      cmd=sim + ['--shard-size', '8', '--gpu-workers', '1', '--gpu-bs', '32', '--gpu-threads', '2']),
            f'dress-pass-{slot}': dict(kind='cpu', cores=1, priority=6, upload=f'your-username/casmi26-dress-pass-{slot}', upload_every_min=0,
                                       cmd=['python', 'check.py', '--out', '{OUT}', '--sleep', '90', '--children', '1', '--mib', '50'])}
    for name, spec in jobs.items():
        d = os.path.join(base, 'jobs', name)
        os.makedirs(d)
        json.dump(dict(name=name, needs=[], inputs=[], **spec), open(os.path.join(d, 'job.json'), 'w', newline='\n'), indent=1)
        if 'check.py' in spec['cmd']:
            shutil.copy(check_py, d)
    d = os.path.join(base, 'ship', f'dress-ship-{slot}')
    os.makedirs(d)
    json.dump(dict(needs=f'dress-pass-{slot}', require_pass=True), open(os.path.join(d, 'ship.json'), 'w', newline='\n'))
    open(os.path.join(d, 'ship.py'), 'w', newline='\n').write(f"print('casmi26 dress ship {slot}: pushed by the slot {slot.upper()} controller')\n")
    json.dump({'id': f'your-username/casmi26-dress-ship-{slot}', 'title': f'casmi26-dress-ship-{slot}', 'code_file': 'ship.py', 'language': 'python',
               'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': [],
               'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, open(os.path.join(d, 'kernel-metadata.json'), 'w', newline='\n'), indent=2)
    return sorted(jobs), [f'dress-ship-{slot}']


if SLOT:
    dress_jobs, dress_ships = dress(s, os.path.join(B, 'campaign', 'dress'))

jobs = []
for j in sorted(os.listdir(os.path.join(B, 'campaign', 'jobs'))):
    f = os.path.join(B, 'campaign', 'jobs', j, 'job.json')
    if not os.path.exists(f):
        print(f'WARNING: jobs/{j} has no job.json: the controller will ignore it'); continue
    spec = json.load(open(f))
    assert spec.get('name') == j, (j, spec.get('name'))
    assert spec.get('kind') in ('cpu', 'gpu') and isinstance(spec.get('cmd'), list), j
    jobs.append(j)
ships = sorted(os.listdir(os.path.join(B, 'campaign', 'ship')))

import pandas as pd
st = pd.read_parquet(S + 'inputs/structures.parquet')
if not SLOT:
    st.to_csv(os.path.join(B, 'structures.csv'), index=False, lineterminator='\n')
pre = st[st.tier == 1].head(16).assign(order=range(16))
pre.to_csv(os.path.join(B, 'preflight.csv'), index=False, lineterminator='\n')

sha = {}
for root, dirs, files in os.walk(B):
    dirs.sort()
    for f in sorted(files):
        p = os.path.join(root, f)
        sha[os.path.relpath(p, B).replace(os.sep, '/')] = hashlib.sha256(open(p, 'rb').read()).hexdigest()


def check_slot_jobs():
    """Both slots' job folders, as the controller will see them; returns problems (empty: fine)."""
    bad, names, uploads = [], {}, {}
    known = set(sha) | {'/'.join(k.split('/')[:i]) for k in sha for i in range(1, k.count('/') + 1)}
    for slot in ('a', 'b'):
        root = JOBS_SRC if slot == s else f'{C}slots/{slot}/jobs'
        for j in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            folder = os.path.join(root, j)
            if not os.path.isfile(os.path.join(folder, 'job.json')):
                continue
            spec = json.load(open(os.path.join(folder, 'job.json')))
            where = f'slot {slot.upper()} jobs/{j}'
            try:
                v = controller.Controller.validate(types.SimpleNamespace(cores_total=CORES, gpu_total=19.5), spec, folder)
            except Exception as e:
                if slot == s:
                    bad.append(f'{where}: job.json {e!r}')
                else:
                    print(f'WARNING: {where}: job.json {e!r} (checked when that slot is built)')
                continue
            if spec.get('name') != j:
                (bad.append if slot == s else lambda m: print('WARNING:', m, '(checked when that slot is built)'))(f'{where}: name {spec.get("name")!r} is not the folder name')
            if v['name'] in names:
                bad.append(f'{where}: name {v["name"]} also in {names[v["name"]]}')
            names[v['name']] = where
            if v['upload']:
                if v['upload'] in uploads:
                    bad.append(f'{where}: upload {v["upload"]} also used by {uploads[v["upload"]]}')
                uploads[v['upload']] = where
            if int(spec.get('cores', 1)) > CORES:
                print(f'WARNING: {where}: cores {spec.get("cores")} above the slot\'s {CORES}: clamped to {CORES}')
            for r, _, fs in os.walk(folder):
                for f in fs:
                    if f.endswith(('.py', '.sh', '.json', '.txt')):
                        text = open(os.path.join(r, f), encoding='utf8', errors='replace').read()
                        if re.search(r'pip[^\n]{0,200}install[^\n]{0,200}--user', text):
                            (bad.append if slot == s else lambda m: print('WARNING:', m))(f'{where}/{f}: pip install --user writes the shared ~/.local of the A100 home: use --target')
            if slot == s:
                for x in re.findall(r'\{BUNDLE\}/([^\s"\']+)', ' '.join(spec['cmd'])):
                    if x.rstrip('/') not in known:
                        bad.append(f'{where}: cmd reads {{BUNDLE}}/{x}, which is not in this bundle')
    for n in names:
        if n.startswith('dress-'):
            bad.append(f'{names[n]}: job names starting with dress- are reserved for the rehearsal')
    for sh_ in ships:
        f = os.path.join(B, 'campaign', 'ship', sh_)
        spec = json.load(open(os.path.join(f, 'ship.json'))) if os.path.exists(os.path.join(f, 'ship.json')) else {}
        if not isinstance(spec.get('needs'), str) or not os.path.exists(os.path.join(f, 'kernel-metadata.json')):
            bad.append(f'ship/{sh_}: needs ship.json with "needs" and a kernel-metadata.json')
        elif spec['needs'] not in jobs:
            print(f'WARNING: ship/{sh_} needs {spec["needs"]}, which is not a job of this bundle (it must arrive through {CONTROL})')
    return bad


if SLOT:
    problems = check_slot_jobs()
    if problems:
        sys.exit('NOT BUILT:\n  ' + '\n  '.join(problems))
    man = dict(slot=s.upper(), root=ROOT_NAME, cores=CORES, control=CONTROL, record=RECORD, bundle=BUNDLE_DS, jobs=jobs, ships=ships,
               dress_jobs=dress_jobs, dress_ships=dress_ships, sha256=sha)
else:
    man = dict(structures=len(st), tier0=int((st.tier == 0).sum()), shard_size=500, jobs=jobs, ships=ships, sha256=sha)
json.dump(man, open(os.path.join(B, 'MANIFEST.json'), 'w', newline=NL), indent=1)
zpath = os.path.join(REL, ZIP_NAME)
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for rel in ['MANIFEST.json'] + sorted(sha):
        zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
        z.writestr(zi, open(os.path.join(B, rel), 'rb').read(), compresslevel=6)

CONFIG = f'''SESSION_END_IST = '{END_IST}'     # when the A100 slot ends, India time
STOP_MARGIN_MIN, KILL_MARGIN_MIN, FINAL_MARGIN_MIN = 35, 30, 15   # compute stop (SIGTERM), SIGKILL, last uploads: minutes before the end
CORES_TOTAL = 250                        # CPU cores the jobs may use together
JOB_DIRS, SHIP_DIRS = ['campaign/jobs'], ['campaign/ship']        # in the bundle
CONTROL_DATASET = 'your-username/casmi26-a100-control'           # remote queue: new jobs and cancellations, read every POLL_MIN minutes
RECORD_DATASET = 'your-username/casmi26-a100-campaign'           # campaign log and status, saved every 30 minutes
BUNDLE_DATASET = 'your-username/casmi26-a100-bundle'             # used only when casmi26_a100_campaign.zip was not uploaded
POLL_MIN = 15
KAGGLE_KEEP_ENV = []                     # rehearsal only
GPU_BUDGET_GIB = None                    # None on the A100 (the whole slice)'''

SETUP = '''import calendar, glob, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, zipfile

HOME0 = os.getcwd()
ROOT = os.path.join(HOME0, 'casmi26_atlas')
CAMP, SITE, KHOME, B, PKG = (os.path.join(ROOT, d) for d in ('campaign', 'site', 'kaggle_home', 'bundle', 'pkg'))
for d in (CAMP, KHOME):
    os.makedirs(d, exist_ok=True)
END = calendar.timegm(time.strptime(SESSION_END_IST, '%Y-%m-%d %H:%M')) - 5.5 * 3600
STOP, KILL, FINAL_BY = (END - m * 60 for m in (STOP_MARGIN_MIN, KILL_MARGIN_MIN, FINAL_MARGIN_MIN))
SUP = os.path.join(CAMP, 'supervisor.json')


def alive(pid, start=None):
    try:                                             # a finished child that nobody waited for still exists, as a zombie
        with open(f'/proc/{pid}/stat') as f:
            s = f.read().rsplit(')', 1)[1].split()
        return s[0] not in 'ZX' and (not start or s[19] == start)
    except (OSError, IndexError, TypeError):
        return False


def clock(t):
    return time.strftime('%H:%M', time.gmtime(t + 5.5 * 3600))


def output(*cmd):
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


sup = json.load(open(SUP)) if os.path.exists(SUP) else {}
ALREADY = bool(sup) and alive(sup['pid'], sup.get('pst'))
assert END - time.time() < 26 * 3600, 'SESSION_END_IST is more than 26 hours away: check the date'
assert ALREADY or STOP - time.time() > 20 * 60, 'less than 20 minutes of compute before the stop: check SESSION_END_IST'
gpu_query = ("import json, torch; p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None; "
         "print(json.dumps(dict(torch=torch.__version__, cuda=torch.cuda.is_available(), name=p.name if p else 'none', gib=p.total_memory / 2 ** 30 if p else 0)))")
gpu = json.loads([l for l in output(sys.executable, '-c', gpu_query).splitlines() if l.startswith('{')][-1])
mem = [l for l in open('/proc/meminfo') if l.startswith('MemTotal')]
env = {'python': sys.version.split()[0], 'torch': gpu['torch'], 'cuda available': gpu['cuda'], 'GPU': gpu['name'], 'GPU memory (GiB)': round(gpu['gib'], 2),
       'nvidia-smi -L': output('nvidia-smi', '-L').replace('\\n', '; ')[:300], 'CPU cores': os.cpu_count(),
       'RAM (GiB)': round(int(mem[0].split()[1]) / 2 ** 20) if mem else '?', 'disk free (GiB)': round(shutil.disk_usage(ROOT).free / 2 ** 30)}
json.dump(env, open(os.path.join(CAMP, 'env.json'), 'w'), indent=1)
for k, v in env.items():
    print(f'{k:18} {v}')
print(f'now {clock(time.time())} IST; compute stops {clock(STOP)} IST; slot ends {clock(END)} IST;', 'controller already running' if ALREADY else 'fresh start')
assert gpu['cuda'], 'no GPU visible to torch'
GPU_GIB = round(min(GPU_BUDGET_GIB or gpu['gib'], gpu['gib']), 2)
'''

KAGGLE = '''KENV = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_') or k in KAGGLE_KEEP_ENV}
KENV.update(HOME=KHOME, KAGGLE_CONFIG_DIR=os.path.join(KHOME, '.kaggle'), PYTHONUTF8='1')


def kg(*args, timeout=1800):
    r = subprocess.run([sys.executable, '-m', 'kaggle', *args], env=KENV, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)[-800:]


KAGGLE_OK = False
if os.path.exists(os.path.join(HOME0, 'kaggle.json')) or KAGGLE_KEEP_ENV:
    os.makedirs(KENV['KAGGLE_CONFIG_DIR'], exist_ok=True)
    if os.path.exists(os.path.join(HOME0, 'kaggle.json')):
        shutil.copy(os.path.join(HOME0, 'kaggle.json'), KENV['KAGGLE_CONFIG_DIR'])
        os.chmod(os.path.join(KENV['KAGGLE_CONFIG_DIR'], 'kaggle.json'), 0o600)
    for spec in (None, 'kaggle==2.2.4', 'kaggle'):
        if spec:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--disable-pip-version-check', '--no-cache-dir',
                            '--timeout', '60', '--retries', '2', spec], env=KENV, capture_output=True, text=True)
        if kg('--version')[0] == 0:
            break
    rc, text = kg('datasets', 'files', BUNDLE_DATASET)
    KAGGLE_OK = rc == 0
    print('Kaggle access:', 'OK' if KAGGLE_OK else 'FAILED\\n' + text[-400:])
    if KAGGLE_OK:
        rc, text = kg('datasets', 'status', CONTROL_DATASET)
        print('remote queue', CONTROL_DATASET + ':', 'found' if rc == 0 else 'not found (the controller keeps trying)')
else:
    print('kaggle.json is not next to this notebook: running offline. Results must then be downloaded by hand at the end.')
'''

BUNDLE = '''BZIP = os.path.join(HOME0, 'casmi26_a100_campaign.zip')
if os.path.isdir(B) and os.path.exists(BZIP) and not ALREADY:
    with zipfile.ZipFile(BZIP) as z:
        if z.read('MANIFEST.json') != open(os.path.join(B, 'MANIFEST.json'), 'rb').read():
            shutil.rmtree(B + '.old', ignore_errors=True)
            os.replace(B, B + '.old')
            print('an older bundle folder was moved to', B + '.old')
if not os.path.isdir(B):
    if os.path.exists(BZIP):
        zipfile.ZipFile(BZIP).extractall(B)
    else:
        assert KAGGLE_OK, 'upload casmi26_a100_campaign.zip next to this notebook (or kaggle.json, so that it can be downloaded)'
        rc, text = kg('datasets', 'download', BUNDLE_DATASET, '-p', B, '--unzip')
        assert rc == 0, text
manifest = json.load(open(os.path.join(B, 'MANIFEST.json')))
bad = [f for f, h in manifest['sha256'].items()
       if not os.path.exists(os.path.join(B, f)) or hashlib.sha256(open(os.path.join(B, f), 'rb').read()).hexdigest() != h]
assert not bad, f'bundle files missing or changed: {bad[:5]}'
assert os.path.exists(os.path.join(B, 'campaign', 'controller.py')), 'this is not the campaign bundle: upload casmi26_a100_campaign.zip'
print('bundle verified:', len(manifest['sha256']), 'files;', manifest['structures'], 'atlas structures; jobs', manifest['jobs'], '; ship', manifest['ships'])

if not os.path.isdir(PKG):
    shutil.copytree(os.path.join(B, 'pkg'), PKG)
    tag = f'cp{sys.version_info[0]}{sys.version_info[1]}'
    wheel = glob.glob(os.path.join(B, 'rdkit', f'rdkit-*-{tag}-{tag}-*.whl'))
    if wheel:
        shutil.copy(wheel[0], os.path.join(PKG, 'wheels'))
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '-d', os.path.join(PKG, 'wheels'), 'rdkit==2025.3.6'], check=True)
NEED = {'numpy': 'numpy', 'pandas': 'pandas', 'dateutil': 'python-dateutil', 'pytz': 'pytz', 'tzdata': 'tzdata', 'six': 'six', 'tqdm': 'tqdm',
        'packaging': 'packaging', 'yaml': 'pyyaml', 'fsspec': 'fsspec', 'typing_extensions': 'typing_extensions'}
for module, name in NEED.items():
    if importlib.util.find_spec(module) is None and not glob.glob(os.path.join(SITE, module + '*')):
        base = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps', '--target', SITE]
        r = subprocess.run(base + ['--no-index', '--find-links', os.path.join(B, 'wheelhouse'), name], capture_output=True, text=True)
        if r.returncode:
            r = subprocess.run(base + [name], capture_output=True, text=True)
        print(name, 'installed' if r.returncode == 0 else 'FAILED ' + r.stderr[-300:])
WENV = dict(os.environ, PYTHONPATH=SITE)
site = ("import sys, types; sys.path.insert(0, sys.argv[1]); import ice_runner as R; "
        "print('simulator site ready, rdkit', R.setup_env(types.SimpleNamespace(pkg=sys.argv[1], site=sys.argv[2], any_rdkit=False), R.Log()))")
r = subprocess.run([sys.executable, '-c', site, PKG, SITE], env=WENV, capture_output=True, text=True)
print(r.stdout[-400:], r.stderr[-1500:] if r.returncode else '')
assert r.returncode == 0, 'the simulator environment could not be prepared: send the lines above'
'''

SLOT_BUNDLE = '''BZIP = os.path.join(HOME0, BUNDLE_ZIP)
MANIFEST_SHA256 = '@@MANIFEST_SHA256@@'   # this release's bundle; any other is refused
MF = os.path.join(B, 'MANIFEST.json')
sha = lambda data: hashlib.sha256(data).hexdigest()
if os.path.isdir(B) and not ALREADY and (not os.path.exists(MF) or sha(open(MF, 'rb').read()) != MANIFEST_SHA256):
    shutil.rmtree(B + '.old', ignore_errors=True)
    os.replace(B, B + '.old')
    print('a bundle folder of another release was moved to', B + '.old')
if not os.path.isdir(B):
    zipped = None
    if os.path.exists(BZIP):
        with zipfile.ZipFile(BZIP) as z:
            zipped = sha(z.read('MANIFEST.json')) if 'MANIFEST.json' in z.namelist() else 'none'
    if zipped == MANIFEST_SHA256:
        zipfile.ZipFile(BZIP).extractall(B)
    else:
        if zipped:
            print(f'{BUNDLE_ZIP} here is not this release (MANIFEST {zipped[:16]}, this release {MANIFEST_SHA256[:16]}): downloading {BUNDLE_DATASET} instead')
        assert KAGGLE_OK, f'STOP: upload this release\\'s {BUNDLE_ZIP} next to this notebook (or kaggle.json, so that it can be downloaded), then Run All again'
        rc, text = kg('datasets', 'download', BUNDLE_DATASET, '-p', B, '--unzip')
        assert rc == 0, text
got = sha(open(MF, 'rb').read()) if os.path.exists(MF) else 'none'
assert got == MANIFEST_SHA256, (f'STOP: the bundle in {B} is not this release (MANIFEST {got[:16]}, this release {MANIFEST_SHA256[:16]}); nothing was started. '
                                f'Upload this release\\'s {BUNDLE_ZIP} and Run All again')
manifest = json.load(open(MF))
bad = [f for f, h in manifest['sha256'].items()
       if not os.path.exists(os.path.join(B, f)) or hashlib.sha256(open(os.path.join(B, f), 'rb').read()).hexdigest() != h]
assert not bad, f'bundle files missing or changed: {bad[:5]}'
assert os.path.exists(os.path.join(B, 'campaign', 'controller.py')), f'this is not the campaign bundle: upload {BUNDLE_ZIP}'
assert manifest.get('slot') == SLOT, f"this is the bundle of slot {manifest.get('slot')}, not of slot {SLOT}: upload {BUNDLE_ZIP}"
print('bundle verified:', len(manifest['sha256']), 'files; slot', manifest['slot'], '; MANIFEST', got[:16], '; jobs', manifest['jobs'], '; ship', manifest['ships'])

'''

PREFLIGHT = '''if ALREADY:
    print('the controller is running: preflight skipped')
else:
    runs = {}
    for dev, extra in (('cuda', ['--bs', '16', '--memfrac', str(round(4 / gpu['gib'], 4))]), ('cpu', ['--bs', '16', '--threads', '1', '--max-shards', '1'])):
        out = os.path.join(ROOT, 'preflight_' + dev)
        shutil.rmtree(out, ignore_errors=True)
        cmd = [sys.executable, os.path.join(B, 'atlas_worker.py'), '--pkg', PKG, '--structures', os.path.join(B, 'preflight.csv'), '--out', out,
               '--site', SITE, '--device', dev, '--shard-size', '16' if dev == 'cuda' else '4'] + extra
        runs[dev] = (out, subprocess.Popen(cmd, env=WENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for dev, (out, p) in runs.items():
        text = p.communicate(timeout=1200)[0]
        log = os.path.join(out, 'progress_w0.jsonl')
        rec = json.loads(open(log).readline()) if os.path.exists(log) else None
        if not rec or rec['with_spectra'] < 0.75 * rec['structures']:
            print(text[-3000:])
            raise RuntimeError(f'{dev} preflight failed: send the lines above; nothing else was started')
        print(f"{dev.upper()} preflight passed on {rec['gpu']}: {rec['with_spectra']}/{rec['structures']} structures, {rec['predictions']} spectra in {rec['seconds']} s"
              + (f", peak {rec['gpu_mem_gb']} GiB" if dev == 'cuda' else ''))
'''

START = '''CFG = os.path.join(CAMP, 'config.json')
if ALREADY:
    print('the controller is already running: nothing new was started')
else:
    cfg = dict(root=ROOT, bundle=B, pkg=PKG, site=SITE, python=sys.executable, end=END, stop=STOP, kill=KILL, final_by=FINAL_BY,
               cores_total=min(CORES_TOTAL, 2 * os.cpu_count()), gpu_gib=GPU_GIB, job_dirs=JOB_DIRS, ship_dirs=SHIP_DIRS,
               kaggle_home=KHOME if KAGGLE_OK else None, kaggle_keep_env=KAGGLE_KEEP_ENV, control_dataset=CONTROL_DATASET,
               record_dataset=RECORD_DATASET, poll_min=POLL_MIN, record_every_min=30, kill_grace_s=(STOP_MARGIN_MIN - KILL_MARGIN_MIN) * 60)
    json.dump(cfg, open(CFG, 'w'), indent=1)
    for f in ('final.json', 'STOP_NOW'):
        if os.path.exists(os.path.join(CAMP, f)):
            os.remove(os.path.join(CAMP, f))
    p = subprocess.Popen([sys.executable, os.path.join(B, 'campaign', 'controller.py'), 'supervise', '--config', CFG], stdin=subprocess.DEVNULL,
                         stdout=open(os.path.join(CAMP, 'controller.out'), 'a'), stderr=subprocess.STDOUT, start_new_session=True,
                         env=dict(os.environ, PYTHONUTF8='1'))
    time.sleep(1)
    json.dump(dict(pid=p.pid, pst=open(f'/proc/{p.pid}/stat').read().rsplit(')', 1)[1].split()[19], t=time.time()), open(SUP, 'w'))
    time.sleep(60)
    if not alive(p.pid) or not os.path.exists(os.path.join(CAMP, 'status.json')):
        print(open(os.path.join(CAMP, 'controller.out')).read()[-3000:])
        raise RuntimeError('the controller stopped right after starting: send the lines above')
    print('controller running (pid', p.pid, '); it works without this notebook from now on')
print(open(os.path.join(CAMP, 'campaign.log')).read()[-2500:])
'''

MONITOR = '''def table():
    s = json.load(open(os.path.join(CAMP, 'status.json')))
    print(f"{s['now'][11:16]} IST {s['phase']} | cores {s['cores_used']}/{s['cores_total']} | GPU {s['gpu_used']}/{s['gpu_gib']} GiB | "
          f"queue read {s['queue']['last_ok']} | record saved {s['record']['last_ok']} | stop {s['stop'][11:16]}" + (f" | {s['errors']} errors" if s['errors'] else ''))
    for j in s['jobs']:
        print(f"  {j['name'][:18]:18} {j['state'][:10]:10} cores {j['cores']:>3} GPU {j['gpu']:>4} | {j['start']}-{j['end'] if j['end'] != '--:--' else '     '} "
              f"{j['minutes']:>4} min | uploads {j['uploads']:>5} last {j['last_upload']} {j['final'] or ''} | {j['note'][:50]}")
    for x in s['ships']:
        print(f"  ship {x['name']}: {x['state']} {x['reason'][:60]}")
    print(flush=True)


# One block every 5 minutes until the campaign seals itself. Interrupting this cell stops nothing.
while not os.path.exists(os.path.join(CAMP, 'final.json')) and time.time() < END - 120:
    sup = json.load(open(SUP))
    if not alive(sup['pid'], sup.get('pst')) and not os.path.exists(os.path.join(CAMP, 'final.json')):
        p = subprocess.Popen([sys.executable, os.path.join(B, 'campaign', 'controller.py'), 'supervise', '--config', CFG], stdin=subprocess.DEVNULL,
                             stdout=open(os.path.join(CAMP, 'controller.out'), 'a'), stderr=subprocess.STDOUT, start_new_session=True,
                             env=dict(os.environ, PYTHONUTF8='1'))
        time.sleep(1)
        json.dump(dict(pid=p.pid, pst=open(f'/proc/{p.pid}/stat').read().rsplit(')', 1)[1].split()[19], t=time.time()), open(SUP, 'w'))
        print('the supervisor had stopped: restarted', flush=True)
    try:
        table()
    except Exception as e:
        print('status not readable yet:', repr(e)[:200], flush=True)
    for _ in range(30):
        if os.path.exists(os.path.join(CAMP, 'final.json')):
            break
        time.sleep(10)
'''

FINAL = '''# Waits for the seal (normally at 07:45 IST), then shows the report. The campaign seals itself without this notebook.
while not os.path.exists(os.path.join(CAMP, 'final.json')) and time.time() < END - 60:
    time.sleep(10)
fin = json.load(open(os.path.join(CAMP, 'final.json'))) if os.path.exists(os.path.join(CAMP, 'final.json')) else {}
rep = os.path.join(CAMP, 'CAMPAIGN_REPORT.md')
print(open(rep).read() if os.path.exists(rep) else open(os.path.join(CAMP, 'campaign.log')).read()[-4000:])
print(f"{clock(time.time())} IST; slot ends {clock(END)} IST")
bad = {k: v for k, v in fin.get('final_uploads', {}).items() if v not in ('ok', 'none')}
if fin and not bad and fin.get('record_saved'):
    print('Every job output was saved to Kaggle and read back: nothing more is needed.')
else:
    print('NOT everything was saved to Kaggle:', bad or 'campaign record', '; download these from the file browser NOW, before the slot ends:',
          fin.get('hand_download', []) + ['casmi26_atlas/campaign/campaign.log'])
'''

HEAD = '''# CASMI26 on the A100: the overnight campaign (22 hours, unattended)

Upload next to this notebook: `casmi26_a100_campaign.zip` and `kaggle.json`. Check `SESSION_END_IST` in the first cell, then **Run All**.

The notebook checks the machine, prepares the simulator, proves it on the GPU and on the CPU, and starts the job controller. The
controller runs the jobs of the bundle (the rest of the spectrum atlas, the PubChem-isomer simulation and benchmark, the fine-tuning
jobs) on the GPU slice and on 250 CPU cores, saves every job's output to private Kaggle datasets, reads new jobs and cancellations
from `casmi26-a100-control` every 15 minutes, stops all compute at 07:25 IST, saves for the last time and seals itself at 07:45 IST,
even if this page or the notebook kernel has gone away. The monitor cell prints a job table every 5 minutes.

If a cell fails, nothing after it has started: copy the text it printed and send it.'''


def edit(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


if SLOT:
    U = s.upper()
    CONFIG = f'''SESSION_END_IST = '{END_IST}'     # when the A100 slot ends, India time
SLOT, ROOT_NAME = '{U}', '{ROOT_NAME}'          # this notebook's slot and its folder in /home/aikosh (the other slot has its own)
STOP_MARGIN_MIN, KILL_MARGIN_MIN, FINAL_MARGIN_MIN = 35, 30, 15   # compute stop (SIGTERM), SIGKILL, last uploads: minutes before the end
CORES_TOTAL = {CORES}                        # CPU cores this slot's jobs may use together
JOB_DIRS, SHIP_DIRS = ['campaign/jobs'], ['campaign/ship']        # in the bundle
CONTROL_DATASET = '{CONTROL}'         # remote queue of this slot: new jobs and cancellations, read every POLL_MIN minutes
RECORD_DATASET = '{RECORD}'         # this slot's campaign log and status, saved every 30 minutes
BUNDLE_DATASET = '{BUNDLE_DS}'           # used only when {ZIP_NAME} was not uploaded
BUNDLE_ZIP = '{ZIP_NAME}'
POLL_MIN = 15
KAGGLE_KEEP_ENV = []                     # rehearsal only
GPU_BUDGET_GIB = None                    # None on the A100 (the whole slice)
GPU_DEVICE = 'auto'                      # 'auto': the slice this notebook sees; if it sees two MIG devices, slot A takes the first, B the second
PREFLIGHT = True                         # False skips the GPU and CPU simulator check'''
    SETUP = edit(SETUP, "import calendar, glob, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, zipfile",
                 "import calendar, glob, hashlib, importlib.util, json, os, re, shutil, signal, subprocess, sys, time, zipfile")
    SETUP = edit(SETUP, "ROOT = os.path.join(HOME0, 'casmi26_atlas')", "ROOT = os.path.join(HOME0, ROOT_NAME)")
    SETUP = edit(SETUP, "sup = json.load(open(SUP)) if os.path.exists(SUP) else {}\n", '''TMP = os.path.join('/tmp', ROOT_NAME)
os.makedirs(TMP, exist_ok=True)
os.environ['TMPDIR'] = TMP
MIG = re.findall(r'UUID: (MIG-[0-9A-Za-z-]+)', output('nvidia-smi', '-L'))
if GPU_DEVICE != 'auto':
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_DEVICE)
elif len(MIG) > 1 and not os.environ.get('CUDA_VISIBLE_DEVICES'):
    os.environ['CUDA_VISIBLE_DEVICES'] = MIG[min('AB'.index(SLOT), len(MIG) - 1)]
    print(f'{len(MIG)} MIG devices visible: slot {SLOT} uses', os.environ['CUDA_VISIBLE_DEVICES'])
sup = json.load(open(SUP)) if os.path.exists(SUP) else {}
''')
    SETUP = edit(SETUP, "env = {'python': sys.version.split()[0],", "env = {'slot': SLOT, 'root': ROOT, 'python': sys.version.split()[0],")
    SETUP = edit(SETUP, "'nvidia-smi -L': output('nvidia-smi', '-L').replace('\\n', '; ')[:300], 'CPU cores': os.cpu_count(),",
                 "'nvidia-smi -L': output('nvidia-smi', '-L').replace('\\n', '; ')[:300], 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)'),\n       'TMPDIR': TMP, 'CPU cores': os.cpu_count(),")
    SETUP = edit(SETUP, "print(f'now {clock(time.time())} IST;", "print(f'slot {SLOT}: now {clock(time.time())} IST;")
    MSHA = hashlib.sha256(open(os.path.join(B, 'MANIFEST.json'), 'rb').read()).hexdigest()
    BUNDLE = SLOT_BUNDLE.replace('@@MANIFEST_SHA256@@', MSHA) + BUNDLE[BUNDLE.index('if not os.path.isdir(PKG):'):]
    PREFLIGHT = edit(PREFLIGHT, "if ALREADY:\n    print('the controller is running: preflight skipped')",
                     "if ALREADY or not PREFLIGHT:\n    print('the controller is running: preflight skipped' if ALREADY else 'PREFLIGHT = False: preflight skipped')")
    START = edit(START, "cfg = dict(root=ROOT,", "cfg = dict(slot=SLOT, root=ROOT,")
    MONITOR = edit(MONITOR, '''print(f"{s['now'][11:16]} IST {s['phase']}''', '''print(f"slot {SLOT} {s['now'][11:16]} IST {s['phase']}''')
    FINAL = edit(FINAL, "# Waits for the seal (normally at 07:45 IST)", "# Waits for the seal (normally 15 minutes before the slot ends)")
    FINAL = edit(FINAL, "fin.get('hand_download', []) + ['casmi26_atlas/campaign/campaign.log'])", "fin.get('hand_download', []) + [ROOT_NAME + '/campaign/campaign.log'])")
    other = 'B' if U == 'A' else 'A'
    HEAD = f'''# CASMI26 on the A100, slot {U}: the overnight campaign (22 hours, unattended)

Upload next to this notebook: `{ZIP_NAME}` and `kaggle.json`. Check `SESSION_END_IST` and `SLOT = '{U}'` in the first cell, then **Run All**.

This is slot {U} of two that run at the same time. It works only in `/home/aikosh/{ROOT_NAME}` and uses only its own Kaggle datasets,
so the slot {other} notebook can run beside it, on the same machine or another. The notebook checks the machine, prepares the simulator,
proves it on the GPU and on the CPU, and starts the job controller. The controller runs this slot's jobs on its GPU slice and on
{CORES} CPU cores, saves every job's output to private Kaggle datasets, reads new jobs and cancellations from `{CONTROL.split('/')[1]}`
every 15 minutes, stops all compute 35 minutes before the slot ends, saves for the last time and seals itself 15 minutes before the
end, even if this page or the notebook kernel has gone away. The monitor cell prints a job table every 5 minutes.

If a cell fails, nothing after it has started: copy the text it printed and send it.'''

cells = [dict(cell_type='markdown', metadata={}, source=HEAD.splitlines(True))]
for title, code in (('Session settings', CONFIG), ('Machine', SETUP), ('Kaggle access', KAGGLE), ('Simulator and inputs', BUNDLE),
                    ('GPU and CPU preflight', PREFLIGHT), ('Start the controller', START), ('Monitor', MONITOR), ('Seal and report', FINAL)):
    compile(code, title, 'exec')
    cells.append(dict(cell_type='markdown', metadata={}, source=[f'## {title}']))
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True)))
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5),
          open(os.path.join(REL, NB_NAME), 'w', newline=NL), indent=1)
json.dump(dict(slot=SLOT, notebook=NB_NAME, zip=ZIP_NAME, end_ist=END_IST, root=ROOT_NAME, cores=CORES, control=CONTROL, record=RECORD,
               bundle=BUNDLE_DS, jobs=jobs, ships=ships, manifest_sha256=hashlib.sha256(open(os.path.join(B, 'MANIFEST.json'), 'rb').read()).hexdigest(),
               zip_sha256=hashlib.sha256(open(zpath, 'rb').read()).hexdigest()), open(os.path.join(REL, 'release.json'), 'w', newline='\n'), indent=1)
print(REL, 'bundle', round(os.path.getsize(zpath) / 1e6, 1), 'MB,', len(sha), 'files; slot end', END_IST, 'IST; jobs', jobs, 'ship', ships,
      f'; MANIFEST sha256 {hashlib.sha256(open(os.path.join(B, "MANIFEST.json"), "rb").read()).hexdigest()[:16]}')

if A.upload:
    kenv = dict(os.environ, PYTHONUTF8='1')
    kg = lambda *a: subprocess.run(['py', '-3.14', '-m', 'kaggle', *a], cwd=REL, env=kenv, capture_output=True, text=True)
    meta = os.path.join(B, 'dataset-metadata.json')
    json.dump(dict(title='CASMI26 A100 bundle' + (f' {s.upper()}' if SLOT else ''), id=BUNDLE_DS, licenses=[dict(name='other')]), open(meta, 'w'))
    try:
        r = kg('datasets', 'version', '-p', 'bundle', '-m', A.upload, '--dir-mode', 'zip')
        if r.returncode != 0 and kg('datasets', 'status', BUNDLE_DS).returncode != 0:
            r = kg('datasets', 'create', '-p', 'bundle', '--dir-mode', 'zip')
    finally:
        os.remove(meta)
    print((r.stdout + r.stderr).strip().splitlines()[-1])
    assert r.returncode == 0
    for _ in range(60):
        time.sleep(10)
        if 'ready' in kg('datasets', 'status', BUNDLE_DS).stdout:
            break
    names, token = set(), None
    for _ in range(10):
        out = kg('datasets', 'files', BUNDLE_DS, '--page-size', '200', *(['--page-token', token] if token else [])).stdout
        token = next((l.split('=', 1)[1].strip() for l in out.splitlines() if l.startswith('Next Page Token = ')), None)
        names |= {l.split()[0] for l in out.splitlines() if l.strip() and not l.startswith(('name ', '---', 'Next Page'))}
        if not token:
            break
    missing = sorted(set(sha) - names)
    print(BUNDLE_DS, 'ready;', len(names), 'files listed;', 'every MANIFEST file present' if not missing else f'MISSING {missing[:10]}')
