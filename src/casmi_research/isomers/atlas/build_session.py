"""Provenance: original.

Builds the A100 session delivery: one Run All notebook, one upload zip, and the bundle folder for the Kaggle copy.

    python src/casmi_research/isomers/atlas/build_session.py <release_dir> "<session end, IST: YYYY-MM-DD HH:MM>" <workers> <batch>

<release_dir>/CASMI26-A100-atlas.ipynb   the notebook
<release_dir>/casmi26_a100_bundle.zip    everything the notebook needs (simulator package, wheels, structures, scripts)
<release_dir>/bundle/                    the same tree, for `kaggle datasets create --dir-mode zip`
"""
import hashlib, json, os, shutil, sys, zipfile

REL, END_IST, WORKERS, BATCH = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
S, A = 'src/casmi_research/isomers/atlas/assets/', 'src/casmi_research/isomers/atlas/'
B = os.path.join(REL, 'bundle')
shutil.rmtree(B, ignore_errors=True)
os.makedirs(os.path.join(B, 'rdkit'))

with zipfile.ZipFile('src/casmi_research/isomers/atlas/assets/casmi26-iceberg.zip') as z:
    z.extractall(os.path.join(B, 'pkg'))
for f in os.listdir(os.path.join(B, 'pkg', 'wheels')):
    if f.startswith('rdkit'):
        shutil.move(os.path.join(B, 'pkg', 'wheels', f), os.path.join(B, 'rdkit', f[:-4]))        # .whl.ice -> .whl
shutil.copy('src/casmi_research/isomers/atlas/assets/rdkit-2025.3.6-cp311-cp311-manylinux_2_28_x86_64.whl', os.path.join(B, 'rdkit'))
shutil.copytree(S + 'wheelhouse', os.path.join(B, 'wheelhouse'))
for f in ('bench_np.json', 'bench_enveda.json'):
    shutil.copy(S + 'inputs/' + f, B)
for f in ('atlas_worker.py', 'atlas_bench.py', 'atlas_sync.py', 'atlas_report.py', 'atlas_finish.py'):
    shutil.copy(A + f, B)

import pandas as pd
st = pd.read_parquet(S + 'inputs/structures.parquet')
st.to_csv(os.path.join(B, 'structures.csv'), index=False, lineterminator='\n')
pre = st[st.tier == 1].head(16).assign(order=range(16))
pre.to_csv(os.path.join(B, 'preflight.csv'), index=False, lineterminator='\n')

sha = {}
for root, _, files in os.walk(B):
    for f in sorted(files):
        p = os.path.join(root, f)
        sha[os.path.relpath(p, B).replace(os.sep, '/')] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump(dict(structures=len(st), tier0=int((st.tier == 0).sum()), shard_size=500, sha256=sha), open(os.path.join(B, 'MANIFEST.json'), 'w'), indent=1)
zpath = os.path.join(REL, 'casmi26_a100_bundle.zip')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for rel in ['MANIFEST.json'] + sorted(sha):
        z.write(os.path.join(B, rel), rel)

CONFIG = f'''SESSION_END_IST = '{END_IST}'     # when the A100 slot ends, India time; compute stops SAVE_MARGIN_MINUTES earlier
WORKERS, BATCH = {WORKERS}, {BATCH}                   # worker processes sharing the GPU slice, and their batch size
STATE_DATASET = 'your-username/casmi26-iceberg-atlas'    # finished shards are saved here and restored from here
BUNDLE_DATASET = 'your-username/casmi26-a100-bundle'     # used only when casmi26_a100_bundle.zip was not uploaded
SYNC_MINUTES, SAVE_MARGIN_MINUTES = 20, 35
GPU_BUDGET_GIB = None                    # None on the A100 (use the whole slice); a number rehearses a smaller GPU elsewhere'''

SETUP = '''import calendar, glob, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, zipfile
import torch

HOME0 = os.getcwd()
ROOT = os.path.join(HOME0, 'casmi26_atlas')
OUT, SITE, KHOME, B, PKG = (os.path.join(ROOT, d) for d in ('out', 'site', 'kaggle_home', 'bundle', 'pkg'))
for d in (OUT, KHOME):
    os.makedirs(d, exist_ok=True)
END = calendar.timegm(time.strptime(SESSION_END_IST, '%Y-%m-%d %H:%M')) - 5.5 * 3600
STOP = END - SAVE_MARGIN_MINUTES * 60
RUN = os.path.join(OUT, 'run.json')
run = json.load(open(RUN)) if os.path.exists(RUN) else {}


def alive(pid):
    try:                                             # a finished child that nobody waited for still exists, as a zombie
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return False


def clock(t):
    return time.strftime('%H:%M', time.gmtime(t + 5.5 * 3600))


def output(*cmd):
    r = subprocess.run(list(cmd), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


ALREADY = any(alive(p) for p in run.get('workers', []))
SESSION_START = run['session_start'] if ALREADY else time.time()
assert END - time.time() < 26 * 3600, 'SESSION_END_IST is more than 26 hours away: check the date'
assert ALREADY or STOP - time.time() > 20 * 60, 'less than 20 minutes of compute before the save margin: check SESSION_END_IST'
gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
mem = [l for l in open('/proc/meminfo') if l.startswith('MemTotal')]
env = {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda available': torch.cuda.is_available(),
       'GPU': gpu.name if gpu else 'none', 'GPU memory (GiB)': round(gpu.total_memory / 2 ** 30, 2) if gpu else 0,
       'nvidia-smi -L': output('nvidia-smi', '-L').replace('\\n', '; ')[:300], 'CPU cores': os.cpu_count(),
       'RAM (GiB)': round(int(mem[0].split()[1]) / 2 ** 20) if mem else '?', 'disk free (GiB)': round(shutil.disk_usage(ROOT).free / 2 ** 30)}
json.dump(env, open(os.path.join(OUT, 'env.json'), 'w'), indent=1)
for k, v in env.items():
    print(f'{k:18} {v}')
print(f'now {clock(time.time())} IST; compute stops {clock(STOP)} IST; slot ends {clock(END)} IST;', 'workers already running' if ALREADY else 'fresh start')
assert torch.cuda.is_available(), 'no GPU visible to torch'
MEMFRAC = round(0.92 * min(GPU_BUDGET_GIB or env['GPU memory (GiB)'], env['GPU memory (GiB)']) / env['GPU memory (GiB)'] / WORKERS, 4)
'''

KAGGLE = '''KENV = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
KENV.update(HOME=KHOME, KAGGLE_CONFIG_DIR=os.path.join(KHOME, '.kaggle'), PYTHONUTF8='1')


def kg(*args, timeout=1800):
    r = subprocess.run([sys.executable, '-m', 'kaggle', *args], env=KENV, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)[-800:]


KAGGLE_OK = False
if os.path.exists(os.path.join(HOME0, 'kaggle.json')):
    os.makedirs(KENV['KAGGLE_CONFIG_DIR'], exist_ok=True)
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
else:
    print('kaggle.json is not next to this notebook: running offline. Results must then be downloaded by hand at the end.')
'''

BUNDLE = '''BZIP = os.path.join(HOME0, 'casmi26_a100_bundle.zip')
if not os.path.isdir(B):
    if os.path.exists(BZIP):
        zipfile.ZipFile(BZIP).extractall(B)
    else:
        assert KAGGLE_OK, 'upload casmi26_a100_bundle.zip next to this notebook (or kaggle.json, so that it can be downloaded)'
        rc, text = kg('datasets', 'download', BUNDLE_DATASET, '-p', B, '--unzip')
        assert rc == 0, text
manifest = json.load(open(os.path.join(B, 'MANIFEST.json')))
bad = [f for f, h in manifest['sha256'].items()
       if not os.path.exists(os.path.join(B, f)) or hashlib.sha256(open(os.path.join(B, f), 'rb').read()).hexdigest() != h]
assert not bad, f'bundle files missing or changed: {bad[:5]}'
print('bundle verified:', len(manifest['sha256']), 'files;', manifest['structures'], 'structures')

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

PREFLIGHT = '''if ALREADY:
    print('workers are running: preflight skipped')
else:
    pre = os.path.join(ROOT, 'preflight')
    shutil.rmtree(pre, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(B, 'atlas_worker.py'), '--pkg', PKG, '--structures', os.path.join(B, 'preflight.csv'), '--out', pre,
                        '--site', SITE, '--device', 'cuda', '--shard-size', '16', '--bs', '16', '--memfrac', str(MEMFRAC)], env=WENV, capture_output=True, text=True, timeout=900)
    log = os.path.join(pre, 'progress_w0.jsonl')
    rec = json.loads(open(log).readline()) if os.path.exists(log) else None
    if not rec or rec['with_spectra'] < 12:
        print(r.stdout[-1500:], r.stderr[-3000:])
        raise RuntimeError('GPU preflight failed: send the lines above; nothing else was started')
    print(f"GPU preflight passed on {rec['gpu']}: {rec['with_spectra']}/16 structures, {rec['predictions']} spectra in {rec['seconds']} s, peak {rec['gpu_mem_gb']} GiB at batch 16 under the worker cap of {MEMFRAC * env['GPU memory (GiB)']:.2f} GiB")
'''

RESTORE = '''if KAGGLE_OK and not ALREADY:
    r = subprocess.run([sys.executable, os.path.join(B, 'atlas_sync.py'), 'restore', '--out', OUT, '--dataset', STATE_DATASET, '--home', KHOME],
                       capture_output=True, text=True)
    print(r.stdout[-600:], r.stderr[-600:])
os.makedirs(os.path.join(OUT, 'shards'), exist_ok=True)
print(len(glob.glob(os.path.join(OUT, 'shards', 's*.npz'))), 'shards present before this session; they are not recomputed')
'''

LAUNCH = '''if ALREADY:
    print('workers are running: nothing new was started')
else:
    quiet = dict(stdin=subprocess.DEVNULL, start_new_session=True)
    gpu_log = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,memory.total', '--format=csv,nounits', '-l', '30',
                                '-f', os.path.join(OUT, 'gpu_log.csv')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **quiet)
    workers = []
    for k in range(WORKERS):
        cmd = [sys.executable, os.path.join(B, 'atlas_worker.py'), '--pkg', PKG, '--structures', os.path.join(B, 'structures.csv'), '--out', OUT,
               '--site', SITE, '--device', 'cuda', '--worker', str(k), '--workers', str(WORKERS), '--bs', str(BATCH),
               '--memfrac', str(MEMFRAC), '--stop-at', str(STOP)]
        workers.append(subprocess.Popen(cmd, env=WENV, stdout=open(os.path.join(OUT, f'worker{k}.log'), 'a'), stderr=subprocess.STDOUT, **quiet).pid)
    time.sleep(90)
    dead = [k for k, p in enumerate(workers) if not alive(p)]
    if dead:
        for p in workers + [gpu_log.pid]:
            try:
                os.killpg(p, signal.SIGTERM)
            except OSError:
                pass
        for k in dead:
            print(f'--- worker {k}:', open(os.path.join(OUT, f'worker{k}.log')).read()[-2000:])
        raise RuntimeError('workers stopped right after starting: send the lines above; nothing is running')
    saver = None
    if KAGGLE_OK:
        cmd = [sys.executable, os.path.join(B, 'atlas_sync.py'), 'push', '--out', OUT, '--dataset', STATE_DATASET, '--home', KHOME,
               '--every', str(SYNC_MINUTES * 60), '--until', str(STOP)]
        saver = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, 'saver.log'), 'a'), stderr=subprocess.STDOUT, **quiet).pid
    run = dict(session_start=SESSION_START, stop=STOP, end=END, workers=workers, saver=saver, gpu_log=gpu_log.pid, batch=BATCH)
    json.dump(run, open(RUN, 'w'))
    for f in ('STOP', 'finish.json', 'finish.lock'):
        if os.path.exists(os.path.join(OUT, f)):
            os.remove(os.path.join(OUT, f))
    cmd = [sys.executable, os.path.join(B, 'atlas_finish.py'), '--root', ROOT, '--dataset', STATE_DATASET, '--at', str(STOP + 120)] + (['--kaggle'] if KAGGLE_OK else [])
    run['finisher'] = subprocess.Popen(cmd, stdout=open(os.path.join(OUT, 'finish.log'), 'a'), stderr=subprocess.STDOUT, **quiet).pid
    json.dump(run, open(RUN, 'w'))
    print(f'{WORKERS} workers running after 90 s, batch {BATCH}, each capped at {MEMFRAC * env["GPU memory (GiB)"]:.2f} GiB;', 'saving to Kaggle every ' + str(SYNC_MINUTES) + ' min' if saver else 'NO Kaggle saving')
'''

MONITOR = '''def status():
    rows = [json.loads(l) for f in glob.glob(os.path.join(OUT, 'progress_w*.jsonl')) for l in open(f) if l.strip()]
    now = [x for x in rows if x['t'] >= run['session_start']]
    recent = [x for x in now if x['t'] >= time.time() - 600]
    saves = [json.loads(l) for l in open(os.path.join(OUT, 'sync.jsonl'))] if os.path.exists(os.path.join(OUT, 'sync.jsonl')) else []
    good = [s for s in saves if s['ok']]
    n_alive = sum(alive(p) for p in run['workers'])
    print(f"{clock(time.time())} | shards {len(glob.glob(os.path.join(OUT, 'shards', 's*.npz')))} | this session {sum(x['structures'] for x in now)} structures, "
          f"{sum(x['predictions'] for x in now)} spectra | last 10 min {sum(x['predictions'] for x in recent) / 600:.1f}/s | workers alive {n_alive}/{len(run['workers'])} | "
          f"saved {good[-1]['shards'] if good else 0} shards at {clock(good[-1]['t']) if good else '--:--'} ({len(saves) - len(good)} failed) | "
          f"compute stops in {max(0, (run['stop'] - time.time()) / 60):.0f} min", flush=True)
    return n_alive


# Runs until the compute stop time. Interrupting this cell does not stop the workers.
while status() and time.time() < run['stop']:
    time.sleep(300)
for k in range(len(run['workers'])):
    print(f'--- worker {k}:', open(os.path.join(OUT, f'worker{k}.log')).read()[-500:])
'''

FINAL = '''# The session closes itself two minutes after the compute stop time, with or without this notebook. Run before that
# time, this cell closes it now.
done = os.path.join(OUT, 'finish.json')
run = json.load(open(RUN))
if not os.path.exists(done) and time.time() < run['stop']:
    if alive(run['finisher']):
        os.killpg(run['finisher'], signal.SIGTERM)
    subprocess.run([sys.executable, os.path.join(B, 'atlas_finish.py'), '--root', ROOT, '--dataset', STATE_DATASET] + (['--kaggle'] if KAGGLE_OK else []))
while not os.path.exists(done) and time.time() < run['end'] - 240:
    time.sleep(10)
if not os.path.exists(done):
    subprocess.run([sys.executable, os.path.join(B, 'atlas_finish.py'), '--root', ROOT, '--dataset', STATE_DATASET] + (['--kaggle'] if KAGGLE_OK else []))
fin = json.load(open(done)) if os.path.exists(done) else {}
report = os.path.join(OUT, 'SESSION_REPORT.md')
print(open(report).read() if os.path.exists(report) else open(os.path.join(OUT, 'finish.log')).read()[-3000:])
print(f"{clock(time.time())} IST; slot ends {clock(run['end'])} IST; results zip {fin.get('results_mb', '?')} MB next to this notebook")
print('Saved to Kaggle and read back: nothing more is needed.' if fin.get('saved') else
      'NOT saved to Kaggle: download casmi26_atlas_results.zip and SESSION_REPORT.md from the file browser NOW, before the slot ends.')
'''

HEAD = '''# CASMI26 on the A100: simulated spectra for the candidate pool

Upload next to this notebook: `casmi26_a100_bundle.zip` and `kaggle.json`. Check `SESSION_END_IST` in the first cell, then **Run All**.

The notebook checks the machine, prepares the simulator, proves it on the GPU with 16 structures, restores the shards of earlier
sessions from the private Kaggle dataset, and starts the workers. Finished shards are saved to that dataset every 20 minutes.
The monitor cell prints one line every 5 minutes until compute stops, 35 minutes before the slot ends. The session then closes
itself, even if this page has been closed: the spectra are benchmarked, `SESSION_REPORT.md` is written, everything is saved
once more and `casmi26_atlas_results.zip` is built. The last cell shows the report.

If a cell fails, nothing after it has started: copy the text it printed and send it. To stop early, interrupt the monitor cell
and run the last cell.'''

cells = [dict(cell_type='markdown', metadata={}, source=HEAD.splitlines(True))]
for title, code in (('Session settings', CONFIG), ('Machine', SETUP), ('Kaggle access', KAGGLE), ('Simulator and inputs', BUNDLE),
                    ('GPU preflight', PREFLIGHT), ('Shards of earlier sessions', RESTORE), ('Start', LAUNCH), ('Monitor', MONITOR),
                    ('Benchmark, report and final save', FINAL)):
    compile(code, title, 'exec')
    cells.append(dict(cell_type='markdown', metadata={}, source=[f'## {title}']))
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=code.splitlines(True)))
json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5),
          open(os.path.join(REL, 'CASMI26-A100-atlas.ipynb'), 'w'), indent=1)
print(REL, 'bundle', round(os.path.getsize(zpath) / 1e6, 1), 'MB,', len(sha), 'files; session end', END_IST, 'IST; workers', WORKERS, 'batch', BATCH)
