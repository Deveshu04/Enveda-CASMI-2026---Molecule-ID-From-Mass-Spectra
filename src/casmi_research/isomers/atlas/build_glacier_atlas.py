"""Provenance: original.

Kaggle kernels for the stock-GLACIER pool atlas (src/casmi_research/isomers/atlas/glacier_worker.py on a T4 x2).

    python src/casmi_research/isomers/atlas/build_glacier_atlas.py test <kernel_dir> [--slug casmi26-glatlas-test]
    python src/casmi_research/isomers/atlas/build_glacier_atlas.py atlas <kernel_dir> --slug casmi26-glatlas-p1 --minutes 140
        [--after your-username/casmi26-glatlas-p1 ...] [--bs 32] [--loaders 1]
    python src/casmi_research/isomers/atlas/build_glacier_atlas.py pack <kernel_dir> --parts your-username/casmi26-glatlas-p1,... [--upload]

test: (1) spectra of 300 pool structures from glacier_worker against gl_runner.Predictor (the notebook's code path) at batch 3
      and 32; (2) the notebook's gl score (gl_runner.py run as the notebook runs it) against run.py's score_shard on four
      pcisomer molecules; (3) speed of 5,000 pool structures (every 142nd) under several worker settings, peak GPU memory from
      nvidia-smi. Writes test_summary.json.
atlas: both T4s, shards of 2,000 pool structures in order, claimed by the two workers, with fragment formulas, until --minutes;
      shards present in the outputs of the --after kernels are skipped. Output /kaggle/working/atlas/{shards,progress_w*.jsonl}.
pack:  CPU kernel attaching the part kernels: shards -> parquet files of 40 shards, structures.parquet, manifest.json, README.md
      in /kaggle/working/dataset; with --upload (internet on, the kernel's own token) it creates or versions
      your-username/casmi26-glacier-np-atlas from there and reads it back.
Push GPU kernels with:
    kaggle kernels push -p <kernel_dir> --accelerator NvidiaTeslaT4
"""
import argparse, base64, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
JOB = os.path.join(REPO, 'src', 'casmi_research', 'campaigns', 'slots', 'b', 'jobs', 'gl-pcisomer')
IMAGE = json.load(open(os.path.join(REPO, 'ref', 'c6', 'kernel-metadata.json')))['docker_image']
ATLAS_DATASET = 'your-username/casmi26-glacier-np-atlas'

COMMON = r'''import base64, glob, json, os, shutil, subprocess, sys, threading, time
P = json.loads(base64.b64decode('@@P@@'))
W, CODE, SITE = '/kaggle/working', '/tmp/glcode', '/tmp/gl_site'
os.makedirs(CODE, exist_ok=True)
for name, b64 in P['code'].items():
    open(os.path.join(CODE, name), 'wb').write(base64.b64decode(b64))
T0 = time.time()
SUMMARY = dict(mode=P['mode'], built_ist=P['built_ist'])


def say(*a):
    print(time.strftime('%H:%M:%S'), f'[{(time.time() - T0) / 60:5.1f} min]', *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True), key=len)
    assert hits, f'{pattern} not under /kaggle/input'
    return hits[0]


def save():
    json.dump(SUMMARY, open(os.path.join(W, P['mode'] + '_summary.json'), 'w'), indent=1, default=str)


GPU = dict(peak={}, run={})


def poll():
    with open(os.path.join(W, 'gpu_poll.csv'), 'a') as f:
        while True:
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=30).stdout
                for line in out.strip().splitlines():
                    i, m, u = (float(x) for x in line.split(','))
                    GPU['peak'][int(i)] = max(GPU['peak'].get(int(i), 0), m)
                    GPU['run'][int(i)] = max(GPU['run'].get(int(i), 0), m)
                    f.write(f'{time.time() - T0:.0f},{int(i)},{m:.0f},{u:.0f}\n')
                f.flush()
            except Exception:
                pass
            time.sleep(2)


GLPKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
WHEELS = os.path.dirname(find('casmi26-iceberg/**/wheels/rdkit-*.whl.ice'))
POOL = find('casmi26-glacier-atlas-inputs/**/pool_meta.parquet')
r = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); import gl_runner as G; G.install_site(sys.argv[2], sys.argv[3], G.Log())',
                    GLPKG, WHEELS, SITE], capture_output=True, text=True)
say('site', r.returncode, r.stderr[-400:])
assert r.returncode == 0
IDLE = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
SUMMARY.update(glpkg=GLPKG, wheels=WHEELS, pool=POOL, cpus=os.cpu_count(), gpus_idle=IDLE)
say('glpkg', GLPKG, '| wheels', WHEELS, '| cpus', os.cpu_count(), '|', IDLE.replace('\n', ' ; '))
threading.Thread(target=poll, daemon=True).start()


def workers(out, structures, devices, bs, loaders, shard, stop_at=0.0, extra=(), skip=()):
    """One glacier_worker per device sharing the shards by claim; returns wall seconds and the progress records."""
    os.makedirs(out, exist_ok=True)
    GPU['run'] = {}
    t = time.time()
    procs = []
    for k, dev in enumerate(devices):
        cmd = [sys.executable, os.path.join(CODE, 'glacier_worker.py'), '--glpkg', GLPKG, '--site', SITE, '--structures', structures, '--out', out,
               '--device', dev, '--claim', '--worker', str(k), '--bs', str(bs), '--loaders', str(loaders), '--shard-size', str(shard), '--formulas',
               '--threads', '1'] + list(extra)
        if stop_at:
            cmd += ['--stop-at', str(stop_at)]
        for d in skip:
            cmd += ['--skip-dir', d]
        procs.append(subprocess.Popen(cmd, stdout=open(os.path.join(out, f'worker{k}.log'), 'w'), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    wall = time.time() - t
    prog = [json.loads(l) for f in sorted(glob.glob(os.path.join(out, 'progress_w*.jsonl'))) for l in open(f) if l.strip()]
    return wall, prog, codes, dict(GPU['run'])
'''

TEST = r'''
import numpy as np, pandas as pd
pool = pd.read_parquet(POOL)
sub300 = pool.iloc[np.linspace(0, len(pool) - 1, 300).astype(int)].reset_index(drop=True)
sub300.to_parquet('/tmp/sub300.parquet')
r = subprocess.run([sys.executable, os.path.join(CODE, 'check_spectra.py'), GLPKG, SITE, '/tmp/sub300.parquet', '/tmp/chk'], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
SUMMARY['check_spectra'] = json.load(open('/tmp/chk/check_spectra.json')) if os.path.exists('/tmp/chk/check_spectra.json') else r.stderr[-1500:]
save()
PCI = os.path.dirname(find('casmi26-pcisomer-inputs/**/structures.csv'))
r = subprocess.run([sys.executable, os.path.join(CODE, 'check_scores.py'), GLPKG, SITE, PCI, '/tmp/chs'], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
SUMMARY['check_scores'] = json.load(open('/tmp/chs/check_scores.json')) if os.path.exists('/tmp/chs/check_scores.json') else r.stderr[-1500:]
save()
sub = pool.iloc[::142].iloc[:5000].reset_index(drop=True)
sub.to_parquet('/tmp/sub5000.parquet')
SUMMARY['speed_structures'] = dict(n=len(sub), mean_heavy=float(sub.n_heavy.mean()), pool_mean_heavy=float(pool.n_heavy.mean()))
SUMMARY['speed'] = {}
for name, devs, bs, ld in P['configs']:
    wall, prog, codes, peak = workers(os.path.join(W, 'speed', name), '/tmp/sub5000.parquet', devs, bs, ld, 500)
    n = sum(x['predictions'] for x in prog)
    rec = dict(devices=devs, bs=bs, loaders=ld, exit=codes, wall_s=round(wall, 1), predictions=n, pred_per_s=round(n / wall, 1),
               shards=len(prog), gpu_s=round(sum(x['gpu_seconds'] for x in prog), 1), wait_s=round(sum(x['loader_wait_seconds'] for x in prog), 1),
               post_s=round(sum(x['post_seconds'] for x in prog), 1), torch_peak_alloc_gb=max([x['gpu_mem_gb'] for x in prog] or [0]),
               torch_peak_reserved_gb=max([x['gpu_reserved_gb'] for x in prog] or [0]), nvidia_smi_peak_mib=peak,
               formula_mismatch=sum(x['formula_mismatch'] for x in prog), rejected=sum(x['rejected'] for x in prog),
               peaks_per_spectrum=round(sum(x['peaks'] for x in prog) / max(n, 1), 1))
    SUMMARY['speed'][name] = rec
    say(name, json.dumps(rec))
    save()
SUMMARY['gpu_peak_mib_all'] = GPU['peak']
SUMMARY['minutes'] = round((time.time() - T0) / 60, 1)
save()
say('done')
'''

ATLAS = r'''
stop_at = T0 + 60 * P['minutes'] - 240
skip = sorted({d for d in glob.glob('/kaggle/input/**/atlas/shards', recursive=True)})
say('skip dirs', skip, [len(glob.glob(os.path.join(d, 's*.npz'))) for d in skip])
SUMMARY.update(minutes_budget=P['minutes'], skip_dirs=skip, bs=P['bs'], loaders=P['loaders'])
save()
wall, prog, codes, peak = workers(os.path.join(W, 'atlas'), POOL, ['cuda:0', 'cuda:1'], P['bs'], P['loaders'], 2000, stop_at, skip=skip)
n = sum(x['predictions'] for x in prog)
SUMMARY.update(exit=codes, wall_s=round(wall, 1), shards=len(prog), predictions=n, pred_per_s=round(n / max(wall, 1e-9), 1),
               structures=sum(x['structures'] for x in prog), rejected=sum(x['rejected'] for x in prog),
               formula_mismatch=sum(x['formula_mismatch'] for x in prog), torch_peak_alloc_gb=max([x['gpu_mem_gb'] for x in prog] or [0]),
               nvidia_smi_peak_mib=GPU['peak'], minutes=round((time.time() - T0) / 60, 1))
done = sorted(set(os.listdir(os.path.join(W, 'atlas', 'shards'))) | {f for d in skip for f in os.listdir(d)})
SUMMARY['shards_done_total'] = len([f for f in done if f.endswith('.npz')])
save()
say(json.dumps({k: v for k, v in SUMMARY.items() if k not in ('skip_dirs',)}, default=str))
'''

CHECK_SPECTRA = r'''import json, os, sys, time
import numpy as np, pandas as pd
GLPKG, SITE, STRUCT, OUT = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glacier_worker as W
G, log, rdv = W.runner(GLPKG, SITE)
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
model = G.load_model(GLPKG, 'cuda:0', log)
st = pd.read_parquet(STRUCT)
res = dict(rdkit=rdv, torch=torch.__version__)
for bs in (3, 32):
    out = os.path.join(OUT, f'bs{bs}')
    W.main(['--glpkg', GLPKG, '--site', SITE, '--structures', STRUCT, '--out', out, '--device', 'cuda:0', '--loaders', '1', '--bs', str(bs),
            '--shard-size', str(len(st)), '--formulas'])
    pred = G.Predictor(model, 'cuda:0', bs, log)
    jobs = {(s, '[M+H]+', 'QTOF', ce) for s in st.smiles if G.smiles_ok(s)[0] for ce in W.CES}
    t = time.time()
    pred.predict(jobs, float('inf'))
    z = np.load(os.path.join(out, 'shards', 's00000.npz'))
    cnt = z['cnt'].astype(np.int64)
    end = np.cumsum(cnt.ravel()).reshape(cnt.shape)
    start = end - cnt
    same = diffset = missing = 0
    dit, dmz = [], 0.0
    for i, s in enumerate(st.smiles):
        for c, ce in enumerate(W.CES):
            p = pred.cache.get((s, '[M+H]+', 'QTOF', ce))
            if p is None or cnt[i, c] == 0:
                missing += int((p is None) != (cnt[i, c] == 0))
                continue
            mz, it = z['mz'][start[i, c]:end[i, c]].astype(np.float64), z['it'][start[i, c]:end[i, c]].astype(np.float64)
            if len(mz) != len(p[0]) or np.abs(mz - p[0]).max() > 1e-6:
                diffset += 1
                continue
            same += 1
            dmz = max(dmz, float(np.abs(mz - p[0]).max()))
            dit.append(float(np.abs(it - p[1]).max()))
    res[f'bs{bs}'] = dict(spectra_same_peaks=same, spectra_other_peaks=diffset, presence_mismatch=missing, max_dmz=dmz,
                          max_dit=max(dit or [0]), median_dit=float(np.median(dit or [0])), exact=int(sum(x == 0 for x in dit)),
                          runner_pred_per_s=round(pred.n_pred / max(time.time() - t, 1e-9), 1))
    print(bs, res[f'bs{bs}'], flush=True)
json.dump(res, open(os.path.join(OUT, 'check_spectra.json'), 'w'), indent=1)
'''

CHECK_SCORES = r'''import json, os, subprocess, sys
import numpy as np, pandas as pd
GLPKG, SITE, PCI, OUT = sys.argv[1:5]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, GLPKG)
import gl_runner as G
import run as R
os.makedirs(OUT, exist_ok=True)
mols, bad = R.load_bench(PCI, G)
raw = {}
for f in ('bench_pc_enveda.json', 'bench_pc_np.json'):
    for m in json.load(open(os.path.join(PCI, f)))['molecules']:
        raw[m['mid']] = m
st = pd.read_csv(os.path.join(PCI, 'structures.csv'))
smi = dict(zip(st.pid, st.smiles))
pick = []
for grp in ('enveda', 'np'):
    c = [m for m in mols if m['group'] == grp and 30 <= len(m['window']) and len(m['q']) >= 2]
    c.sort(key=lambda m: (-any(len(raw[m['mid']]['spectra'][k]['ce']) > 1 for k in range(len(raw[m['mid']]['spectra']))), len(m['window'])))
    pick += c[:2]
for m in pick:
    w = [p for p in m['window'] if p != m['truth']][:119] + [m['truth']]
    m['window'] = w
items = []
for m in pick:
    sp = [dict(mz=s['mz'], it=s['it'], prec=s['prec'], adduct='[M+H]+', mode='positive', instrument='timsTOF', ce_ev=[float(x) for x in s['ce']],
               ce_orig=','.join(str(int(x)) for x in s['ce']), ce_units='eV') for s in raw[m['mid']]['spectra']]
    items.append(dict(mid=m['mid'], cands=[smi[p] for p in m['window']], spectra=sp))
json.dump(items, open(os.path.join(OUT, 'in.json'), 'w'))
r = subprocess.run([sys.executable, os.path.join(GLPKG, 'gl_runner.py'), GLPKG, os.path.join(OUT, 'in.json'), os.path.join(OUT, 'out.json'), '--device', 'cuda',
                    '--budget', '1500', '--site', SITE, '--any-rdkit'], capture_output=True, text=True)
nb = json.load(open(os.path.join(OUT, 'out.json')))
meta = json.load(open(os.path.join(OUT, 'out.json.meta.json')))
pids = sorted({p for m in pick for p in m['window']})
sub = st[st.pid.isin(pids)].reset_index(drop=True)
sub.to_csv(os.path.join(OUT, 'sub.csv'), index=False)
import glacier_worker as W
W.main(['--glpkg', GLPKG, '--site', SITE, '--structures', os.path.join(OUT, 'sub.csv'), '--out', os.path.join(OUT, 'w'), '--device', 'cuda:0',
        '--loaders', '1', '--bs', '32', '--shard-size', str(len(sub))])
members = {}
for i, m in enumerate(pick):
    for p in m['window']:
        members.setdefault(p, []).append(i)
rows = R.score_shard(os.path.join(OUT, 'w', 'shards', 's00000.npz'), members, pick, G)
mine = {(mid, smi[p]): (gl, glm) for mid, p, gl, glm, n in rows}
res = dict(runner_status=meta.get('status'), runner_pred_per_s=meta.get('pred_per_s'), molecules=[])
for m in pick:
    a = np.array([np.nan if nb[m['mid']].get(smi[p]) is None else nb[m['mid']][smi[p]] for p in m['window']], float)
    b = np.array([mine[(m['mid'], smi[p])][0] for p in m['window']], float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[ok] - b[ok])
    ra, rb = pd.Series(a).rank(ascending=False), pd.Series(b).rank(ascending=False)
    t = len(m['window']) - 1
    res['molecules'].append(dict(mid=m['mid'], group=m['group'], isomers=len(m['window']), spectra=len(m['q']),
                                 ce=[raw[m['mid']]['spectra'][k]['ce'] for k in range(len(raw[m['mid']]['spectra']))],
                                 both_scored=int(ok.sum()), only_notebook=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                                 only_atlas=int((~np.isfinite(a) & np.isfinite(b)).sum()), max_abs_diff=float(d.max()) if len(d) else None,
                                 mean_abs_diff=float(d.mean()) if len(d) else None, exact=int((d == 0).sum()),
                                 spearman=float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method='spearman')) if ok.sum() > 2 else None,
                                 truth_rank_notebook=float(ra[t]), truth_rank_atlas=float(rb[t]),
                                 top1_same=bool(np.nanargmax(np.where(np.isfinite(a), a, -1)) == np.nanargmax(np.where(np.isfinite(b), b, -1)))))
    print(res['molecules'][-1], flush=True)
json.dump(res, open(os.path.join(OUT, 'check_scores.json'), 'w'), indent=1)
'''

PACK = r'''import base64, glob, json, os, shutil, subprocess, sys, time
P = json.loads(base64.b64decode('@@P@@'))
W = '/kaggle/working'
D = os.path.join(W, 'dataset')
open('/tmp/atlas_pack.py', 'wb').write(base64.b64decode(P['code']))
sys.path.insert(0, '/tmp')
import atlas_pack as A
T0 = time.time()


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


pool = sorted(glob.glob('/kaggle/input/**/casmi26-glacier-atlas-inputs/**/pool_meta.parquet', recursive=True), key=len)[0]
sources = sorted({os.path.dirname(d) for d in glob.glob('/kaggle/input/**/atlas/shards', recursive=True)})
prog = [json.loads(l) for d in sources for f in glob.glob(os.path.join(d, 'progress_w*.jsonl')) for l in open(f) if l.strip()]
extra = dict(parts=P['parts'], predictions_per_s_per_worker=round(sum(x['predictions'] for x in prog) / max(sum(x['seconds'] for x in prog), 1e-9), 1),
             formula_mismatch=sum(x.get('formula_mismatch', 0) for x in prog))
man, written = A.pack(pool, D, sources, readme=P['readme'], extra=extra, log=say)
say(json.dumps({k: v for k, v in man.items() if k != 'files'})[:1500])
if P['upload']:
    KH = '/tmp/khome'
    env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_') or k in ('KAGGLE_API_V1_TOKEN', 'KAGGLE_KERNEL_RUN_TYPE', 'KAGGLE_DATA_PROXY_URL')}
    env.update(HOME=KH, KAGGLE_CONFIG_DIR=os.path.join(KH, '.kaggle'), PYTHONUTF8='1')
    os.makedirs(env['KAGGLE_CONFIG_DIR'], exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--upgrade', '--disable-pip-version-check', '--no-cache-dir', 'kaggle==2.2.5', 'kagglesdk'],
                   env=env, capture_output=True, text=True)

    def kg(*a, timeout=7200):
        r = subprocess.run([sys.executable, '-m', 'kaggle', *a], env=env, capture_output=True, text=True, timeout=timeout, cwd=W)
        return r.returncode, (r.stdout + r.stderr)[-1500:]

    json.dump(dict(title='CASMI26 GLACIER NP atlas', id=P['dataset'], licenses=[dict(name='other')]), open(os.path.join(D, 'dataset-metadata.json'), 'w'))
    rc, text = kg('datasets', 'status', P['dataset'], timeout=300)
    say('status', rc, text[-200:])
    rc, text = kg('datasets', 'version', '-p', 'dataset', '-m', f'{man["shards"]} shards, {man["spectra"]} spectra') if rc == 0 else kg('datasets', 'create', '-p', 'dataset')
    say('upload', rc, text[-600:])
    state = ''
    for _ in range(80):
        time.sleep(30)
        state = kg('datasets', 'status', P['dataset'], timeout=300)[1].strip().splitlines()[-1:]
        state = state[0] if state else ''
        if 'ready' in state:
            break
    rc2, listing = kg('datasets', 'files', P['dataset'], '--page-size', '200', timeout=300)
    os.makedirs('/tmp/rb', exist_ok=True)
    kg('datasets', 'download', P['dataset'], '-f', 'manifest.json', '-p', '/tmp/rb', timeout=600)
    for f in glob.glob('/tmp/rb/*.zip'):
        shutil.unpack_archive(f, '/tmp/rb')
    rb = json.load(open('/tmp/rb/manifest.json')).get('created_utc') == man['created_utc'] if os.path.exists('/tmp/rb/manifest.json') else None
    up = dict(rc=rc, state=state, listing=listing[-1500:], readback_manifest_matches=rb)
    json.dump(up, open(os.path.join(W, 'upload.json'), 'w'), indent=1)
    say('upload result', json.dumps(up)[:1500])
say('done', round((time.time() - T0) / 60, 1), 'min')
'''


def b64(path):
    return base64.b64encode(open(path, 'rb').read()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['test', 'atlas', 'pack']); ap.add_argument('kernel_dir')
    ap.add_argument('--slug'); ap.add_argument('--minutes', type=float, default=140)
    ap.add_argument('--after', action='append', default=[]); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--loaders', type=int, default=1)
    ap.add_argument('--parts', default=''); ap.add_argument('--upload', action='store_true')
    a = ap.parse_args()
    built = time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 19800))
    slug = a.slug or {'test': 'casmi26-glatlas-test', 'atlas': 'casmi26-glatlas-p1', 'pack': 'casmi26-glatlas-pack'}[a.mode]
    gpu = a.mode != 'pack'
    if a.mode == 'pack':
        parts = [p for p in a.parts.split(',') if p]
        readme = open(os.path.join(HERE, 'GLACIER-ATLAS.md'), encoding='utf8').read()
        P = dict(parts=parts, upload=a.upload, dataset=ATLAS_DATASET, readme=readme, code=b64(os.path.join(HERE, 'atlas_pack.py')))
        src = PACK.replace('@@P@@', base64.b64encode(json.dumps(P).encode()).decode())
        datasets, kernels = ['your-username/casmi26-glacier-atlas-inputs'], parts
    else:
        code = {'glacier_worker.py': b64(os.path.join(HERE, 'glacier_worker.py'))}
        if a.mode == 'test':
            code.update({'run.py': b64(os.path.join(JOB, 'run.py')), 'check_spectra.py': base64.b64encode(CHECK_SPECTRA.encode()).decode(),
                         'check_scores.py': base64.b64encode(CHECK_SCORES.encode()).decode()})
        configs = [['2w-bs32-l1', ['cuda:0', 'cuda:1'], 32, 1], ['2w-bs32-l2', ['cuda:0', 'cuda:1'], 32, 2], ['2w-bs64-l2', ['cuda:0', 'cuda:1'], 64, 2],
                   ['1w-bs32-l3', ['cuda:0'], 32, 3]]
        P = dict(mode=a.mode, built_ist=built, code=code, configs=configs, minutes=a.minutes, bs=a.bs, loaders=a.loaders)
        src = COMMON.replace('@@P@@', base64.b64encode(json.dumps(P).encode()).decode()) + (TEST if a.mode == 'test' else ATLAS)
        datasets = ['ahmedberatozer/casmi26-glacier', 'ahmedberatozer/casmi26-iceberg', 'your-username/casmi26-glacier-atlas-inputs']
        if a.mode == 'test':
            datasets.append('your-username/casmi26-pcisomer-inputs')
        kernels = a.after
    compile(src, 'kernel.py', 'exec')
    for name, s in (('check_spectra', CHECK_SPECTRA), ('check_scores', CHECK_SCORES)):
        compile(s, name, 'exec')
    os.makedirs(a.kernel_dir, exist_ok=True)
    open(os.path.join(a.kernel_dir, 'kernel.py'), 'w', encoding='utf8', newline='\n').write(src)
    meta = {'id': f'your-username/{slug}', 'title': slug, 'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': gpu, 'enable_internet': a.mode == 'pack' and a.upload, 'dataset_sources': datasets, 'competition_sources': [],
            'kernel_sources': kernels, 'model_sources': [], 'docker_image': IMAGE}
    json.dump(meta, open(os.path.join(a.kernel_dir, 'kernel-metadata.json'), 'w'), indent=2)
    print(f'{a.kernel_dir}: {a.mode} kernel your-username/{slug}; datasets {datasets}; kernels {kernels}; {len(src) / 1e3:.0f} kB')
    print('push:', f'kaggle kernels push -p "{a.kernel_dir}"' + (' --accelerator NvidiaTeslaT4' if gpu else ''))


if __name__ == '__main__':
    main()
