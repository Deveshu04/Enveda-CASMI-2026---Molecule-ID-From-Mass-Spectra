"""Provenance: original.

Controller tests with fake jobs and a stand-in Kaggle CLI (Linux). Three campaigns run at once for about four minutes:
A (offline): dependency chain, failing job, core and GPU-memory limits, per-job deadline, global stop, invalid job, controller restart.
B (stub Kaggle): remote queue (new jobs, cancellation), uploads (create, periodic, retry after failures, refusal), elastic yield, ship.
C (offline): a CPU job starts while a GPU job waits for GPU memory; an input from config input_mounts instead of a download.

    python run_tests.py [workdir]
"""
import json, os, shutil, signal, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
CTL = os.path.join(os.path.dirname(HERE), 'controller.py')
W = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='ctltest-')
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
IST = 19800
T0 = time.time()
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def job(base, name, **kw):
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    spec = dict(name=name, kind='cpu', cores=1, needs=[], inputs=[], upload=None, upload_every_min=0, priority=0)
    spec.update(kw)
    shutil.copy(os.path.join(HERE, 'fake.py'), d)
    json.dump(spec, open(os.path.join(d, 'job.json'), 'w'))


def fake(*args):
    return ['python', 'fake.py'] + [str(x) for x in args]


def campaign(name, cores, gpu, stop_in, kaggle=False, **extra):
    root = os.path.join(W, name)
    b = os.path.join(root, 'bundle')
    os.makedirs(os.path.join(b, 'jobs')); os.makedirs(os.path.join(b, 'ship'))
    stop = T0 + stop_in
    cfg = dict(root=root, bundle=b, pkg='', site='', python=sys.executable, end=stop + 200, stop=stop, kill=stop + 10, final_by=stop + 25,
               cores_total=cores, gpu_gib=gpu, job_dirs=['jobs'], ship_dirs=['ship'], kill_grace_s=10, tick_s=1, retry_s=2, restart_s=3,
               min_runtime_s=5, ship_retry_s=2, cuda_visible_devices='0', kaggle_home=os.path.join(root, 'khome') if kaggle else None,
               control_dataset='me/control', record_dataset='me/record', poll_min=0.33, record_every_min=0.5, ready_poll_s=1)
    cfg.update(extra)
    os.makedirs(os.path.join(root, 'campaign'))
    json.dump(cfg, open(os.path.join(root, 'campaign', 'config.json'), 'w'))
    return root, b, cfg


def start(root, env):
    return subprocess.Popen([sys.executable, CTL, 'supervise', '--config', os.path.join(root, 'campaign', 'config.json')],
                            stdout=open(os.path.join(root, 'controller.out'), 'w'), stderr=subprocess.STDOUT, env=env, start_new_session=True)


def status(root, name):
    return json.load(open(os.path.join(root, 'runs', name, 'job_status.json')))


def logtext(root):
    return open(os.path.join(root, 'campaign', 'campaign.log')).read()


# ------------------------------------------------------------------------------------------------- campaign A --
A, BA, cfgA = campaign('A', 8, 10, 150)
J = os.path.join(BA, 'jobs')
m = -(-(T0 + 50) // 60) * 60
stop_by = time.strftime('%H:%M', time.gmtime(m + IST))
job(J, 'a1', cores=4, priority=5, cmd=fake('--sleep', 12))
job(J, 'a2', cores=2, priority=5, needs=['a1'], cmd=fake('--sleep', 4))
job(J, 'a3', cores=1, priority=5, needs=['a2'], cmd=fake('--sleep', 2))
job(J, 'f1', priority=2, cmd=fake('--sleep', 2, '--rc', 7))
job(J, 'f2', needs=['f1'], cmd=fake('--sleep', 1))
job(J, 'f3', needs=['f2'], cmd=fake('--sleep', 1))
for c in ('c1', 'c2', 'c3'):
    job(J, c, cores=3, priority=3, cmd=fake('--sleep', 15))
for g in ('g1', 'g2'):
    job(J, g, kind='gpu', gpu_mem_gib=6, priority=4, cmd=fake('--sleep', 10))
job(J, 'd1', priority=9, stop_by=stop_by, cmd=fake('--sleep', 1000, '--term', 'ignore'))
job(J, 'd2', priority=9, stop_by=stop_by, cmd=fake('--sleep', 1000, '--term', 'exit:5'))
job(J, 'z1', priority=9, cmd=fake('--sleep', 1000, '--term', 'ignore'))
job(J, 'x1', kind='tpu', cmd=fake())

# ------------------------------------------------------------------------------------------------- campaign B --
B, BB, cfgB = campaign('B', 8, 10, 150, kaggle=True)
K = os.path.join(W, 'kstub')
for d in ('me/control/queue/r1', 'me/control/ship/sh-pass', 'me/u1-out', 'me/u3-in'):
    os.makedirs(os.path.join(K, d))
json.dump(dict(cancel=[], note='test'), open(os.path.join(K, 'me/control/control.json'), 'w'))
job(os.path.join(K, 'me/control/queue'), 'r1', priority=5, cmd=fake('--sleep', 2, '--files', 2, '--result', 'pass'))
json.dump(dict(needs='r1', require_pass=True), open(os.path.join(K, 'me/control/ship/sh-pass/ship.json'), 'w'))
json.dump(dict(id='me/k-pass'), open(os.path.join(K, 'me/control/ship/sh-pass/kernel-metadata.json'), 'w'))
open(os.path.join(K, 'me/u1-out/old.txt'), 'w').write('old')
for i in range(12):
    open(os.path.join(K, f'me/u3-in/f{i:02d}.txt'), 'w').write(str(i))
json.dump({'datasets version me/u1-out': 2, 'kernels push me/k-gpu': 1, 'kernels push me/k-gpu_msg': '429 Maximum batch GPU session count reached'},
          open(os.path.join(K, 'fail.json'), 'w'))
J = os.path.join(BB, 'jobs')
job(J, 'k1', priority=5, cmd=fake('--sleep', 1000))
job(J, 'u1', priority=5, upload='me/u1-out', cmd=fake('--sleep', 3, '--files', 3, '--result', 'fail'))
job(J, 'u2', priority=5, upload='me/u2-new', upload_every_min=0.2, cmd=fake('--sleep', 40, '--files', 40, '--result', 'pass'))
job(J, 'u3', priority=5, inputs=['me/u3-in'], upload='me/u3-in', cmd=fake('--sleep', 3, '--files', 1))
job(J, 'e1', kind='gpu', cores=6, cores_min=2, gpu_mem_gib=4, gpu_optional=True, priority=1, cmd=fake('--sleep', 90, '--elastic', '--term', 'exit:0'))
for s, needs, kid in (('sh-fail', 'u1', 'me/k-fail'), ('sh-gpu', 'u2', 'me/k-gpu')):
    os.makedirs(os.path.join(BB, 'ship', s))
    json.dump(dict(needs=needs, require_pass=True), open(os.path.join(BB, 'ship', s, 'ship.json'), 'w'))
    json.dump(dict(id=kid), open(os.path.join(BB, 'ship', s, 'kernel-metadata.json'), 'w'))

# ------------------------------------------------------------------------------------------------- campaign C --
MNT = os.path.join(W, 'mounted')
os.makedirs(os.path.join(MNT, 'sub'))
open(os.path.join(MNT, 'sub', 'm.txt'), 'w').write('mounted')
C, BC, cfgC = campaign('C', 8, 10, 60, input_mounts={'me/mounted': MNT})
J = os.path.join(BC, 'jobs')
job(J, 'gbig', kind='gpu', gpu_mem_gib=8, priority=9, cmd=fake('--sleep', 20))
job(J, 'gwait', kind='gpu', gpu_mem_gib=6, priority=8, cmd=fake('--sleep', 2))
job(J, 'cfree', priority=1, cmd=fake('--sleep', 2))
job(J, 'mnt', priority=1, inputs=['me/mounted'], cmd=fake('--sleep', 1))

env = dict(os.environ, KSTUB=K, PYTHONPATH=os.path.join(HERE, 'stub'))
pa, pb, pc = start(A, env), start(B, env), start(C, env)
print(f'campaigns started; stop at +150 s (C +60 s), stop_by {stop_by} IST for d1/d2 (deadline +{m - T0:.0f} s)', flush=True)

killed = False
while time.time() - T0 < 330 and not all(os.path.exists(os.path.join(r, 'campaign', 'final.json')) for r in (A, B, C)):
    if not killed and time.time() - T0 > 20:
        lock = json.load(open(os.path.join(A, 'campaign', 'controller.lock')))
        os.kill(lock['pid'], signal.SIGKILL); killed = True
        print('A: controller (run) killed with SIGKILL at +%.0f s' % (time.time() - T0), flush=True)
    if time.time() - T0 > 25 and not os.path.exists(os.path.join(K, 'me/control/queue/r2')):
        job(os.path.join(K, 'me/control/queue'), 'r2', cores=4, priority=8, cmd=fake('--sleep', 5))
        json.dump(dict(cancel=['k1'], note='cancel k1, add r2'), open(os.path.join(K, 'me/control/control.json'), 'w'))
        print('B: r2 added to the remote queue and k1 cancelled at +%.0f s' % (time.time() - T0), flush=True)
    time.sleep(1)
print(f'waited {time.time() - T0:.0f} s', flush=True)

# --------------------------------------------------------------------------------------------------- checks A --
LA = logtext(A)
st = {n: status(A, n) for n in ('a1', 'a2', 'a3', 'f1', 'c1', 'c2', 'c3', 'g1', 'g2', 'd1', 'd2', 'z1') if os.path.exists(os.path.join(A, 'runs', n, 'job_status.json'))}
check('A sealed', os.path.exists(os.path.join(A, 'campaign', 'final.json')))
check('A chain a1 -> a2 -> a3, all exit 0', all(n in st for n in ('a1', 'a2', 'a3')) and st['a2']['start'] >= st['a1']['end'] and st['a3']['start'] >= st['a2']['end']
      and [st[n]['exit_code'] for n in ('a1', 'a2', 'a3')] == [0, 0, 0], {n: (round(st[n]['start'] - T0), round(st[n]['end'] - T0)) for n in ('a1', 'a2', 'a3') if n in st})
fin = json.load(open(os.path.join(A, 'campaign', 'final.json'))) if os.path.exists(os.path.join(A, 'campaign', 'final.json')) else {}
check('A failing f1 (exit 7): f2 and f3 never start, the others continue', st.get('f1', {}).get('exit_code') == 7 and fin.get('jobs', {}).get('f2') == 'blocked'
      and fin.get('jobs', {}).get('f3') == 'blocked' and not os.path.exists(os.path.join(A, 'runs', 'f2')) and all(st.get(c, {}).get('exit_code') == 0 for c in ('c1', 'c2', 'c3')),
      fin.get('jobs'))
ev = sorted([(s['start'], s['cores'], s['gpu_mem_gib']) for s in st.values()] + [(s['end'], -s['cores'], -s['gpu_mem_gib']) for s in st.values()])
c = g = mc = mg = 0
for _, dc, dg in ev:
    c, g = c + dc, g + dg
    mc, mg = max(mc, c), max(mg, g)
check('A cores never above 8, GPU memory never above 10 GiB', mc <= 8 and mg <= 10, f'peak cores {mc}, peak GPU {mg} GiB')
check('A g1 and g2 (6 GiB each) never overlap', 'g1' in st and 'g2' in st and (st['g1']['end'] <= st['g2']['start'] or st['g2']['end'] <= st['g1']['start']))
e1, e2 = (json.load(open(os.path.join(A, 'runs', n, 'env_seen.json'))) for n in ('c1', 'g1'))
check('A environment: cpu job CUDA_VISIBLE_DEVICES empty, gpu job 0, OMP 1, JOB_* set', e1.get('CUDA_VISIBLE_DEVICES') == '' and e2.get('CUDA_VISIBLE_DEVICES') == '0'
      and e1.get('OMP_NUM_THREADS') == '1' and e1.get('JOB_CORES') == '3' and e1.get('JOB_DEADLINE', '').isdigit() and e1.get('JOB_OUT', '').endswith('runs/c1'))
d1, d2 = st.get('d1', {}), st.get('d2', {})
check('A per-job deadline: d1 ignores SIGTERM, SIGKILLed 10 s later', d1.get('signal') == 'deadline' and d1.get('exit_code') == -9 and 8 <= d1['end'] - m <= 20,
      f"exit {d1.get('exit_code')}, ended {d1.get('end', 0) - m:.0f} s after its deadline")
check('A per-job deadline: d2 exits 5 on SIGTERM', d2.get('signal') == 'deadline' and d2.get('exit_code') == 5 and d2['end'] - m < 8, f"exit {d2.get('exit_code')}")
z = st.get('z1', {})
check('A global stop: z1 SIGTERM at stop, SIGKILL 10 s later', z.get('signal') == 'global stop' and z.get('exit_code') == -9 and 8 <= z['end'] - cfgA['stop'] <= 20,
      f"exit {z.get('exit_code')}, ended {z.get('end', 0) - cfgA['stop']:.0f} s after the stop")
check('A invalid job.json rejected', 'INVALID' in LA and fin.get('jobs', {}).get('x1') == 'invalid')
check('A controller killed and restarted by the supervisor; running jobs adopted', 'controller restarted' in LA and 'supervisor: controller exited with -9' in LA
      and all(st.get(n, {}).get('exit_code') is not None for n in ('d1', 'd2', 'z1')))
check('A sha256 of every file recorded', all(len(v) == 64 for v in st.get('a1', {}).get('sha256', {}).values()) and 'fake.py' in st.get('a1', {}).get('sha256', {}))

# --------------------------------------------------------------------------------------------------- checks B --
LB = logtext(B)
finB = json.load(open(os.path.join(B, 'campaign', 'final.json'))) if os.path.exists(os.path.join(B, 'campaign', 'final.json')) else {}
check('B sealed', bool(finB), finB)
check('B remote job r1 pulled and run', os.path.exists(os.path.join(B, 'runs', 'r1', 'job_status.json')) and status(B, 'r1')['exit_code'] == 0 and 'control dataset version' in LB)
r2 = status(B, 'r2') if os.path.exists(os.path.join(B, 'runs', 'r2', 'job_status.json')) else {}
check('B new remote job r2 arrives later and runs', r2.get('exit_code') == 0 and r2.get('start', 0) - T0 > 25, f"start +{r2.get('start', 0) - T0:.0f} s")
k1 = status(B, 'k1') if os.path.exists(os.path.join(B, 'runs', 'k1', 'job_status.json')) else {}
check('B k1 cancelled through control.json', k1.get('signal') == 'cancel' and finB.get('jobs', {}).get('k1') == 'cancelled', k1.get('signal'))
check('B elastic e1 yields cores to r2', 'grant e1: cores' in LB and '(yield to r2)' in LB,
      [l[20:] for l in LB.splitlines() if 'grant e1' in l][:4])
ver = [json.loads(l) for l in open(os.path.join(K, 'versions.jsonl'))] if os.path.exists(os.path.join(K, 'versions.jsonl')) else []
check('B u1 final upload retried after 2 failures, then read back', finB.get('final_uploads', {}).get('u1') == 'ok' and LB.count('upload u1 -> me/u1-out (final): FAILED') == 2
      and os.path.exists(os.path.join(K, 'me/u1-out/_upload.json')) and not os.path.exists(os.path.join(K, 'me/u1-out/old.txt')))
check('B u2: missing dataset created, periodic uploads, final upload', finB.get('final_uploads', {}).get('u2') == 'ok' and any(v['verb'] == 'datasets create' for v in ver if v['slug'] == 'me/u2-new')
      and sum(v['slug'] == 'me/u2-new' for v in ver) >= 3, f"{sum(v['slug'] == 'me/u2-new' for v in ver)} versions")
check('B uploads keep folders (dir-mode zip): sub/deep/x40.txt in me/u2-new', os.path.exists(os.path.join(K, 'me/u2-new/sub/deep/x40.txt'))
      and bool(json.load(open(os.path.join(K, 'me/u2-new/_upload.json')))['files'][0].get('sha256')))
check('B ship verified the dataset listings and logged sha256 of uploads', 'ship sh-gpu: dataset listings verified' in LB and 'uploaded u2 sha256:' in LB)
check('B u3 upload refused: would replace 12 saved files with fewer', 'upload u3 REFUSED' in LB and finB.get('final_uploads', {}).get('u3') == 'refused'
      and sorted(os.listdir(os.path.join(K, 'me/u3-in'))) == [f'f{i:02d}.txt' for i in range(12)])
pushed = [json.loads(l)['id'] for l in open(os.path.join(K, 'pushed.jsonl'))] if os.path.exists(os.path.join(K, 'pushed.jsonl')) else []
check('B ship pass: sh-pass pushed, sh-gpu pushed after a GPU-limit refusal', 'me/k-pass' in pushed and 'me/k-gpu' in pushed and finB.get('ships', {}).get('sh-gpu') == 'pushed', pushed)
check('B ship fail: sh-fail not shipped (RESULT pass false)', 'me/k-fail' not in pushed and finB.get('ships', {}).get('sh-fail') == 'not shipped')
calls = [json.loads(l) for l in open(os.path.join(K, 'calls.jsonl'))]
check('B every Kaggle call isolated in the campaign kaggle_home', all(c['home'] == cfgB['kaggle_home'] for c in calls), f'{len(calls)} calls')
check('B campaign record uploaded', os.path.exists(os.path.join(K, 'me/record/campaign.log')) and finB.get('record_saved') is True)
check('B input downloaded with sha256 list', os.path.exists(os.path.join(B, 'campaign', 'input-u3-in.json')))

# --------------------------------------------------------------------------------------------------- checks C --
finC = json.load(open(os.path.join(C, 'campaign', 'final.json'))) if os.path.exists(os.path.join(C, 'campaign', 'final.json')) else {}
stC = {n: status(C, n) for n in ('gbig', 'gwait', 'cfree', 'mnt') if os.path.exists(os.path.join(C, 'runs', n, 'job_status.json'))}
check('C sealed', bool(finC), finC.get('jobs'))
when = {n: (round(s['start'] - T0, 1), round(s['end'] - T0, 1)) for n, s in stC.items()}
check('C cpu job cfree starts at once while gwait (6 GiB) waits for gbig (8 of 10 GiB)', all(n in stC for n in ('gbig', 'gwait', 'cfree'))
      and stC['cfree']['start'] - stC['gbig']['start'] < 5 and stC['gwait']['start'] >= stC['gbig']['end'] - 0.5
      and [stC[n]['exit_code'] for n in ('gbig', 'gwait', 'cfree')] == [0, 0, 0], when)
inC = os.path.join(C, 'inputs', 'mounted')
recC = json.load(open(os.path.join(C, 'campaign', 'input-mounted.json'))) if os.path.exists(os.path.join(C, 'campaign', 'input-mounted.json')) else {}
check('C input_mounts: me/mounted linked to inputs/mounted without Kaggle, files hashed, mnt ran', os.path.islink(inC)
      and os.path.realpath(inC) == os.path.realpath(MNT) and list(recC.get('files', {})) == ['sub/m.txt'] and stC.get('mnt', {}).get('exit_code') == 0,
      dict(link=os.path.islink(inC), files=list(recC.get('files', {})), mnt=finC.get('jobs', {}).get('mnt')))
print(f'{sum(RESULTS)}/{len(RESULTS)} checks passed', flush=True)
for r in (A, B, C):
    print(f'--- {r} campaign.log (tail)'); print(logtext(r)[-6000:])
sys.exit(0 if all(RESULTS) else 1)
