"""Provenance: original.

Two slot controllers at once on one host (Linux, needs /proc), as on Nov 19 when slots A and B may share a machine and
/home/aikosh: ROOTs HOME0/casmi26_a and HOME0/casmi26_b under one HOME0, separate configs, control and record datasets (one
stand-in Kaggle CLI holds both, as the real account does), the same job names in both slots (`twin`, `lost`), a supervisor
restart in slot A, different compute stops. Both must run all their jobs and seal without touching the other's processes,
files or datasets.

    python two_slot_test.py [workdir]          about 4 minutes; exit 0 if every check passes
    python two_slot_test.py --kernel <dir>     writes a Kaggle CPU script kernel (casmi26-ctl-two-slot) that runs
                                               run_tests.py and then this test; logs in /kaggle/working
"""
import base64, io, json, os, shutil, signal, subprocess, sys, tarfile, tempfile, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CTL = os.path.join(os.path.dirname(HERE), 'controller.py')


def kernel(out):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        tar.add(CTL, arcname='campaign/controller.py')
        for f in ('fake.py', 'run_tests.py', 'two_slot_test.py', 'stub/kaggle/__init__.py', 'stub/kaggle/__main__.py'):
            tar.add(os.path.join(HERE, f), arcname='campaign/tests/' + f)
    run = f'''import base64, io, os, subprocess, sys, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode({base64.b64encode(buf.getvalue()).decode()!r}))).extractall('/tmp/ct')
rc = {{}}
for t in ('run_tests', 'two_slot_test'):
    with open(f'/kaggle/working/{{t}}.log', 'w') as log:
        rc[t] = subprocess.run([sys.executable, f'/tmp/ct/campaign/tests/{{t}}.py', f'/tmp/ct/w-{{t}}'], stdout=log, stderr=subprocess.STDOUT).returncode
    print(t, 'exit', rc[t], flush=True)
    print(open(f'/kaggle/working/{{t}}.log').read()[-6000:], flush=True)
print('RESULT', rc, flush=True)
'''
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'run.py'), 'w', newline='\n').write(run)
    json.dump({'id': 'your-username/casmi26-ctl-two-slot', 'title': 'casmi26-ctl-two-slot', 'code_file': 'run.py', 'language': 'python',
               'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': [],
               'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, open(os.path.join(out, 'kernel-metadata.json'), 'w'), indent=2)
    print(out, 'written: PYTHONUTF8=1 py -3.14 -m kaggle kernels push -p', out)


if len(sys.argv) > 2 and sys.argv[1] == '--kernel':
    kernel(sys.argv[2])
    sys.exit(0)

W = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='twoslot-')
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
HOME0, K = os.path.join(W, 'home'), os.path.join(W, 'kstub')
T0 = time.time()
STOP = dict(a=T0 + 100, b=T0 + 150)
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


ROOTS, CFG = {}, {}
for s in 'ab':
    root = ROOTS[s] = os.path.join(HOME0, f'casmi26_{s}')
    b = os.path.join(root, 'bundle')
    os.makedirs(os.path.join(b, 'jobs')); os.makedirs(os.path.join(b, 'ship')); os.makedirs(os.path.join(root, 'campaign'))
    stop = STOP[s]
    CFG[s] = dict(slot=s.upper(), root=root, bundle=b, pkg='', site='', python=sys.executable, end=stop + 200, stop=stop, kill=stop + 10,
                  final_by=stop + 25, cores_total=6, gpu_gib=10, job_dirs=['jobs'], ship_dirs=['ship'], kill_grace_s=10, tick_s=1, retry_s=2,
                  restart_s=3, min_runtime_s=5, ship_retry_s=2, kaggle_home=os.path.join(root, 'kaggle_home'), control_dataset=f'me/control-{s}',
                  record_dataset=f'me/record-{s}', poll_min=0.33, record_every_min=0.5, ready_poll_s=1)
    json.dump(CFG[s], open(os.path.join(root, 'campaign', 'config.json'), 'w'))
    J = os.path.join(b, 'jobs')
    job(J, 'twin', cores=2, priority=5, upload=f'me/twin-{s}', cmd=fake('--sleep', 20 if s == 'a' else 35, '--files', 3, '--result', 'pass', '--leftover', 600))
    job(J, f'c1-{s}', priority=4, cmd=fake('--sleep', 5))
    job(J, f'c2-{s}', priority=4, needs=[f'c1-{s}'], cmd=fake('--sleep', 3))
    for g in (f'g1-{s}', f'g2-{s}'):
        job(J, g, kind='gpu', gpu_mem_gib=6, priority=3, cmd=fake('--sleep', 8))
    job(J, f'hold-{s}', priority=9, cmd=fake('--sleep', 1000, '--term', 'ignore'))
    job(J, 'lost', priority=2, upload=f'me/lost-{s}', cmd=fake('--sleep', 3, '--files', 1))
    if s == 'b':
        job(J, 'long-b', priority=8, cmd=fake('--sleep', 135))
    os.makedirs(os.path.join(b, 'ship', f'ship-{s}'))
    json.dump(dict(needs='twin', require_pass=True), open(os.path.join(b, 'ship', f'ship-{s}', 'ship.json'), 'w'))
    json.dump(dict(id=f'me/k-{s}'), open(os.path.join(b, 'ship', f'ship-{s}', 'kernel-metadata.json'), 'w'))
    q = os.path.join(K, 'me', f'control-{s}')
    os.makedirs(os.path.join(q, 'queue'))
    json.dump(dict(cancel=[], note=f'slot {s.upper()} initial'), open(os.path.join(q, 'control.json'), 'w'))
    job(os.path.join(q, 'queue'), f'r-{s}', priority=6, cmd=fake('--sleep', 2, '--result', 'pass'))
json.dump({f'datasets {v} me/lost-{s}': 1000 for v in ('version', 'create') for s in 'ab'}, open(os.path.join(K, 'fail.json'), 'w'))

env = dict(os.environ, KSTUB=K, PYTHONPATH=os.path.join(HERE, 'stub'))
P = {s: subprocess.Popen([sys.executable, CTL, 'supervise', '--config', os.path.join(ROOTS[s], 'campaign', 'config.json')],
                         stdout=open(os.path.join(W, f'controller-{s}.out'), 'w'), stderr=subprocess.STDOUT, env=env, start_new_session=True) for s in 'ab'}
print(f'two slots started; stops at +100 s (A) and +150 s (B); work dir {W}', flush=True)
killed = False
while time.time() - T0 < 360 and not all(os.path.exists(os.path.join(ROOTS[s], 'campaign', 'final.json')) for s in 'ab'):
    if not killed and time.time() - T0 > 15:
        lock = json.load(open(os.path.join(ROOTS['a'], 'campaign', 'controller.lock')))
        os.kill(lock['pid'], signal.SIGKILL); killed = True
        print('A: controller (run) killed with SIGKILL at +%.0f s' % (time.time() - T0), flush=True)
    time.sleep(1)
print(f'waited {time.time() - T0:.0f} s', flush=True)


def st(s, name):
    p = os.path.join(ROOTS[s], 'runs', name, 'job_status.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def log(s):
    return open(os.path.join(ROOTS[s], 'campaign', 'campaign.log')).read()


FIN = {s: json.load(open(os.path.join(ROOTS[s], 'campaign', 'final.json'))) if os.path.exists(os.path.join(ROOTS[s], 'campaign', 'final.json')) else {} for s in 'ab'}
ID = {s: json.load(open(os.path.join(ROOTS[s], 'campaign', 'state.json')))['id'] for s in 'ab'}
check('both slots sealed', all(FIN.values()), {s: bool(FIN[s]) for s in 'ab'})
for s in 'ab':
    want = {'twin': 'ok', f'c1-{s}': 'ok', f'c2-{s}': 'ok', f'g1-{s}': 'ok', f'g2-{s}': 'ok', f'r-{s}': 'ok', 'lost': 'ok', f'hold-{s}': 'fail -9'}
    if s == 'b':
        want['long-b'] = 'ok'
    check(f'{s.upper()}: every job ran to its expected end, nothing else registered', FIN[s].get('jobs') == want, FIN[s].get('jobs'))
    other = 'b' if s == 'a' else 'a'
    check(f'{s.upper()}: pulled only its own remote job (r-{s}, not r-{other})', f'job r-{other}' not in log(s) and f'job r-{s} registered' in log(s))
    h = st(s, f'hold-{s}')
    check(f'{s.upper()}: hold-{s} stopped by its own compute stop (SIGKILL 10 s after)', h.get('signal') == 'global stop' and 8 <= h.get('end', 0) - STOP[s] <= 20,
          f"{h.get('signal')}, ended {h.get('end', 0) - STOP[s]:.0f} s after the stop of {s.upper()}")
    rows = [st(s, n) for n in FIN[s].get('jobs', {})]
    ev = sorted([(r['start'], r['cores'], r['gpu_mem_gib']) for r in rows if r] + [(r['end'], -r['cores'], -r['gpu_mem_gib']) for r in rows if r])
    c = g = mc = mg = 0
    for _, dc, dg in ev:
        c, g = c + dc, g + dg
        mc, mg = max(mc, c), max(mg, g)
    check(f'{s.upper()}: its own limits kept (cores <= 6, GPU <= 10 GiB)', mc <= 6 and mg <= 10, f'peak cores {mc}, GPU {mg}')
    rec = os.path.join(K, 'me', f'record-{s}', 'campaign.log')
    text = open(rec).read() if os.path.exists(rec) else ''
    check(f'{s.upper()}: record dataset me/record-{s} holds its own campaign log only', ID[s] in text and ID[other] not in text and FIN[s].get('record_saved') is True)
    check(f'{s.upper()}: log never names the other slot\'s ROOT', ROOTS[other] not in log(s))
    z = os.path.join(HOME0, f'casmi26_{s}_run_lost.zip')
    seen = json.loads(zipfile.ZipFile(z).read('env_seen.json')) if os.path.exists(z) else {}
    check(f'{s.upper()}: unsaved job `lost` zipped for hand download as casmi26_{s}_run_lost.zip, its own files', seen.get('JOB_ROOT') == ROOTS[s]
          and FIN[s].get('hand_download') == [f'casmi26_{s}_run_lost.zip'], FIN[s].get('hand_download'))
ta, tb = st('a', 'twin'), st('b', 'twin')
check('same job name in both slots: A\'s twin and its detached leftover killed, B\'s twin still running then, ends by itself',
      ta.get('exit_code') == 0 and ta.get('leftover_processes_killed', 0) >= 1 and tb.get('exit_code') == 0 and tb.get('signal') is None
      and tb.get('start', 1e12) < ta.get('end', 0) and tb.get('end', 0) > ta.get('end', 0) + 5 and tb.get('leftover_processes_killed', 0) >= 1,
      f"A twin {ta.get('start', 0) - T0:.0f}-{ta.get('end', 0) - T0:.0f} s, B twin {tb.get('start', 0) - T0:.0f}-{tb.get('end', 0) - T0:.0f} s")
lb = st('b', 'long-b')
check('B\'s long-b runs through A\'s compute stop and A\'s seal untouched', lb.get('exit_code') == 0 and lb.get('signal') is None
      and lb.get('end', 0) > FIN['a'].get('t', 1e12), f"long-b ended {lb.get('end', 0) - T0:.0f} s, A sealed {FIN['a'].get('t', 0) - T0:.0f} s")
check('A restarted by its supervisor, B never restarted', 'controller restarted' in log('a') and 'supervisor: controller exited with -9' in log('a')
      and 'controller restarted' not in log('b') and 'supervisor' not in log('b'))
pushed = [json.loads(l)['id'] for l in open(os.path.join(K, 'pushed.jsonl'))] if os.path.exists(os.path.join(K, 'pushed.jsonl')) else []
check('each slot pushed its own ship once', sorted(pushed) == ['me/k-a', 'me/k-b'] and FIN['a'].get('ships') == {'ship-a': 'pushed'}
      and FIN['b'].get('ships') == {'ship-b': 'pushed'}, pushed)
calls = [json.loads(l) for l in open(os.path.join(K, 'calls.jsonl'))]
cross = []
for c in calls:
    s = 'a' if c['home'] == CFG['a']['kaggle_home'] else 'b' if c['home'] == CFG['b']['kaggle_home'] else '?'
    other = 'b' if s == 'a' else 'a'
    if s == '?' or any(x.startswith('me/') and x.endswith(f'-{other}') for x in c['argv']) or any(x.startswith(ROOTS[other]) for x in c['argv']):
        cross.append(c['argv'])
check('every Kaggle call of a slot used its own kaggle_home and touched only its own datasets and folders', not cross and len(calls) > 20,
      f'{len(calls)} calls; crossed: {cross[:3]}')
print(f'{sum(RESULTS)}/{len(RESULTS)} checks passed', flush=True)
for s in 'ab':
    print(f'--- slot {s.upper()} campaign.log (tail)'); print(log(s)[-4000:])
subprocess.run(['pkill', '-f', 'sleep 600'], capture_output=True)
sys.exit(0 if all(RESULTS) else 1)
