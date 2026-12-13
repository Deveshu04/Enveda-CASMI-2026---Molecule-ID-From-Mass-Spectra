"""Provenance: original.

Builds a Kaggle kernel folder that runs ONE campaign job folder the way the A100 controller does, for short tests on a
Kaggle T4 (or a CPU kernel), and measures its peak GPU memory and RSS.

    python src/casmi_research/campaigns/build_jobtest.py <job_dir> <kernel_dir> [--slug casmi26-jobtest-<x>]
        [--minutes 30] [--cpu] [--internet] [--arg-sub "OLD=>NEW" ...] [--env K=V ...] [--cores N] [--gpu-gib G]
        [--extra-dataset owner/slug ...] [--needs-kernel owner/slug=<job name> ...]
        [--bundle owner/slug | --no-bundle] [--no-site] [--grace-s 300] [--poll-s 3]

then (the builder prints both commands with the slug filled in):
    kaggle kernels push -p <kernel_dir> --accelerator NvidiaTeslaT4 -t <seconds>
    kaggle kernels output your-username/<slug> -p <dir> --file-pattern "jobtest|runs/<job>/(log.txt|RESULT.json|job_status.json)"

--arg-sub "OLD=>NEW": OLD and NEW are whitespace-separated argv elements; the first run of consecutive cmd elements equal to
  OLD is replaced by NEW ("--minutes 360=>--minutes 20"); an empty OLD appends NEW ("=>--max-steps 200"); OLD not found is an
  error. Applied to job.json's cmd before the placeholders, so NEW may use {OUT}, {INPUTS} etc. A rule without a space that
  starts with "-" needs the form --arg-sub="-x=>-y".
--env K=V: added to job.json "env" (the controller passes it to the job).
--cores N: CORES_TOTAL of the test (default: the kernel's CPU count, 4 on Kaggle); the job's cores are clamped to it as the
  controller does. --gpu-gib G: JOB_GPU_TOTAL_GIB (default: the device's memory).
--needs-kernel owner/slug=<job>: an earlier jobtest kernel whose output holds runs/<job>/; it is attached and appears
  read-only as {ROOT}/runs/<job>, as the output of a `needs` job does on the A100.

A job folder holding a copy of an src/casmi_research/rejudge/ module that differs from its source is refused (module_copies.py).

What the kernel does (script kernel; everything kept is in /kaggle/working):
- unpacks the job folder (job.json after --arg-sub and --env) and this repository's controller.py, and drives the job with
  controller.Controller itself: job.json checked by validate(), copied to {JOBS}/<name> and hashed by register(),
  placeholders by argv(), environment and process by start() (JOB_NAME, JOB_OUT, JOB_DEADLINE = start + --minutes,
  JOB_CORES, JOB_GPU_MEM_GIB, JOB_GPU_TOTAL_GIB, JOB_TAG, OMP/MKL_NUM_THREADS 1, KAGGLE_* removed, CUDA_VISIBLE_DEVICES ''
  for cpu jobs and '0' for gpu jobs, PYTHONPATH with {SITE} first, cwd {JOBS}/<name>, stdout to JOB_OUT/log.txt), SIGTERM
  at the deadline and SIGKILL --grace-s later by enforce(), exit code and peak RSS by the controller's wrapper, then
  job_status.json by reap();
- {ROOT} = /tmp/jt; {OUT} = {ROOT}/runs/<name>, a link to /kaggle/working/runs/<name>; {INPUTS}/<slug part after /> = the
  attached dataset (job.json inputs plus --extra-dataset; Kaggle mounts them read-only at /kaggle/input/datasets/<owner>/<slug>,
  older images at /kaggle/input/<slug>; on the A100 they are writable downloads); {JOBS} = {ROOT}/campaign/jobs;
- {BUNDLE} = the attached bundle dataset (read-only); {PKG} and {SITE} are prepared from it as the campaign notebook does:
  the simulator package copied to {ROOT}/pkg, and {SITE} = its wheels (einops 0.8.2, lightning_utilities 0.15.3,
  pytorch_lightning 2.6.6, torchmetrics 1.9.0) plus RDKit 2025.03.6 for the kernel's Python, installed by ice_runner.setup_env;
  modules the image lacks (numpy, pandas, ...) would come from the bundle's wheelhouse, as on the A100;
- polls nvidia-smi (GPU 0) and the RSS of the job's process tree, system memory in use and /dev/shm every --poll-s seconds;
- writes /kaggle/working/jobtest.json (exit code, signal, minutes, peak GPU MiB over the idle baseline, peak RSS of the
  largest process and of the process tree, peak /dev/shm, suggested gpu_mem_gib = 1.3 x peak rounded up to 0.5 GiB, the
  environment the job saw, input mounts, RESULT.json), jobtest_poll.csv, jobtest_campaign.log and JOB_OUT.

Not like the A100: Python 3.12 and torch 2.10.0+cu128 (pinned image) instead of Python 3.11.6, torch 2.6.0+cu124 and
numpy 1.26.4 (files pickled under numpy 2, e.g. np.save of object arrays or numpy arrays inside torch.save, do not load
under numpy 1.26); a T4 (15 GiB, 40 SMs, no bf16 tensor cores) instead of a MIG 3g.20gb slice (19.5 GiB); 4 cores instead of
120; /dev/shm is not limited to 1 GiB on Kaggle, so read peak_shm_mib; inputs are read-only mounts; no uploads, no ship.
"""
import argparse, base64, io, json, os, re, sys, tarfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import controller, module_copies

PLACEHOLDERS = {'ROOT', 'OUT', 'BUNDLE', 'PKG', 'SITE', 'INPUTS', 'JOBS', 'PY'}
IMAGE_REF = os.path.join(HERE, '..', '..', '..', 'ref', 'c6', 'kernel-metadata.json')

RUN = r'''import base64, glob, io, json, os, shutil, subprocess, sys, tarfile, threading, time, traceback

P = json.loads(base64.b64decode('@@PARAMS@@'))
TAR = '@@TAR@@'
WORK, ROOT = '/kaggle/working', '/tmp/jt'
CODE, CAMP = os.path.join(ROOT, 'src'), os.path.join(ROOT, 'campaign')
NAME = P['name']
REC = dict(name=NAME, slug=P['slug'], built_ist=P['built_ist'], minutes=P['minutes'], cmd_job_json=P['cmd_orig'], cmd_test=P['cmd'],
           arg_sub=P['arg_sub'], env_added=P['env'], status='setup')
PEAK = dict(gpu_mib=0, gpu_util=0, rss_tree_mib=0, mem_used_mib=0, shm_mib=0, procs=0)
BASE = dict(gpu_mib=0, mem_used_mib=0, shm_mib=0)
PAGE = os.sysconf('SC_PAGE_SIZE')
T0 = time.time()


def ist(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(t + 19800))


def say(*a):
    print(f'[jobtest {ist(time.time())[11:]} IST]', *a, flush=True)


def sh(*cmd, env=None):
    try:
        r = subprocess.run(list(cmd), capture_output=True, text=True, env=env, timeout=600)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, repr(e)


def mount(slug, kind):
    owner, name = slug.split('/')
    for c in (f'/kaggle/input/{kind}/{owner}/{name}', f'/kaggle/input/{name}'):
        if os.path.isdir(c):
            return c
    for depth in range(1, 4):
        hits = sorted(p for p in glob.glob('/kaggle/input/' + '*/' * depth + name) if os.path.isdir(p))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'{slug} is not mounted under /kaggle/input')


def gpu_now():
    rc, out = sh('nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits', '-i', '0')
    try:
        u, g = (float(x) for x in out.splitlines()[0].split(','))
        return u, g
    except (ValueError, IndexError):
        return 0.0, 0.0


def mem_used():
    m = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
    return (m['MemTotal'] - m['MemAvailable']) / 1024


def shm_used():
    try:
        return shutil.disk_usage('/dev/shm').used / 2 ** 20
    except OSError:
        return 0.0


def tree(pid):
    kids, rss = {}, {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                s = open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()
                kids.setdefault(int(s[1]), []).append(int(d))
                rss[int(d)] = int(s[21]) * PAGE
            except (OSError, IndexError, ValueError):
                pass
    seen, todo = set(), [pid]
    while todo:
        p = todo.pop()
        if p in rss and p not in seen:
            seen.add(p)
            todo += kids.get(p, [])
    return len(seen), sum(rss[p] for p in seen) / 2 ** 20


def poller(pid, stop):
    with open(os.path.join(WORK, 'jobtest_poll.csv'), 'w') as f:
        f.write('minutes,gpu_used_mib,gpu_util,rss_tree_mib,mem_used_delta_mib,shm_mib,procs\n')
        while not stop.is_set():
            g, u = gpu_now() if REC.get('gpu') else (0.0, 0.0)
            n, r = tree(pid)
            m, s = mem_used() - BASE['mem_used_mib'], shm_used()
            for k, v in (('gpu_mib', g), ('gpu_util', u), ('rss_tree_mib', r), ('mem_used_mib', m), ('shm_mib', s), ('procs', n)):
                PEAK[k] = max(PEAK[k], v)
            f.write(f'{(time.time() - REC.get("start", T0)) / 60:.2f},{g:.0f},{u:.0f},{r:.0f},{m:.0f},{s:.0f},{n}\n')
            f.flush()
            stop.wait(P['poll_s'])


def prepare_site(B):
    pkg, site = os.path.join(ROOT, 'pkg'), os.path.join(ROOT, 'site')
    shutil.copytree(os.path.join(B, 'pkg'), pkg)
    tag = f'cp{sys.version_info[0]}{sys.version_info[1]}'
    wheel = glob.glob(os.path.join(B, 'rdkit', f'rdkit-*-{tag}-{tag}-*.whl'))
    if wheel:
        shutil.copy(wheel[0], os.path.join(pkg, 'wheels'))
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '-d', os.path.join(pkg, 'wheels'), 'rdkit==2025.3.6'], check=True)
    need = {'numpy': 'numpy', 'pandas': 'pandas', 'dateutil': 'python-dateutil', 'pytz': 'pytz', 'tzdata': 'tzdata', 'six': 'six', 'tqdm': 'tqdm',
            'packaging': 'packaging', 'yaml': 'pyyaml', 'fsspec': 'fsspec', 'typing_extensions': 'typing_extensions'}
    import importlib.util
    for module, name in need.items():
        if importlib.util.find_spec(module) is None and not glob.glob(os.path.join(site, module + '*')):
            base = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps', '--target', site]
            r = subprocess.run(base + ['--no-index', '--find-links', os.path.join(B, 'wheelhouse'), name], capture_output=True, text=True)
            say(name, 'installed into SITE' if r.returncode == 0 else 'FAILED ' + r.stderr[-300:])
    code = ("import sys, types; sys.path.insert(0, sys.argv[1]); import ice_runner as R; "
            "print('simulator site ready, rdkit', R.setup_env(types.SimpleNamespace(pkg=sys.argv[1], site=sys.argv[2], any_rdkit=False), R.Log()))")
    rc, out = sh(sys.executable, '-c', code, pkg, site, env=dict(os.environ, PYTHONPATH=site))
    say(out[-600:])
    assert rc == 0, 'SITE could not be prepared'
    return pkg, site, next((l for l in out.splitlines() if 'site ready' in l), out[-200:])


def main():
    shutil.rmtree(ROOT, ignore_errors=True)
    for d in (CODE, CAMP, os.path.join(ROOT, 'runs'), os.path.join(ROOT, 'inputs')):
        os.makedirs(d, exist_ok=True)
    kw = dict(filter='data') if sys.version_info >= (3, 12) else {}
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(TAR))).extractall(CODE, **kw)
    REC['python'] = sys.version.split()[0]
    REC['torch'] = sh(sys.executable, '-c', 'import torch; print(torch.__version__)')[1].splitlines()[-1:]
    REC['cpu_count'] = os.cpu_count()
    REC['kaggle_input'] = sorted(p[len('/kaggle/input/'):] for p in glob.glob('/kaggle/input/*/*/*') + glob.glob('/kaggle/input/*/*') if os.path.isdir(p))[:60]
    say('python', REC['python'], 'torch', REC['torch'], 'cores', os.cpu_count(), '| /kaggle/input:', REC['kaggle_input'])
    rc, out = sh('nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits', '-i', '0')
    if rc == 0 and out:
        REC['gpu'], tot = out.splitlines()[0].split(',')[0].strip(), float(out.splitlines()[0].split(',')[1])
        REC['gpu_total_mib'] = tot
    else:
        REC['gpu'], tot = None, 0.0
    gpu_gib = P['gpu_gib'] or round(tot / 1024, 2)
    B = mount(P['bundle'], 'datasets') if P['bundle'] else ''
    pkg = site = ''
    if B and P['site']:
        pkg, site, REC['site'] = prepare_site(B)
    REC['bundle'] = B
    REC['inputs'] = {}
    for slug in P['datasets']:
        m = mount(slug, 'datasets')
        os.symlink(m, os.path.join(ROOT, 'inputs', slug.split('/')[1]))
        REC['inputs'][slug] = dict(mount=m, top=sorted(os.listdir(m))[:20])
    REC['needs'] = {}
    for slug, need in P['needs_kernels']:
        m = mount(slug, 'notebooks')
        hits = [os.path.join(m, 'runs', need)] + sorted(glob.glob(os.path.join(m, '**', 'runs', need), recursive=True))
        src = next((h for h in hits if os.path.isdir(h)), None)
        assert src, f'runs/{need} not found in the output of {slug} ({m})'
        os.symlink(src, os.path.join(ROOT, 'runs', need))
        REC['needs'][need] = dict(kernel=slug, path=src, files=sum(len(f) for _, _, f in os.walk(src)))
    REC['needs_missing'] = [n for n in P['needs'] if n not in REC['needs']]
    out = os.path.join(WORK, 'runs', NAME)
    os.makedirs(out, exist_ok=True)
    os.symlink(out, os.path.join(ROOT, 'runs', NAME))
    say('inputs', json.dumps({k: v['mount'] for k, v in REC['inputs'].items()}), 'needs', json.dumps({k: v['path'] for k, v in REC['needs'].items()}),
        'missing needs', REC['needs_missing'])

    sys.path.insert(0, CODE)
    import controller as C
    stop = time.time() + 60 * P['minutes']
    cfg = dict(root=ROOT, campaign_dir=CAMP, bundle=B, pkg=pkg, site=site, python=sys.executable, stop=stop, kill=stop + P['grace_s'],
               final_by=stop + P['grace_s'] + 60, end=stop + P['grace_s'] + 600, cores_total=P['cores'] or os.cpu_count(), gpu_gib=gpu_gib,
               job_dirs=[os.path.join(CODE, 'job')], ship_dirs=[], kaggle_home=None, cuda_visible_devices='0' if REC['gpu'] else None,
               kill_grace_s=P['grace_s'], tick_s=2)
    json.dump(cfg, open(os.path.join(CAMP, 'config.json'), 'w'), indent=1)
    ctl = C.Controller(os.path.join(CAMP, 'config.json'))
    ctl.discover()
    j = ctl.S['jobs'].get(NAME) or next(iter(ctl.S['jobs'].values()))
    assert j['state'] == 'pending', f"job {j['name']} {j['state']}: {j['reason']}"
    s = j['spec']
    BASE['gpu_mib'] = gpu_now()[0] if REC['gpu'] else 0.0
    BASE['mem_used_mib'], BASE['shm_mib'] = mem_used(), shm_used()
    REC.update(kind=s['kind'], cores=s['cores'], gpu_mem_gib_granted=s['gpu_mem_gib'], gpu_total_gib=gpu_gib, baseline=dict(BASE))
    ctl.start(j, s['cores'], s['gpu_mem_gib'])
    REC.update(status='running', start=j['start'], start_ist=ist(j['start']), deadline_ist=ist(j['deadline']), argv=j['argv'])
    try:
        env = dict(x.split('=', 1) for x in open(f"/proc/{j['pid']}/environ", 'rb').read().decode(errors='replace').split('\0') if '=' in x)
        REC['env_seen'] = {k: v for k, v in sorted(env.items()) if k.startswith('JOB_') or k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONPATH', 'PYTHONUNBUFFERED')}
        REC['kaggle_vars_seen'] = sorted(k for k in env if k.startswith('KAGGLE_'))
    except OSError as e:
        REC['env_seen'] = repr(e)
    say(f"start {NAME}: pid {j['pid']}, cores {s['cores']}, GPU {s['gpu_mem_gib']} GiB of {gpu_gib}, deadline {REC['deadline_ist']} IST; argv {json.dumps(j['argv'])}")
    stop_poll = threading.Event()
    th = threading.Thread(target=poller, args=(j['pid'], stop_poll), daemon=True)
    th.start()
    last = 0
    while j['state'] == 'running':
        t = time.time()
        ctl.reap(t)
        ctl.enforce(t)
        if t - last > 300:
            last = t
            say(f"running {(t - j['start']) / 60:.1f} min: peak GPU {PEAK['gpu_mib']:.0f} MiB (idle {BASE['gpu_mib']:.0f}), tree RSS {PEAK['rss_tree_mib']:.0f} MiB, "
                f"shm {PEAK['shm_mib']:.0f} MiB, {PEAK['procs']} processes")
        if t > stop + P['grace_s'] + 300:
            REC['hung'] = True
            break
        time.sleep(2)
    stop_poll.set()
    th.join(timeout=30)
    st = json.load(open(os.path.join(out, 'job_status.json'))) if os.path.exists(os.path.join(out, 'job_status.json')) else {}
    REC.update(status='ended', exit_code=st.get('exit_code', j.get('rc')), signal=st.get('signal'), minutes=st.get('minutes'), end_ist=st.get('end_ist'),
               peak_rss_mb_largest_process=st.get('peak_rss_mb'), leftover_processes_killed=st.get('leftover_processes_killed'), sha256=st.get('sha256'))
    try:
        REC['result'] = json.load(open(os.path.join(out, 'RESULT.json')))
    except (OSError, ValueError):
        REC['result'] = None


try:
    main()
except BaseException:
    REC['status'] = 'error'
    REC['error'] = traceback.format_exc()[-3000:]
    say('ERROR', REC['error'])
finally:
    job = PEAK['gpu_mib'] - BASE['gpu_mib'] if PEAK['gpu_mib'] else 0.0
    REC.update(peak_gpu_mib=round(PEAK['gpu_mib']), peak_gpu_mib_over_idle=round(job), peak_gpu_util=PEAK['gpu_util'], peak_rss_tree_mib=round(PEAK['rss_tree_mib']),
               peak_mem_used_delta_mib=round(PEAK['mem_used_mib']), peak_shm_mib=round(PEAK['shm_mib']), peak_shm_over_idle_mib=round(PEAK['shm_mib'] - BASE['shm_mib']),
               max_processes=PEAK['procs'], suggested_gpu_mem_gib=(-(-round(1.3 * job / 1024, 3) // 0.5) * 0.5) if job > 0 else 0.0,
               kernel_minutes=round((time.time() - T0) / 60, 1))
    out = os.path.join(WORK, 'runs', NAME)
    if os.path.isdir(out):
        files = [(os.path.relpath(os.path.join(r, f), out), os.path.getsize(os.path.join(r, f))) for r, _, fs in os.walk(out) for f in fs]
        REC['out_files'], REC['out_mib'] = len(files), round(sum(b for _, b in files) / 2 ** 20, 1)
        REC['out_largest'] = sorted(files, key=lambda x: -x[1])[:15]
        if os.path.exists(os.path.join(out, 'log.txt')):
            tail = open(os.path.join(out, 'log.txt'), 'rb').read()[-4000:].decode(errors='replace')
            REC['log_tail'] = tail[-1500:]
            print('----- JOB_OUT/log.txt (tail)\n' + tail, flush=True)
    if os.path.exists(os.path.join(CAMP, 'campaign.log')):
        shutil.copy(os.path.join(CAMP, 'campaign.log'), os.path.join(WORK, 'jobtest_campaign.log'))
    json.dump(REC, open(os.path.join(WORK, 'jobtest.json'), 'w'), indent=1, default=str)
    say('jobtest.json:', json.dumps({k: REC.get(k) for k in ('status', 'exit_code', 'signal', 'minutes', 'peak_gpu_mib_over_idle', 'suggested_gpu_mem_gib',
                                                              'peak_rss_mb_largest_process', 'peak_rss_tree_mib', 'peak_shm_over_idle_mib', 'out_mib', 'result')}, default=str))
'''


def substitute(cmd, rule):
    if '=>' not in rule:
        sys.exit(f'--arg-sub {rule!r}: expected OLD=>NEW')
    old, new = (x.split() for x in rule.split('=>', 1))
    if not old:
        return cmd + new
    for i in range(len(cmd) - len(old) + 1):
        if cmd[i:i + len(old)] == old:
            return cmd[:i] + new + cmd[i + len(old):]
    sys.exit(f'--arg-sub {rule!r}: {old} is not in cmd {cmd}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('job_dir'); ap.add_argument('kernel_dir')
    ap.add_argument('--slug'); ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--cpu', action='store_true'); ap.add_argument('--internet', action='store_true')
    ap.add_argument('--arg-sub', action='append', default=[]); ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--cores', type=int, default=0); ap.add_argument('--gpu-gib', type=float, default=0)
    ap.add_argument('--extra-dataset', action='append', default=[]); ap.add_argument('--needs-kernel', action='append', default=[])
    ap.add_argument('--bundle', default='your-username/casmi26-a100-bundle'); ap.add_argument('--no-bundle', action='store_true')
    ap.add_argument('--no-site', action='store_true')
    ap.add_argument('--grace-s', type=float, default=300); ap.add_argument('--poll-s', type=float, default=3)
    a = ap.parse_args()

    stale = module_copies.refusal([a.job_dir])
    if stale:
        sys.exit(stale)
    spec = json.load(open(os.path.join(a.job_dir, 'job.json'), encoding='utf8'))
    name = spec.get('name')
    cmd0 = list(spec.get('cmd') or [])
    cmd = cmd0
    for rule in a.arg_sub:
        cmd = substitute(cmd, rule)
    spec['cmd'] = cmd
    env = dict(spec.get('env') or {})
    for kv in a.env:
        k, v = kv.split('=', 1)
        env[k] = v
    if env:
        spec['env'] = env
    controller.Controller.validate(types.SimpleNamespace(cores_total=10 ** 6, gpu_total=0.0), spec, a.job_dir)
    used = set(re.findall(r'\{([A-Z]+)\}', ' '.join(cmd)))
    unknown = used - PLACEHOLDERS
    if unknown:
        print(f'WARNING: unknown placeholders {sorted(unknown)} stay as they are (the controller replaces only {sorted(PLACEHOLDERS)})')
    bundle = None if a.no_bundle else a.bundle
    if not bundle and used & {'BUNDLE', 'PKG', 'SITE'}:
        sys.exit(f'cmd uses {sorted(used & {"BUNDLE", "PKG", "SITE"})}: do not pass --no-bundle')
    if a.no_site and used & {'PKG', 'SITE'}:
        print('WARNING: --no-site but cmd uses {PKG}/{SITE}: they will be empty strings')
    datasets = sorted(set(spec.get('inputs') or []) | set(a.extra_dataset))
    for x in re.findall(r'\{INPUTS\}/([A-Za-z0-9_-]+)', ' '.join(cmd)):
        if x not in {d.split('/')[1] for d in datasets}:
            print(f'WARNING: cmd reads {{INPUTS}}/{x}, which is not among the inputs: add it to job.json inputs or --extra-dataset')
    needs_k = []
    for nk in a.needs_kernel:
        slug, need = nk.split('=', 1)
        assert controller.SLUG.fullmatch(slug), nk
        needs_k.append((slug, need))
    missing = [n for n in spec.get('needs') or [] if n not in {n for _, n in needs_k}]
    if missing:
        print(f'WARNING: needs {missing} have no --needs-kernel: {{ROOT}}/runs/<need> will not exist in the test')
    slug = a.slug or ('casmi26-jobtest-' + re.sub(r'[^a-z0-9-]+', '-', name.lower()))[:50]

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        tar.add(os.path.join(HERE, 'controller.py'), arcname='controller.py')
        for root, dirs, files in os.walk(a.job_dir):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            for f in sorted(files):
                if f.endswith('.pyc') or f == 'job.json' and root == a.job_dir:
                    continue
                p = os.path.join(root, f)
                tar.add(p, arcname='job/' + name + '/' + os.path.relpath(p, a.job_dir).replace(os.sep, '/'))
        data = json.dumps(spec, indent=1).encode()
        ti = tarfile.TarInfo('job/' + name + '/job.json')
        ti.size, ti.mtime = len(data), int(time.time())
        tar.addfile(ti, io.BytesIO(data))
    tar_b64 = base64.b64encode(buf.getvalue()).decode()
    if len(tar_b64) > 8e6:
        sys.exit(f'the job folder packs to {len(tar_b64) / 1e6:.1f} MB: move data files into a dataset (inputs) instead')
    P = dict(name=name, slug=slug, built_ist=time.strftime('%Y-%m-%d %H:%M', time.gmtime(time.time() + 19800)), minutes=a.minutes, cmd_orig=cmd0, cmd=cmd,
             arg_sub=a.arg_sub, env=env, cores=a.cores, gpu_gib=a.gpu_gib, bundle=bundle, site=not a.no_site, datasets=datasets,
             needs_kernels=needs_k, needs=spec.get('needs') or [], grace_s=a.grace_s, poll_s=a.poll_s)
    src = RUN.replace('@@PARAMS@@', base64.b64encode(json.dumps(P).encode()).decode()).replace('@@TAR@@', tar_b64)
    compile(src, 'jobtest.py', 'exec')
    os.makedirs(a.kernel_dir, exist_ok=True)
    open(os.path.join(a.kernel_dir, 'jobtest.py'), 'w', encoding='utf8', newline='\n').write(src)
    meta = {'id': f'your-username/{slug}', 'title': slug, 'code_file': 'jobtest.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': not a.cpu, 'enable_internet': a.internet, 'dataset_sources': sorted(set(datasets) | ({bundle} if bundle else set())),
            'competition_sources': [], 'kernel_sources': sorted({s for s, _ in needs_k}), 'model_sources': []}
    if os.path.exists(IMAGE_REF):
        meta['docker_image'] = json.load(open(IMAGE_REF))['docker_image']
    json.dump(meta, open(os.path.join(a.kernel_dir, 'kernel-metadata.json'), 'w'), indent=2)
    t = int(60 * a.minutes + a.grace_s + 1500)
    print(f'{a.kernel_dir}: job {name} ({spec["kind"]}), {a.minutes} min, {"CPU" if a.cpu else "GPU"} kernel your-username/{slug}; datasets {meta["dataset_sources"]}; '
          f'kernels {meta["kernel_sources"]}; packed {len(tar_b64) / 1e3:.0f} kB')
    print('cmd:', json.dumps(cmd))
    print(f'push: kaggle kernels push -p "{a.kernel_dir}"' + ('' if a.cpu else ' --accelerator NvidiaTeslaT4') + f' -t {t}')
    print(f'results: kaggle kernels output your-username/{slug} -p <dir> --file-pattern "jobtest|runs/{name}/(log.txt|RESULT.json|job_status.json)"')


if __name__ == '__main__':
    main()
