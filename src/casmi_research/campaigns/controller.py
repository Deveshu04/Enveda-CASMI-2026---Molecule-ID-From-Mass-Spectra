#!/usr/bin/env python
# Provenance: original.
"""Job controller of the A100 campaign: runs the jobs of CONTRACT.md until the slot's compute stop, then seals.

    python controller.py supervise --config <campaign dir>/config.json     restarts `run` if it dies, until the seal
    python controller.py run --config <campaign dir>/config.json           the scheduler itself
    python controller.py wrap <exit file> -- <argv>                        internal: one job, its exit code and peak RSS

Everything it does is logged to <campaign>/campaign.log; <campaign>/status.json is rewritten every tick for the monitor;
<campaign>/state.json lets a restarted controller adopt the jobs still running; <campaign>/final.json is the seal.
"""
import argparse, glob, hashlib, json, os, re, shutil, signal, subprocess, sys, tarfile, threading, time, traceback, uuid, zipfile

IST = 19800
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
SLUG = re.compile(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+')
SKIP = re.compile(r'\.(claim|part|lock)$|\.tmp\d*(\.|$)|^\.dl-')
GPU_LIMIT = 'maximum batch gpu session'
ENDED = ('ended', 'cancelled', 'blocked', 'expired', 'invalid', 'skipped')


def stamp(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(t + IST))


def clock(t):
    return time.strftime('%H:%M', time.gmtime(t + IST)) if t else '--:--'


def proc_start(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            s = f.read().rsplit(')', 1)[1].split()
        return '' if s[0] in 'ZX' else s[19]
    except (OSError, IndexError, TypeError):
        return ''


def alive(pid, start=None):
    s = proc_start(pid) if pid else ''
    return bool(s) and (not start or s == start)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tree(d):
    out = {}
    for root, dirs, files in os.walk(d):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            out[os.path.relpath(p, d).replace(os.sep, '/')] = p
    return out


def jdump(path, obj):
    tmp = f'{path}.part{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def wrap(argv):
    exit_file, cmd = argv[0], argv[argv.index('--') + 1:]
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: None)
    t0, rec = time.time(), {}
    try:
        p = subprocess.Popen(cmd)
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = rc = os.waitstatus_to_exitcode(status)
        import resource
        rec = dict(rc=rc, peak_rss_mb=round(max(ru.ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024, 1))
    except OSError as e:
        rec = dict(rc=127, error=repr(e)[:300])
    rec.update(start=round(t0, 1), end=round(time.time(), 1))
    jdump(exit_file, rec)
    return 0


class Kaggle:
    """The Kaggle CLI with HOME and KAGGLE_CONFIG_DIR set to an isolated folder and every other KAGGLE_* variable removed."""

    def __init__(self, home, python, log, keep=()):
        self.home, self.python, self.log = home, python, log
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_') or k in keep}
        if home:
            self.env.update(HOME=home, KAGGLE_CONFIG_DIR=os.path.join(home, '.kaggle'))
        self.env['PYTHONUTF8'] = '1'

    def __call__(self, *args, cwd=None, timeout=1800):
        try:
            r = subprocess.run([self.python, '-m', 'kaggle', *args], env=self.env, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)
            return r.returncode, (r.stdout + r.stderr)[-1500:]
        except subprocess.TimeoutExpired:
            return 124, 'timeout'
        except OSError as e:
            return 127, repr(e)

    def download(self, slug, dest, file=None, timeout=3600):
        os.makedirs(dest, exist_ok=True)
        rc, text = self('datasets', 'download', slug, '-p', dest, *(['-f', file] if file else ['--unzip']), timeout=timeout)
        for z in glob.glob(os.path.join(dest, '*.zip')):
            if rc == 0 and (file or len(os.listdir(dest)) == 1):
                with zipfile.ZipFile(z) as f:
                    f.extractall(dest)
                os.remove(z)
        return rc, text

    def upload(self, slug, folder, note, timeout=3600):
        cwd, base = os.path.split(os.path.abspath(folder))
        rc, text = self('datasets', 'version', '-p', base, '-m', note[:200], '--dir-mode', 'zip', cwd=cwd, timeout=timeout)
        if rc != 0:
            rc2, text2 = self('datasets', 'status', slug, timeout=300)
            if rc2 != 0:
                rc, text = self('datasets', 'create', '-p', base, '--dir-mode', 'zip', cwd=cwd, timeout=timeout)
                text = 'created: ' + text
        return rc, text

    def ready(self, slug, wait=900, poll=15):
        state, t0 = '', time.time()
        while time.time() - t0 < wait:
            time.sleep(poll)
            rc, text = self('datasets', 'status', slug, timeout=300)
            state = text.strip().splitlines()[-1] if text.strip() else ''
            if rc == 0 and 'ready' in state:
                return True, state
            if 'error' in state.lower() and 'ready' not in state:
                return False, state
        return False, state or 'not ready'


def pack(out, stage):
    """Upload folder for a job's OUT: the same tree (hard links, copies of files written in the last 2 minutes), sent with
    --dir-mode zip so that Kaggle keeps every folder under its own name. Returns [{path, bytes, sha256}]."""
    files = []
    for r, p in tree(out).items():
        if any(SKIP.search(x) for x in r.split('/')) or not os.path.isfile(p):
            continue
        dst = os.path.join(stage, *r.split('/'))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            if time.time() - os.path.getmtime(p) < 120:
                raise OSError('recently written: copied')
            os.link(p, dst)
        except OSError:
            shutil.copy2(p, dst)
        files.append(dict(path=r, bytes=os.path.getsize(dst), sha256=sha256(dst)))
    return files


class Controller:
    def __init__(self, cfg_path):
        self.cfg_path = os.path.abspath(cfg_path)
        c = self.cfg = json.load(open(self.cfg_path))
        self.root = c['root']
        self.dir = c.get('campaign_dir') or os.path.join(self.root, 'campaign')
        self.jobs_dir, self.runs, self.inputs = os.path.join(self.dir, 'jobs'), os.path.join(self.root, 'runs'), os.path.join(self.root, 'inputs')
        self.ship_dir, self.remote = os.path.join(self.dir, 'ship'), os.path.join(self.dir, 'remote')
        for d in (self.dir, self.jobs_dir, self.runs, self.inputs, self.ship_dir, os.path.join(self.dir, 'stage')):
            os.makedirs(d, exist_ok=True)
        self.py = c.get('python') or sys.executable
        self.lock = threading.RLock()
        self.logf = open(os.path.join(self.dir, 'campaign.log'), 'a')
        self.kg = Kaggle(c.get('kaggle_home'), self.py, self.log, c.get('kaggle_keep_env') or ()) if c.get('kaggle_home') else None
        self.cores_total, self.gpu_total = int(c.get('cores_total', 250)), float(c.get('gpu_gib') or 0)
        self.grace = float(c.get('kill_grace_s', 300))
        self.tick_s, self.retry_s, self.min_run = float(c.get('tick_s', 5)), float(c.get('retry_s', 60)), float(c.get('min_runtime_s', 300))
        self.input_timeout = float(c.get('input_timeout_s', 3 * 3600))
        self.procs, self.threads, self.seen = {}, {}, {}
        S = jload(os.path.join(self.dir, 'state.json'), None)
        self.S = S or dict(id=uuid.uuid4().hex[:12], started=time.time(), seq=0, jobs={}, ships={}, inputs={}, cancel=[], note='',
                           queue=dict(next_t=0, ok_t=0, fp='', err='', polls=0), record=dict(next_t=time.time() + 60 * min(10, float(c.get('record_every_min', 30))), ok_t=0, err='', n=0),
                           stop_override=0, errors=0, restarts=0)
        if S:
            self.S['restarts'] = S.get('restarts', 0) + 1
            for j in self.S['jobs'].values():
                j['inflight'] = False
            for s in self.S['ships'].values():
                if s['state'] == 'pushing':
                    s['state'] = 'waiting'
            for i in self.S['inputs'].values():
                if i['state'] == 'running':
                    i['state'] = 'retry'
            self.log(f"controller restarted (restart {self.S['restarts']}); adopting", sum(j['state'] == 'running' for j in self.S['jobs'].values()), 'running jobs')
        else:
            self.log(f"campaign {self.S['id']} starts: cores {self.cores_total}, GPU {self.gpu_total} GiB, compute stop {stamp(c['stop'])}, "
                     f"kill {stamp(c['kill'])}, uploads until {stamp(c['final_by'])}, slot end {stamp(c['end'])} IST; "
                     f"Kaggle {'on' if self.kg else 'OFF'}; config sha256 {sha256(self.cfg_path)}")

    # ---------------------------------------------------------------------------------------------------- basics --
    def log(self, *a):
        line = f'{stamp(time.time())} ' + ' '.join(str(x) for x in a)
        with self.lock:
            self.logf.write(line + '\n'); self.logf.flush()
        print(line, flush=True)

    def once(self, key, *a):
        if self.seen.get(key, 0) < time.time() - 1800:
            self.seen[key] = time.time()
            self.log(*a)

    def stop_t(self):
        return min(self.cfg['stop'], self.S['stop_override'] or float('inf'))

    def bg(self, key, fn, *args):
        th = self.threads.get(key)
        if th and th.is_alive():
            return False

        def run():
            try:
                fn(*args)
            except Exception:
                self.log(f'[{key}] crashed:', traceback.format_exc()[-1500:])
        self.threads[key] = th = threading.Thread(target=run, name=key, daemon=True)
        th.start()
        return True

    def busy(self, key):
        th = self.threads.get(key)
        return bool(th and th.is_alive())

    def save(self):
        with self.lock:
            jdump(os.path.join(self.dir, 'state.json'), self.S)

    # ----------------------------------------------------------------------------------------------- discovery --
    def sources(self):
        b = self.cfg.get('bundle', '')
        jobs = [os.path.join(b, d) for d in self.cfg.get('job_dirs', [])] + [os.path.join(self.remote, 'queue')]
        ships = [os.path.join(b, d) for d in self.cfg.get('ship_dirs', [])] + [os.path.join(self.remote, 'ship')]
        return jobs, ships

    def hashes(self, folder, argv=()):
        h = {r: sha256(p) for r, p in tree(folder).items()}
        for a in argv:
            if isinstance(a, str) and os.path.isfile(a) and not a.startswith(folder):
                h[a] = sha256(a)
        return h

    def validate(self, spec, folder):
        s = dict(spec)
        assert isinstance(s.get('name'), str) and NAME.fullmatch(s['name']), 'name'
        assert s.get('kind') in ('gpu', 'cpu'), 'kind must be "gpu" or "cpu"'
        s['cores'] = max(1, min(int(s.get('cores', 1)), self.cores_total))
        s['cores_min'] = max(1, min(int(s.get('cores_min', s['cores'])), s['cores']))
        s['gpu_mem_gib'] = float(s.get('gpu_mem_gib') or 0) if s['kind'] == 'gpu' else 0.0
        s['gpu_optional'] = bool(s.get('gpu_optional', False)) and s['kind'] == 'gpu'
        if s['kind'] == 'gpu':
            assert s['gpu_mem_gib'] > 0, 'gpu_mem_gib must be > 0 for a gpu job'
            if self.gpu_total:
                s['gpu_mem_gib'] = min(s['gpu_mem_gib'], self.gpu_total)
        s['needs'] = list(s.get('needs') or [])
        assert all(isinstance(n, str) for n in s['needs']), 'needs'
        assert isinstance(s.get('cmd'), list) and s['cmd'] and all(isinstance(x, str) for x in s['cmd']), 'cmd must be a list of strings'
        s['inputs'] = list(s.get('inputs') or [])
        assert all(SLUG.fullmatch(x) for x in s['inputs']), 'inputs must be owner/slug'
        assert s.get('upload') in (None, '') or SLUG.fullmatch(s['upload']), 'upload must be owner/slug or null'
        s['upload'] = s.get('upload') or None
        s['upload_every_min'] = float(s.get('upload_every_min') or 0)
        s['priority'] = float(s.get('priority') or 0)
        s['env'] = {str(k): str(v) for k, v in (s.get('env') or {}).items()}
        if s.get('stop_by'):
            hh, mm = (int(x) for x in s['stop_by'].split(':'))
            assert 0 <= hh < 24 and 0 <= mm < 60, 'stop_by'
        return s

    def deadline(self, spec):
        d = self.stop_t()
        if spec.get('stop_by'):
            hh, mm = (int(x) for x in spec['stop_by'].split(':'))
            base = self.S['started'] + IST
            t = base - base % 86400 + hh * 3600 + mm * 60 - IST
            if t < self.S['started'] - 3600:
                t += 86400
            d = min(d, t)
        return d

    def discover(self):
        jsrc, ssrc = self.sources()
        for base in jsrc:
            for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
                folder = os.path.join(base, name)
                if not os.path.isfile(os.path.join(folder, 'job.json')):
                    continue
                spec = jload(os.path.join(folder, 'job.json'))
                jname = spec.get('name') if isinstance(spec, dict) else None
                key = jname if isinstance(jname, str) and NAME.fullmatch(jname) else f'invalid:{base}:{name}'
                if key in self.S['jobs']:
                    if self.S['jobs'][key]['src'] != folder:
                        self.once(f'dup:{folder}', f'job {key} from {folder} ignored: that name is already known (from {self.S["jobs"][key]["src"]})')
                    continue
                self.register(key, spec, folder)
        for base in ssrc:
            for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
                folder = os.path.join(base, name)
                if name in self.S['ships'] or not os.path.isfile(os.path.join(folder, 'ship.json')):
                    continue
                spec = jload(os.path.join(folder, 'ship.json'), {}) or {}
                dst = os.path.join(self.ship_dir, name)
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(folder, dst)
                h = self.hashes(dst)
                ok = isinstance(spec.get('needs'), str) and os.path.isfile(os.path.join(dst, 'kernel-metadata.json'))
                self.S['ships'][name] = dict(name=name, src=folder, dir=dst, needs=spec.get('needs'), require_pass=spec.get('require_pass', True) is not False,
                                             state='waiting' if ok else 'invalid', reason='' if ok else 'ship.json needs a "needs" job and the folder a kernel-metadata.json',
                                             sha256=h, tries=0, next_t=0, result='', require_files=spec.get('require_files') or {})
                self.log(f'ship {name} registered from {folder} (needs {spec.get("needs")}):', 'ok' if ok else 'INVALID', json.dumps(h))

    def register(self, key, spec, folder):
        S = self.S
        S['seq'] += 1
        j = dict(name=key, seq=S['seq'], src=folder, dir=os.path.join(self.jobs_dir, key), state='pending', reason='', spec={}, sha256={},
                 grant=dict(cores=0, gpu=0.0), held=None, pid=0, pst='', start=0, end=0, rc=None, signal='', term_t=0, kill_t=0, deadline=0,
                 inflight=False, cancelled=False, up=dict(ok=0, fail=0, ok_t=0, try_t=0, next_t=0, err='', files=0, sig=''),
                 final=None, final_tries=0, final_next_t=0, registered=time.time())
        S['jobs'][key] = j
        if os.path.exists(os.path.join(self.runs, key, 'job_status.json')):
            j.update(state='skipped', reason=f'already ran ({self.runs}/{key}/job_status.json exists)')
            self.log(f'job {key} skipped: it already ran'); return
        try:
            assert isinstance(spec, dict), 'job.json is not an object'
            j['spec'] = self.validate(spec, folder)
        except Exception as e:
            j.update(state='invalid', reason=f'job.json: {e}')
            self.log(f'job {key} from {folder} INVALID: {e}'); return
        try:
            shutil.rmtree(j['dir'], ignore_errors=True)
            shutil.copytree(folder, j['dir'])
            j['sha256'] = self.hashes(j['dir'], self.argv(j))
        except Exception as e:
            j.update(state='invalid', reason=f'copy failed: {e!r}'[:300])
            self.log(f'job {key} from {folder} INVALID: {e!r}'); return
        s = j['spec']
        self.log(f"job {key} registered from {folder}: {s['kind']}, cores {s['cores_min']}-{s['cores']}, GPU {s['gpu_mem_gib']} GiB"
                 f"{' (optional)' if s['gpu_optional'] else ''}, priority {s['priority']}, needs {s['needs']}, inputs {s['inputs']}, "
                 f"upload {s['upload']} every {s['upload_every_min']} min; sha256 {json.dumps(j['sha256'])}")

    def argv(self, j):
        sub = dict(ROOT=self.root, OUT=os.path.join(self.runs, j['name']), BUNDLE=self.cfg.get('bundle', ''), PKG=self.cfg.get('pkg', ''),
                   SITE=self.cfg.get('site', ''), INPUTS=self.inputs, JOBS=self.jobs_dir, PY=self.py)
        out = []
        for a in j['spec']['cmd']:
            for k, v in sub.items():
                a = a.replace('{' + k + '}', v)
            out.append(a)
        if out[0] in ('python', 'python3'):
            out[0] = self.py
        return out

    # ---------------------------------------------------------------------------------------------- remote queue --
    def poll(self):
        q = self.S['queue']
        tmp = os.path.join(self.dir, f'.dl-remote-{int(time.time())}')
        rc, text = self.kg.download(self.cfg['control_dataset'], tmp, timeout=900)
        with self.lock:
            q['polls'] += 1
        if rc != 0:
            shutil.rmtree(tmp, ignore_errors=True)
            with self.lock:
                q.update(err=text[-300:], next_t=time.time() + 5 * self.retry_s)
            self.once('pollfail', 'queue poll failed:', text[-300:].replace('\n', ' '))
            return
        for z in glob.glob(os.path.join(tmp, '*.zip')) + glob.glob(os.path.join(tmp, '*.tar')):
            d = z[:-4]
            if not os.path.isdir(d):
                (zipfile.ZipFile(z).extractall(d) if z.endswith('.zip') else tarfile.open(z).extractall(d))
            os.remove(z)
        files = {r: sha256(p) for r, p in tree(tmp).items()}
        fp = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        ctl = jload(os.path.join(tmp, 'control.json'), {}) or {}
        with self.lock:
            if fp != q['fp']:
                self.log(f'control dataset version {fp[:16]} ({len(files)} files):', json.dumps(files))
            old = self.remote + '.old'
            shutil.rmtree(old, ignore_errors=True)
            if os.path.isdir(self.remote):
                os.replace(self.remote, old)
            os.replace(tmp, self.remote)
            shutil.rmtree(old, ignore_errors=True)
            q.update(fp=fp, ok_t=time.time(), err='', next_t=time.time() + 60 * float(self.cfg.get('poll_min', 15)))
            cancel = sorted({str(x) for x in ctl.get('cancel') or []})
            if cancel != self.S['cancel'] or ctl.get('note', '') != self.S['note']:
                self.log('control.json: cancel', cancel, 'note', repr(ctl.get('note', '')))
            self.S['cancel'], self.S['note'] = cancel, str(ctl.get('note', ''))
            if ctl.get('end_now') and not self.S['stop_override']:
                self.S['stop_override'] = time.time()
                self.log('control.json asks to end now: compute stops')

    # --------------------------------------------------------------------------------------------------- inputs --
    def fetch(self, slug):
        rec = self.S['inputs'][slug]
        dest = os.path.join(self.inputs, slug.split('/')[1])
        tmp = os.path.join(self.inputs, f'.dl-{slug.split("/")[1]}-{int(time.time())}')
        mount = (self.cfg.get('input_mounts') or {}).get(slug)
        try:
            if mount:
                os.symlink(mount, tmp)
                rc, text = (0, '') if os.path.isdir(mount) else (1, f'input_mounts: {mount} is not a folder')
            else:
                rc, text = self.kg.download(slug, tmp, timeout=self.input_timeout)
        except Exception as e:
            rc, text = 1, repr(e)
        n = len(tree(tmp)) if os.path.isdir(tmp) else 0
        with self.lock:
            rec['tries'] += 1
        if rc != 0 or n == 0:
            if os.path.islink(tmp):
                os.remove(tmp)
            shutil.rmtree(tmp, ignore_errors=True)
            with self.lock:
                rec.update(state='retry', err=text[-300:], next_t=time.time() + min(self.retry_s * 2 ** rec['tries'], 15 * self.retry_s))
            self.log(f'input {slug}: download failed (try {rec["tries"]}), retry at {clock(rec["next_t"])}:', text[-300:].replace('\n', ' '))
            return
        files = {r: sha256(p) for r, p in tree(tmp).items()}
        if os.path.islink(dest):
            os.remove(dest)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
        with self.lock:
            rec.update(state='ok', files=len(files), bytes=sum(os.path.getsize(os.path.join(dest, r)) for r in files), t=time.time(), err='')
        jdump(os.path.join(self.dir, f'input-{slug.split("/")[1]}.json'), dict(slug=slug, t=time.time(), files=files, mount=mount))
        self.log(f'input {slug}: {len(files)} files, {rec["bytes"] / 1e6:.1f} MB in {dest}' + (f' (linked to the mount {mount})' if mount else '')
                 + f'; sha256 in input-{slug.split("/")[1]}.json')

    def inputs_ready(self, j):
        return all(self.S['inputs'].get(s, {}).get('state') == 'ok' for s in j['spec']['inputs'])

    def prefetch(self, t):
        for j in self.S['jobs'].values():
            if j['state'] != 'pending':
                continue
            for slug in j['spec']['inputs']:
                rec = self.S['inputs'].setdefault(slug, dict(state='new', tries=0, next_t=0, err='', files=0))
                if rec['state'] in ('new', 'retry') and t >= rec['next_t'] and (self.kg or slug in (self.cfg.get('input_mounts') or {})):
                    if self.bg(f'in:{slug}', self.fetch, slug):
                        rec['state'] = 'running'
                elif rec['state'] == 'new' and not self.kg:
                    rec.update(state='offline', err='no Kaggle access')

    # ------------------------------------------------------------------------------------------------- processes --
    def tagged(self, name):
        tag, out = f'JOB_TAG={self.S["id"]}:{name}'.encode(), []
        for d in os.listdir('/proc'):
            if d.isdigit() and int(d) != os.getpid():
                try:
                    with open(f'/proc/{d}/environ', 'rb') as f:
                        if tag in f.read().split(b'\0'):
                            out.append(int(d))
                except OSError:
                    pass
        return out

    def signal_job(self, j, sig, wrapper=True):
        """sig to the job's process group (the wrapper ignores SIGTERM) and to its processes that left the group; with
        wrapper=False the wrapper survives a SIGKILL so that it records the exit code and the peak RSS."""
        pids = []
        for d in os.listdir('/proc'):
            try:
                if d.isdigit() and int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[2]) == j['pid']:
                    pids.append(int(d))
            except (OSError, IndexError, ValueError):
                pass
        pids = [p for p in pids if wrapper or p != j['pid']]
        pids += [p for p in self.tagged(j['name']) if p not in pids and p != j['pid']]
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        return len(pids)

    def start(self, j, cores, gpu):
        s, name = j['spec'], j['name']
        out = os.path.join(self.runs, name)
        os.makedirs(out, exist_ok=True)
        dl = self.deadline(s)
        env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
        env.update(JOB_NAME=name, JOB_OUT=out, JOB_DEADLINE=str(int(dl)), JOB_CORES=str(cores), JOB_GPU_MEM_GIB=str(gpu),
                   JOB_GPU_TOTAL_GIB=str(self.gpu_total), JOB_TAG=f'{self.S["id"]}:{name}', JOB_ROOT=self.root, JOB_INPUTS=self.inputs,
                   JOB_JOBS=self.jobs_dir, JOB_BUNDLE=self.cfg.get('bundle', ''), JOB_PKG=self.cfg.get('pkg', ''), JOB_SITE=self.cfg.get('site', ''),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1',
                   PYTHONPATH=os.pathsep.join(x for x in (self.cfg.get('site', ''), os.environ.get('PYTHONPATH', '')) if x))
        if s['kind'] == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        elif self.cfg.get('cuda_visible_devices') is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(self.cfg['cuda_visible_devices'])
        env.update(s['env'])
        argv = self.argv(j)
        exit_file = os.path.join(out, '.exit.json')
        for f in (exit_file, os.path.join(out, 'held.json')):
            if os.path.exists(f):
                os.remove(f)
        jdump(os.path.join(out, 'grant.json'), dict(cores=cores, gpu_mem_gib=gpu, t=time.time()))
        log = open(os.path.join(out, 'log.txt'), 'ab')
        log.write(f'=== {stamp(time.time())} IST controller starts {json.dumps(argv)} cores {cores} GPU {gpu} GiB deadline {stamp(dl)}\n'.encode())
        log.flush()
        p = subprocess.Popen([self.py, os.path.abspath(__file__), 'wrap', exit_file, '--'] + argv, cwd=j['dir'], env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        self.procs[name] = p
        elastic = s['cores_min'] < s['cores'] or s['gpu_optional']
        j.update(state='running', pid=p.pid, pst=proc_start(p.pid), start=time.time(), deadline=dl, grant=dict(cores=cores, gpu=gpu),
                 held=dict(cores=cores, gpu_mem_gib=gpu) if elastic else None, argv=argv)
        j['up']['next_t'] = time.time() + 60 * s['upload_every_min'] if s['upload_every_min'] else 0
        self.log(f'start {name}: pid {p.pid}, cores {cores}, GPU {gpu} GiB, deadline {stamp(dl)} IST; argv {json.dumps(argv)}')

    def reap(self, t):
        for name, j in self.S['jobs'].items():
            if j['state'] != 'running':
                continue
            p = self.procs.get(name)
            if p is not None and p.poll() is None:
                continue
            if p is None and alive(j['pid'], j['pst']):
                continue
            out = os.path.join(self.runs, name)
            ex = jload(os.path.join(out, '.exit.json'), {}) or {}
            rc = ex.get('rc', p.returncode if p is not None and p.returncode not in (None, 0) else -9)
            left = self.tagged(name)
            for pid in left:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            self.procs.pop(name, None)
            j.update(state='ended', rc=rc, end=time.time(), held=None)
            if j['cancelled'] and not j['signal']:
                j['signal'] = 'cancel'
            st = dict(name=name, exit_code=rc, signal=j['signal'] or None, start=j['start'], end=j['end'], start_ist=stamp(j['start']),
                      end_ist=stamp(j['end']), minutes=round((j['end'] - j['start']) / 60, 1), peak_rss_mb=ex.get('peak_rss_mb'),
                      cores=j['grant']['cores'], gpu_mem_gib=j['grant']['gpu'], deadline=j['deadline'], argv=j.get('argv'), sha256=j['sha256'],
                      leftover_processes_killed=len(left), campaign=self.S['id'])
            jdump(os.path.join(out, 'job_status.json'), st)
            j['final'] = 'pending' if j['spec']['upload'] else 'none'
            tail = ''
            try:
                with open(os.path.join(out, 'log.txt'), 'rb') as f:
                    f.seek(max(0, os.path.getsize(os.path.join(out, 'log.txt')) - 400))
                    tail = f.read().decode(errors='replace').strip().splitlines()[-1][:200]
            except (OSError, IndexError):
                pass
            j['reason'] = tail if rc != 0 else ''
            self.log(f'end {name}: exit {rc}{" (" + j["signal"] + ")" if j["signal"] else ""} after {st["minutes"]} min, peak RSS {st["peak_rss_mb"]} MB'
                     + (f'; {len(left)} leftover processes killed' if left else '') + (f'; last line: {tail}' if rc != 0 else ''))

    def enforce(self, t):
        cancel = set(self.S['cancel'])
        for name, j in self.S['jobs'].items():
            if j['state'] == 'pending' and name in cancel:
                j.update(state='cancelled', cancelled=True, reason='cancelled by control.json')
                self.log(f'{name} cancelled before it started')
            if j['state'] != 'running':
                continue
            j['deadline'] = min(j['deadline'], self.stop_t())
            if not j['term_t'] and (name in cancel or t >= j['deadline']):
                j['signal'] = 'cancel' if name in cancel else ('global stop' if j['deadline'] >= self.stop_t() else 'deadline')
                j['cancelled'] = name in cancel
                j['term_t'] = t
                self.signal_job(j, signal.SIGTERM)
                self.log(f'SIGTERM {name} ({j["signal"]}); SIGKILL at {clock(t + self.grace)} if still running')
            elif j['term_t'] and not j['kill_t'] and t >= j['term_t'] + self.grace:
                j['kill_t'] = t
                n = self.signal_job(j, signal.SIGKILL, wrapper=False)
                self.log(f'SIGKILL {name}: still running {self.grace:.0f} s after SIGTERM ({n} processes)')
            elif j['kill_t'] and t >= j['kill_t'] + 20 and not j.get('kill2_t'):
                j['kill2_t'] = t
                self.signal_job(j, signal.SIGKILL)
                self.log(f'SIGKILL {name} including its wrapper')

    # ------------------------------------------------------------------------------------------------ scheduling --
    def holding(self, j):
        h = j['held']
        g = j['grant']
        if h is None:
            return g['cores'], g['gpu']
        return max(g['cores'], h.get('cores', g['cores'])), max(g['gpu'], h.get('gpu_mem_gib', g['gpu']))

    def free(self):
        c = g = 0
        for j in self.S['jobs'].values():
            if j['state'] == 'running':
                if j['spec']['cores_min'] < j['spec']['cores'] or j['spec']['gpu_optional']:
                    h = jload(os.path.join(self.runs, j['name'], 'held.json'))
                    j['held'] = h if isinstance(h, dict) else j['held']
                hc, hg = self.holding(j)
                c, g = c + hc, g + hg
        return self.cores_total - c, self.gpu_total - g

    def regrant(self, j, cores, gpu, why):
        if (cores, gpu) != (j['grant']['cores'], j['grant']['gpu']):
            self.log(f'grant {j["name"]}: cores {j["grant"]["cores"]} -> {cores}, GPU {j["grant"]["gpu"]} -> {gpu} GiB ({why})')
            j['grant'] = dict(cores=cores, gpu=gpu)
            jdump(os.path.join(self.runs, j['name'], 'grant.json'), dict(cores=cores, gpu_mem_gib=gpu, t=time.time()))

    def deps(self, j):
        st = 'ok'
        for n in j['spec']['needs']:
            d = self.S['jobs'].get(n)
            if d is None or d['state'] in ('pending', 'running'):
                st = 'wait' if st == 'ok' else st
            elif d['state'] != 'ended' or d['rc'] != 0 or d['cancelled']:
                return 'fail', n
        return st, None

    def schedule(self, t):
        stop = self.stop_t()
        if t < self.S['started'] + float(self.cfg.get('start_gate_s', 900)) and any(
                self.S['inputs'].get(i, {}).get('state') in (None, 'new', 'running') for j in self.S['jobs'].values() if j['state'] == 'pending'
                and j['seq'] <= self.S.get('initial_jobs', 0) for i in j['spec']['inputs']):
            return
        cands = []
        for j in self.S['jobs'].values():
            if j['state'] != 'pending':
                continue
            d, bad = self.deps(j)
            if d == 'fail':
                j.update(state='blocked', reason=f'needs {bad}, which did not finish with exit code 0')
                self.log(f'{j["name"]} will not run: {j["reason"]}')
            elif t > self.deadline(j['spec']) - self.min_run or t >= stop:
                j.update(state='expired', reason=f'deadline {stamp(self.deadline(j["spec"]))} passed before it could start')
                self.log(f'{j["name"]} expired: {j["reason"]}')
            elif d == 'ok':
                cands.append(j)
        cands.sort(key=lambda j: (-j['spec']['priority'], j['seq']))
        fc, fg = self.free()
        rc_, rg = 0, 0.0
        waiting = []
        for j in cands:
            if not self.inputs_ready(j):
                continue
            s = j['spec']
            nc, ng = s['cores_min'], (0.0 if s['gpu_optional'] else s['gpu_mem_gib'])
            if nc <= fc - rc_ and (ng == 0 or ng <= fg - rg + 1e-9):
                c = min(s['cores'], fc - rc_)
                g = s['gpu_mem_gib'] if s['kind'] == 'gpu' and s['gpu_mem_gib'] <= fg - rg + 1e-9 and (not s['gpu_optional'] or not waiting) else 0.0
                try:
                    self.start(j, c, g)
                    fc, fg = fc - c, fg - g
                except Exception:
                    j.update(state='ended', rc=127, start=time.time(), end=time.time(), final='none', reason=f'could not start: {traceback.format_exc()[-200:]}')
                    self.log(f'{j["name"]} could not start:', traceback.format_exc()[-800:])
            else:
                waiting.append(j)
                self.yield_for(j, nc - (fc - rc_), ng - (fg - rg) if ng else 0.0)
                rc_, rg = rc_ + nc, rg + ng
        if not waiting:
            self.grow(fc, fg)

    def yield_for(self, w, short_c, short_g):
        if short_c <= 0 and short_g <= 1e-9:
            return
        donors = sorted((j for j in self.S['jobs'].values() if j['state'] == 'running' and not j['term_t']
                         and j['spec']['priority'] < w['spec']['priority']), key=lambda j: (j['spec']['priority'], -j['seq']))
        for j in donors:
            s, g = j['spec'], j['grant']
            c2, g2 = g['cores'], g['gpu']
            if short_c > 0 and g['cores'] > s['cores_min']:
                c2 = max(s['cores_min'], g['cores'] - short_c)
                short_c -= g['cores'] - c2
            if short_g > 1e-9 and s['gpu_optional'] and g['gpu'] > 0:
                g2, short_g = 0.0, short_g - g['gpu']
            self.regrant(j, c2, g2, f'yield to {w["name"]}')

    def grow(self, fc, fg):
        for j in sorted((j for j in self.S['jobs'].values() if j['state'] == 'running' and not j['term_t']),
                        key=lambda j: (-j['spec']['priority'], j['seq'])):
            s, g = j['spec'], j['grant']
            c2 = g['cores'] + max(0, min(s['cores'] - g['cores'], fc)) if s['cores_min'] < s['cores'] else g['cores']
            g2 = s['gpu_mem_gib'] if s['gpu_optional'] and g['gpu'] == 0 and s['gpu_mem_gib'] <= fg + 1e-9 else g['gpu']
            if (c2, g2) != (g['cores'], g['gpu']):
                fc, fg = fc - (c2 - g['cores']), fg - (g2 - g['gpu'])
                self.regrant(j, c2, g2, 'free resources')

    # --------------------------------------------------------------------------------------------------- uploads --
    def signature(self, out):
        n, size, mt = 0, 0, 0.0
        for r, p in tree(out).items():
            if SKIP.search(os.path.basename(r)) or r in ('held.json', 'grant.json'):
                continue
            try:
                st = os.stat(p)
            except OSError:
                continue
            n, size, mt = n + 1, size + st.st_size, max(mt, st.st_mtime)
        return f'{n}:{size}:{mt:.0f}'

    def floor(self, j):
        s = j['spec']
        f = j['up']['files']
        if s['upload'] in s['inputs']:
            f = max(f, self.S['inputs'].get(s['upload'], {}).get('files', 0))
        return f

    def upload(self, name, final):
        j = self.S['jobs'][name]
        s, up = j['spec'], j['up']
        out = os.path.join(self.runs, name)
        stage = os.path.join(self.dir, 'stage', name)
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage)
        t0, sig = time.time(), self.signature(out)
        try:
            files = pack(out, stage)
            n = len(files)
            if n < self.floor(j):
                with self.lock:
                    up.update(err=f'refused: {n} files, fewer than the {self.floor(j)} already saved', try_t=t0, fail=up['fail'] + 1)
                    if final:
                        j['final_tries'] += 1
                        j['final_next_t'] = time.time() + 10 * self.retry_s
                        if j['final_tries'] >= 3:
                            j['final'] = 'refused'
                self.log(f'upload {name} REFUSED: {n} files would replace {self.floor(j)} saved files of {s["upload"]}')
                return
            uid = uuid.uuid4().hex
            note = f'{name} {"final" if final else "periodic"} {stamp(t0)} IST, {n} files, campaign {self.S["id"]}'
            jdump(os.path.join(stage, '_upload.json'), dict(id=uid, job=name, final=final, t=t0, time_ist=stamp(t0), campaign=self.S['id'],
                                                            files=files, rc=j['rc'], state=j['state']))
            title = ('CASMI26 ' + s['upload'].split('/')[1])[:50]
            jdump(os.path.join(stage, 'dataset-metadata.json'), dict(title=title if len(title) >= 6 else title + ' data', id=s['upload'],
                                                                    licenses=[dict(name='other')]))
            nbytes = sum(f['bytes'] for f in files)
            rc, text = self.kg.upload(s['upload'], stage, note)
            ok, state = False, ''
            if rc == 0:
                ok, state = self.kg.ready(s['upload'], poll=self.cfg.get('ready_poll_s', 15))
                if ok:
                    back = os.path.join(stage, '.dl-readback')
                    self.kg.download(s['upload'], back, file='_upload.json', timeout=600)
                    ok = (jload(os.path.join(back, '_upload.json'), {}) or {}).get('id') == uid
                    state = 'read back' if ok else 'read-back mismatch'
            with self.lock:
                up['try_t'] = t0
                if ok:
                    up.update(ok=up['ok'] + 1, ok_t=time.time(), err='', files=max(up['files'], n), sig=sig,
                              largest=sorted({f['path'] for f in sorted(files, key=lambda f: -f['bytes'])[:3]} | {f['path'] for f in files if f['path'].endswith('.pt')}))
                    if final:
                        j['final'] = 'ok'
                else:
                    up.update(fail=up['fail'] + 1, err=(state or text)[-300:])
                    if final:
                        j['final_tries'] += 1
                        j['final_next_t'] = time.time() + min(self.retry_s * 2 ** j['final_tries'], 10 * self.retry_s)
            self.log(f'upload {name} -> {s["upload"]} ({"final" if final else "periodic"}): {"OK, read back" if ok else "FAILED"}, {n} files, '
                     f'{nbytes / 1e6:.1f} MB, {time.time() - t0:.0f} s' + ('' if ok else f'; {(state or text)[-300:]}'.replace('\n', ' ')))
            if ok:
                key = [f for f in files if f['path'].endswith('.pt')][:10] + sorted(files, key=lambda f: -f['bytes'])[:3]
                self.log(f'uploaded {name} sha256:', json.dumps({f['path']: f['sha256'] for f in key}))
        except Exception as e:
            with self.lock:
                up.update(fail=up['fail'] + 1, err=repr(e)[-300:], try_t=t0)
                if final:
                    j['final_tries'] += 1
                    j['final_next_t'] = time.time() + min(self.retry_s * 2 ** j['final_tries'], 10 * self.retry_s)
            self.log(f'upload {name} FAILED while packing: {traceback.format_exc()[-600:]}')
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def uploads(self, t):
        if not self.kg:
            for j in self.S['jobs'].values():
                if j['state'] == 'ended' and j['final'] == 'pending':
                    j['final'] = 'offline'
            return
        for name, j in self.S['jobs'].items():
            s, up = j['spec'], j['up']
            if not s or not s.get('upload') or self.busy(f'up:{name}'):
                continue
            if j['state'] == 'running' and s['upload_every_min'] and t >= up['next_t']:
                up['next_t'] = t + 60 * s['upload_every_min']
                if self.signature(os.path.join(self.runs, name)) != up['sig']:
                    self.bg(f'up:{name}', self.upload, name, False)
            elif j['state'] == 'ended' and j['final'] == 'pending' and t >= j['final_next_t']:
                if t > self.cfg['end'] - 240:
                    j['final'] = 'failed'
                    self.log(f'final upload of {name} abandoned: the slot ends'); continue
                self.bg(f'up:{name}', self.upload, name, True)

    # ------------------------------------------------------------------------------------------------------ ship --
    def listing(self, slug):
        names, token = set(), None
        for _ in range(20):
            rc, text = self.kg('datasets', 'files', slug, '--page-size', '200', *(['--page-token', token] if token else []), timeout=600)
            if rc != 0:
                return None
            token = None
            for line in text.splitlines():
                if line.startswith('Next Page Token = '):
                    token = line.split('=', 1)[1].strip()
                elif line.strip() and not line.startswith(('name ', '---')):
                    names.add(line.split()[0])
            if not token:
                break
        return names

    def chain(self, name, seen=None):
        seen = seen if seen is not None else []
        j = self.S['jobs'].get(name)
        if j and name not in seen:
            seen.append(name)
            for n in j['spec'].get('needs', []):
                self.chain(n, seen)
        return seen

    def ship(self, name):
        s = self.S['ships'][name]
        want = {}
        for n in self.chain(s['needs']):
            j = self.S['jobs'][n]
            if j['spec'].get('upload'):
                want.setdefault(j['spec']['upload'], set()).update(j['up'].get('largest') or [])
        for slug, paths in (s.get('require_files') or {}).items():
            want.setdefault(slug, set()).update(paths)
        t_end = min(time.time() + 1800, self.cfg['end'] - 300)
        while True:
            missing = {}
            for slug, paths in want.items():
                names = self.listing(slug)
                miss = sorted(paths - names) if names is not None else ['(listing failed)']
                if miss:
                    missing[slug] = miss
            if not missing:
                break
            if time.time() > t_end:
                with self.lock:
                    s.update(state='failed', reason=f'files not listed: {json.dumps(missing)[:200]}', t=time.time())
                self.log(f'ship {name}: NOT pushed, these files never appeared in the dataset listings: {json.dumps(missing)}')
                return
            self.once(f'ship-list-{name}', f'ship {name}: waiting for the dataset listings to show {json.dumps(missing)}')
            time.sleep(float(self.cfg.get('ship_retry_s', 60)))
        self.log(f'ship {name}: dataset listings verified: {json.dumps({k: sorted(v) for k, v in want.items()})}')
        stage = os.path.join(self.dir, 'stage', f'ship-{name}')
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(s['dir'], stage)
        os.remove(os.path.join(stage, 'ship.json'))
        t_end = min(time.time() + 3600, self.cfg['end'] - 300)
        tries = 0
        while True:
            tries += 1
            rc, text = self.kg('kernels', 'push', '-p', stage, timeout=900)
            if rc == 0 and 'error' not in text.lower():
                with self.lock:
                    s.update(state='pushed', result=text[-400:], t=time.time())
                self.log(f'ship {name}: kernels push OK: {text[-300:]}'.replace('\n', ' '))
                break
            gpu_busy = GPU_LIMIT in text.lower()
            if time.time() > t_end or (not gpu_busy and tries >= 4):
                with self.lock:
                    s.update(state='failed', reason=text[-200:], result=text[-400:], t=time.time())
                self.log(f'ship {name}: push FAILED after {tries} tries: {text[-300:]}'.replace('\n', ' '))
                break
            self.once(f'ship-{name}-{gpu_busy}', f'ship {name}: push failed ({"GPU session limit, retry every 60 s" if gpu_busy else "retry"}): {text[-200:]}'.replace('\n', ' '))
            time.sleep(float(self.cfg.get('ship_retry_s', 60)) * (1 if gpu_busy else 2 * tries))
        shutil.rmtree(stage, ignore_errors=True)

    def ships(self, t):
        for name, s in self.S['ships'].items():
            if s['state'] != 'waiting':
                continue
            j = self.S['jobs'].get(s['needs'])
            if j is None or j['state'] in ('pending', 'running'):
                continue
            ups = [self.S['jobs'][n] for n in self.chain(s['needs']) if self.S['jobs'][n]['spec'].get('upload')]
            if j['state'] != 'ended':
                s.update(state='skipped', reason=f'{s["needs"]} {j["state"]}')
            elif any(u['final'] in ('pending', None) for u in ups):
                continue
            elif any(u['final'] != 'ok' for u in ups):
                s.update(state='skipped', reason='final upload not saved: ' + ', '.join(f'{u["name"]} {u["final"]}' for u in ups if u['final'] != 'ok'))
            else:
                res = jload(os.path.join(self.runs, s['needs'], 'RESULT.json'))
                passed = isinstance(res, dict) and res.get('pass') is True and j['rc'] == 0
                if s['require_pass'] and not passed:
                    s.update(state='not shipped', reason=f'exit {j["rc"]}, RESULT.json pass = {res.get("pass") if isinstance(res, dict) else "missing"}')
                elif not self.kg:
                    s.update(state='skipped', reason='no Kaggle access')
                else:
                    s['state'] = 'pushing'
                    self.bg(f'ship:{name}', self.ship, name)
                    continue
            self.log(f'ship {name}: {s["state"]} ({s.get("reason", "")})')

    # ------------------------------------------------------------------------------------------- status, record --
    def status(self, t, phase):
        fc, fg = self.free()
        gl = ''
        try:
            with open(os.path.join(self.dir, 'gpu_log.csv'), 'rb') as f:
                f.seek(max(0, os.path.getsize(os.path.join(self.dir, 'gpu_log.csv')) - 300))
                gl = f.read().decode(errors='replace').strip().splitlines()[-1]
        except (OSError, IndexError):
            pass
        rows = []
        for j in sorted(self.S['jobs'].values(), key=lambda j: j['seq']):
            s, up = j['spec'] or {}, j['up']
            hc, hg = self.holding(j) if j['state'] == 'running' else (0, 0)
            rows.append(dict(name=j['name'], state=('cancelled' if j['cancelled'] else 'ok' if j['rc'] == 0 else f'fail {j["rc"]}') if j['state'] == 'ended' else j['state'],
                             kind=s.get('kind', '?'), priority=s.get('priority'), cores=hc, gpu=hg, start=clock(j['start']), end=clock(j['end']),
                             minutes=round(((j['end'] or t) - j['start']) / 60) if j['start'] else 0, deadline=clock(j['deadline'] or self.deadline(s) if s else 0),
                             uploads=f"{up['ok']}/{up['ok'] + up['fail']}", last_upload=clock(up['ok_t']), final=j['final'] or '',
                             note=(j['reason'] or up['err'] or j['signal'])[:120]))
        st = dict(t=t, now=stamp(t), phase=phase, campaign=self.S['id'], restarts=self.S['restarts'], stop=stamp(self.stop_t()), kill=stamp(self.cfg['kill']),
                  end=stamp(self.cfg['end']), cores_total=self.cores_total, cores_used=self.cores_total - fc, gpu_gib=self.gpu_total,
                  gpu_used=round(self.gpu_total - fg, 2), nvidia_smi=gl, kaggle=bool(self.kg),
                  queue=dict(last_ok=clock(self.S['queue']['ok_t']), version=self.S['queue']['fp'][:16], err=self.S['queue']['err'][-120:], polls=self.S['queue']['polls']),
                  record=dict(last_ok=clock(self.S['record']['ok_t']), n=self.S['record']['n'], err=self.S['record']['err'][-120:]),
                  cancel=self.S['cancel'], note=self.S['note'], jobs=rows, errors=self.S['errors'],
                  ships=[dict(name=s['name'], needs=s['needs'], state=s['state'], reason=s.get('reason', '')[:120]) for s in self.S['ships'].values()],
                  inputs={k: dict(state=v['state'], files=v.get('files', 0), err=v.get('err', '')[-120:]) for k, v in self.S['inputs'].items()})
        jdump(os.path.join(self.dir, 'status.json'), st)
        return st

    def record(self, final=False):
        ds = self.cfg.get('record_dataset')
        if not ds or not self.kg:
            return False
        stage = os.path.join(self.dir, 'stage', '_record')
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(os.path.join(stage, 'jobs'))
        for f in ('campaign.log', 'status.json', 'state.json', 'config.json', 'env.json', 'gpu_log.csv', 'final.json', 'CAMPAIGN_REPORT.md', 'controller.out'):
            if os.path.exists(os.path.join(self.dir, f)):
                shutil.copy(os.path.join(self.dir, f), stage)
        for name in list(self.S['jobs']):
            out = os.path.join(self.runs, name)
            if not os.path.isdir(out):
                continue
            os.makedirs(os.path.join(stage, 'jobs', name))
            for f in ('job_status.json', 'RESULT.json', 'grant.json', 'held.json', 'simulate.json'):
                if os.path.exists(os.path.join(out, f)):
                    shutil.copy(os.path.join(out, f), os.path.join(stage, 'jobs', name))
            if os.path.exists(os.path.join(out, 'log.txt')):
                with open(os.path.join(out, 'log.txt'), 'rb') as f:
                    f.seek(max(0, os.path.getsize(os.path.join(out, 'log.txt')) - 60000))
                    open(os.path.join(stage, 'jobs', name, 'log_tail.txt'), 'wb').write(f.read())
        jdump(os.path.join(stage, 'dataset-metadata.json'), dict(title='CASMI26 A100 campaign record', id=ds, licenses=[dict(name='other')]))
        rc, text = self.kg.upload(ds, stage, f'campaign {self.S["id"]} {"final" if final else "status"} {stamp(time.time())} IST')
        ok = rc == 0 and self.kg.ready(ds, wait=max(30, min(600, self.cfg['end'] - 200 - time.time())), poll=self.cfg.get('ready_poll_s', 15))[0]
        with self.lock:
            r = self.S['record']
            r.update(n=r['n'] + 1, ok_t=time.time() if ok else r['ok_t'], err='' if ok else text[-300:],
                     next_t=time.time() + 60 * float(self.cfg.get('record_every_min', 30)))
        if not ok:
            self.once('recordfail', 'campaign record upload failed:', text[-300:].replace('\n', ' '))
        shutil.rmtree(stage, ignore_errors=True)
        return ok

    def seal(self, t):
        rows = self.status(t, 'sealing')['jobs']
        L = ['# A100 campaign report', '', f'Campaign {self.S["id"]}, started {stamp(self.S["started"])} IST, sealed {stamp(t)} IST; '
             f'{self.S["restarts"]} controller restarts; remote queue polled {self.S["queue"]["polls"]} times.', '',
             '| job | state | start | end | minutes | uploads ok/tried | final upload | note |', '|---|---|---|---|---|---|---|---|']
        L += [f"| {r['name']} | {r['state']} | {r['start']} | {r['end']} | {r['minutes']} | {r['uploads']} | {r['final']} | {r['note']} |" for r in rows]
        L += ['', '| ship | needs | state | reason |', '|---|---|---|---|']
        L += [f"| {s['name']} | {s['needs']} | {s['state']} | {s.get('reason', '')} |" for s in self.S['ships'].values()]
        hand = []
        home0 = os.path.dirname(self.root)
        for name, j in self.S['jobs'].items():
            out = os.path.join(self.runs, name)
            if j['state'] == 'ended' and j['final'] not in ('ok', 'none') and os.path.isdir(out):
                size = sum(os.path.getsize(p) for p in tree(out).values())
                if size < 3e9:
                    z = os.path.join(home0, f'{os.path.basename(self.root)}_run_{name}.zip')
                    with zipfile.ZipFile(z + '.part', 'w', zipfile.ZIP_STORED) as f:
                        for r, p in tree(out).items():
                            f.write(p, r)
                    os.replace(z + '.part', z)
                    hand.append(os.path.basename(z))
        if hand:
            L += ['', 'Not saved to Kaggle; download by hand before the slot ends: ' + ', '.join(hand)]
        open(os.path.join(self.dir, 'CAMPAIGN_REPORT.md'), 'w').write('\n'.join(L) + '\n')
        fin = dict(t=t, sealed_ist=stamp(t), campaign=self.S['id'], jobs={r['name']: r['state'] for r in rows},
                   final_uploads={n: j['final'] for n, j in self.S['jobs'].items() if j['final']},
                   ships={n: s['state'] for n, s in self.S['ships'].items()}, hand_download=hand, record_saved=False)
        jdump(os.path.join(self.dir, 'final.pending.json'), fin)
        if t < self.cfg['end'] - 120:
            fin['record_saved'] = self.record(final=True)
        jdump(os.path.join(self.dir, 'final.json'), fin)
        self.log('sealed:', json.dumps(fin))

    # ------------------------------------------------------------------------------------------------------ loop --
    def gpu_logger(self):
        if shutil.which('nvidia-smi') and not alive(self.S.get('gpu_log_pid', 0), self.S.get('gpu_log_pst')):
            p = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,memory.total', '--format=csv,nounits', '-l', '60',
                                  '-f', os.path.join(self.dir, 'gpu_log.csv')], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
            self.S['gpu_log_pid'], self.S['gpu_log_pst'] = p.pid, proc_start(p.pid)

    def stop_requested(self, t):
        if os.path.exists(os.path.join(self.dir, 'STOP_NOW')) and not self.S['stop_override']:
            self.S['stop_override'] = t
            self.log('STOP_NOW file found: compute stops now')

    def run(self):
        self.gpu_logger()
        with self.lock:
            self.discover()
            self.S.setdefault('initial_jobs', self.S['seq'])
        last_discover = time.time()
        while True:
            t = time.time()
            try:
                with self.lock:
                    self.stop_requested(t)
                    if t - last_discover >= 20 or self.S['queue']['ok_t'] > last_discover:
                        self.discover(); last_discover = t
                    self.reap(t)
                    self.enforce(t)
                    if t < self.stop_t():
                        self.schedule(t)
                    self.prefetch(t)
                    self.uploads(t)
                    self.ships(t)
                    if self.kg and self.cfg.get('control_dataset') and t >= self.S['queue']['next_t'] and t < self.stop_t():
                        self.S['queue']['next_t'] = t + 300
                        self.bg('poll', self.poll)
                    if self.kg and t >= self.S['record']['next_t'] and t < self.stop_t():
                        self.S['record']['next_t'] = t + 60 * float(self.cfg.get('record_every_min', 30))
                        self.bg('record', self.record)
                    self.save()
                    stopping = t >= self.stop_t()
                    self.status(t, 'stopping' if stopping else 'running')
                if stopping and self.done(t):
                    for th in [th for k, th in self.threads.items() if k in ('record', 'poll') and th.is_alive()]:
                        th.join(timeout=max(0, self.cfg['end'] - 200 - time.time()))
                    with self.lock:
                        self.seal(time.time())
                        self.save()
                    try:
                        os.killpg(self.S.get('gpu_log_pid', 0), signal.SIGTERM)
                    except OSError:
                        pass
                    return 0
            except Exception:
                self.S['errors'] = self.S.get('errors', 0) + 1
                self.once('tick:' + traceback.format_exc()[-300:], 'tick error:', traceback.format_exc()[-2000:])
            time.sleep(self.tick_s)

    def done(self, t):
        uploading = any(k.startswith('up:') and th.is_alive() for k, th in self.threads.items())
        if t >= self.cfg['final_by'] and (not uploading or t >= self.cfg['end'] - 360):
            return True
        if any(j['state'] == 'running' for j in self.S['jobs'].values()):
            return False
        if uploading or any(j['final'] == 'pending' for j in self.S['jobs'].values()):
            return False
        return not any(s['state'] in ('waiting', 'pushing') for s in self.S['ships'].values())


def supervise(cfg_path):
    cfg = json.load(open(cfg_path))
    d = cfg.get('campaign_dir') or os.path.join(cfg['root'], 'campaign')
    while not os.path.exists(os.path.join(d, 'final.json')) and time.time() < cfg['end']:
        r = subprocess.run([cfg.get('python') or sys.executable, os.path.abspath(__file__), 'run', '--config', cfg_path], stdin=subprocess.DEVNULL)
        if r.returncode == 3 or os.path.exists(os.path.join(d, 'final.json')):
            break
        with open(os.path.join(d, 'campaign.log'), 'a') as f:
            f.write(f'{stamp(time.time())} supervisor: controller exited with {r.returncode}; restarting in {cfg.get("restart_s", 30)} s\n')
        time.sleep(float(cfg.get('restart_s', 30)))
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'wrap':
        return wrap(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'supervise']); ap.add_argument('--config', required=True)
    a = ap.parse_args()
    if a.mode == 'supervise':
        return supervise(a.config)
    cfg = json.load(open(a.config))
    d = cfg.get('campaign_dir') or os.path.join(cfg['root'], 'campaign')
    os.makedirs(d, exist_ok=True)
    lock = os.path.join(d, 'controller.lock')
    held = (jload(lock, {}) or {})
    if held.get('pid') and held['pid'] != os.getpid() and alive(held['pid'], held.get('pst')):
        print('another controller is running:', held)
        return 3
    jdump(lock, dict(pid=os.getpid(), pst=proc_start(os.getpid()), t=time.time()))
    return Controller(a.config).run()


if __name__ == '__main__':
    sys.exit(main())
