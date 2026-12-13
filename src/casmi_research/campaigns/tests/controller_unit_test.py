"""Provenance: original.

In-process tests of controller.py's scheduler and input fetch; no job process is started (Windows or Linux):
- one schedule() pass: a CPU job waiting for cores asks no gpu_optional job to give up GPU memory (the GPU waiter alone does);
- one schedule() pass: a gpu_optional job starts, without GPU memory, while a GPU job waits for GPU memory;
- fetch(): a download runs with the input timeout (config input_timeout_s, default 3 hours; Kaggle.download's own default is 1 hour);
- fetch(): an input whose acquisition raises (os.symlink of an input_mounts entry) goes to retry instead of staying running.

    python src/casmi_research/campaigns/tests/controller_unit_test.py [--controller <folder holding controller.py>] [workdir]
"""
import argparse, importlib.util, json, os, shutil, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('workdir', nargs='?'); ap.add_argument('--controller', default=os.path.dirname(HERE))
A = ap.parse_args()
spec = importlib.util.spec_from_file_location('controller', os.path.join(A.controller, 'controller.py'))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
W = os.path.abspath(A.workdir or tempfile.mkdtemp(prefix='ctl-unit-'))
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def controller(name, cores, gpu, **extra):
    root = os.path.join(W, name)
    os.makedirs(os.path.join(root, 'campaign'))
    t = time.time()
    cfg = dict(root=root, bundle='', pkg='', site='', python=sys.executable, end=t + 7200, stop=t + 6000, kill=t + 6060, final_by=t + 6600,
               cores_total=cores, gpu_gib=gpu, job_dirs=[], ship_dirs=[], kaggle_home=None, retry_s=1, min_runtime_s=1)
    cfg.update(extra)
    json.dump(cfg, open(os.path.join(root, 'campaign', 'config.json'), 'w'))
    return C.Controller(os.path.join(root, 'campaign', 'config.json'))


def job(ctl, name, running=None, **kw):
    s = dict(name=name, kind='cpu', cores=1, needs=[], inputs=[], upload=None, upload_every_min=0, priority=0, cmd=['python', '-c', 'pass'])
    s.update(kw)
    folder = os.path.join(W, 'src', os.path.basename(ctl.root), name)
    os.makedirs(folder)
    json.dump(s, open(os.path.join(folder, 'job.json'), 'w'))
    ctl.register(name, s, folder)
    j = ctl.S['jobs'][name]
    os.makedirs(os.path.join(ctl.runs, name), exist_ok=True)
    if running:
        c, g = running
        elastic = j['spec']['cores_min'] < j['spec']['cores'] or j['spec']['gpu_optional']
        j.update(state='running', start=time.time(), grant=dict(cores=c, gpu=g), held=dict(cores=c, gpu_mem_gib=g) if elastic else None)
    return j


# a CPU waiter asks no GPU memory: cores 4 and GPU 10 all in use; W (GPU 2, priority 9) waits and takes D1's 2 GiB;
# the CPU job X (priority 5) waits for cores and must leave D2's GPU alone
ctl = controller('yield', 4, 10)
job(ctl, 'G', running=(2, 6.0), kind='gpu', cores=2, gpu_mem_gib=6, priority=9)
d1 = job(ctl, 'D1', running=(1, 2.0), kind='gpu', gpu_mem_gib=2, gpu_optional=True, priority=0)
d2 = job(ctl, 'D2', running=(1, 2.0), kind='gpu', gpu_mem_gib=2, gpu_optional=True, priority=0.5)
job(ctl, 'W', kind='gpu', gpu_mem_gib=2, priority=9)
job(ctl, 'X', priority=5)
ctl.schedule(time.time())
check('one pass: the GPU waiter takes D1\'s GPU memory, the CPU waiter leaves D2\'s', d1['grant']['gpu'] == 0 and d2['grant']['gpu'] == 2.0,
      dict(D1=d1['grant'], D2=d2['grant']))

# a gpu_optional job starts on CPU while a GPU job waits: G holds 8 of 10 GiB, W (6 GiB) waits, E (optional 4 GiB) starts with 0
ctl = controller('optional', 8, 10)
job(ctl, 'G', running=(1, 8.0), kind='gpu', gpu_mem_gib=8, priority=9)
job(ctl, 'W', kind='gpu', gpu_mem_gib=6, priority=8)
job(ctl, 'E', kind='gpu', gpu_mem_gib=4, gpu_optional=True, priority=2)
started = []
ctl.start = lambda j, c, g: (started.append((j['name'], c, g)), j.update(state='running', grant=dict(cores=c, gpu=g)))
ctl.schedule(time.time())
check('one pass: gpu_optional E starts without GPU memory while W waits for GPU memory', started == [('E', 1, 0.0)], started)


class FakeKaggle:
    def __init__(self):
        self.timeouts = []

    def download(self, slug, dest, file=None, timeout=3600):
        self.timeouts.append(timeout)
        os.makedirs(dest, exist_ok=True)
        open(os.path.join(dest, 'f.txt'), 'w').write(slug)
        return 0, ''


def fetch(ctl, slug):
    ctl.S['inputs'][slug] = dict(state='running', tries=0, next_t=0, err='', files=0)
    try:
        ctl.fetch(slug)
        raised = ''
    except Exception as e:
        raised = repr(e)
    return ctl.S['inputs'][slug], raised


for name, extra, want in (('timeout-default', {}, 3 * 3600.0), ('timeout-config', dict(input_timeout_s=600), 600.0)):
    ctl = controller(name, 4, 0, **extra)
    ctl.kg = FakeKaggle()
    rec, raised = fetch(ctl, 'me/data')
    check(f'input download timeout {want:.0f} s ({name})', ctl.kg.timeouts == [want] and rec['state'] == 'ok', dict(timeouts=ctl.kg.timeouts, state=rec['state'], raised=raised))

os.makedirs(os.path.join(W, 'mount'))
open(os.path.join(W, 'mount', 'm.txt'), 'w').write('m')
ctl = controller('mount-fails', 4, 0, input_mounts={'me/mounted': os.path.join(W, 'mount')})


def no_symlink(*a, **k):
    raise OSError('symlink refused (test)')


real = C.os.symlink
C.os.symlink = no_symlink
try:
    rec, raised = fetch(ctl, 'me/mounted')
finally:
    C.os.symlink = real
check('an input whose link fails goes to retry with the error, not stuck running', rec['state'] == 'retry' and 'symlink refused' in rec['err'] and not raised,
      dict(state=rec['state'], err=rec['err'][-80:], raised=raised))

print(f'{sum(RESULTS)}/{len(RESULTS)} passed; controller {os.path.join(A.controller, "controller.py")}; work dir {W}')
sys.exit(0 if all(RESULTS) else 1)
