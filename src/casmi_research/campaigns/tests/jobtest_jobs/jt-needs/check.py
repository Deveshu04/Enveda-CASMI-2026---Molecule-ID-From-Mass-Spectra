"""Provenance: original.

Trivial job for build_jobtest.py and the rehearsals: records what the controller gave it, holds some memory in itself and
in child processes, waits for SIGTERM (the deadline) or --sleep seconds, then writes RESULT.json {"pass": true} and exits 0."""
import argparse, json, os, signal, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--input', default=''); ap.add_argument('--need', default='')
ap.add_argument('--sleep', type=float, default=60); ap.add_argument('--children', type=int, default=2); ap.add_argument('--mib', type=int, default=200)
ap.add_argument('--gpu-mib', type=int, default=0)
a = ap.parse_args()
R = dict(t0=time.time(), argv=sys.argv, cwd=os.getcwd(), out_is_job_out=os.path.abspath(a.out) == os.path.abspath(os.environ.get('JOB_OUT', '')),
         env={k: v for k, v in os.environ.items() if k.startswith(('JOB_', 'JT_')) or k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONPATH')},
         kaggle_vars=sorted(k for k in os.environ if k.startswith('KAGGLE_')))
if a.input:
    R['input_files'] = sorted(os.listdir(a.input))[:20] if os.path.isdir(a.input) else None
if a.need:
    R['need_files'] = sorted(os.listdir(a.need))[:20] if os.path.isdir(a.need) else None
    p = os.path.join(a.need, 'RESULT.json')
    R['need_result_pass'] = json.load(open(p)).get('pass') if os.path.exists(p) else None
try:
    import rdkit
    R['rdkit'] = [rdkit.__version__, rdkit.__file__]
except Exception as e:
    R['rdkit'] = repr(e)
import numpy as np
ballast = np.ones(a.mib * 2 ** 17)
if a.gpu_mib:
    import torch
    gpu_ballast = torch.ones(a.gpu_mib * 2 ** 18, device='cuda')
    R['cuda'] = [torch.cuda.get_device_name(0), torch.cuda.device_count(), round(torch.cuda.memory_allocated() / 2 ** 20)]
kids = [subprocess.Popen([sys.executable, '-c', 'import numpy as np, time; x = np.ones(100 * 2 ** 17); time.sleep(10 ** 6)']) for _ in range(a.children)]
print('check started:', json.dumps(R), flush=True)


def finish(why):
    for k in kids:
        k.kill()
    R.update(end=why, t1=time.time(), seconds_before_deadline=round(int(os.environ.get('JOB_DEADLINE', 0)) - time.time(), 1))
    R['pass'] = True
    json.dump(R, open(os.path.join(a.out, 'RESULT.json'), 'w'), indent=1)
    print('check finished:', why, flush=True)
    sys.exit(0)


signal.signal(signal.SIGTERM, lambda *_: finish('SIGTERM'))
while time.time() < R['t0'] + a.sleep:
    time.sleep(1)
finish('slept')
