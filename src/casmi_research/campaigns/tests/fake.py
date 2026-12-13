"""Provenance: original.

Fake job for the controller tests: fake.py [--sleep S] [--rc N] [--term default|ignore|exit:N] [--elastic] [--files K] [--result pass|fail]
[--leftover S] (starts a detached `sleep S` in its own session, which only the JOB_TAG search can find)"""
import argparse, json, os, signal, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--sleep', type=float, default=1); ap.add_argument('--rc', type=int, default=0); ap.add_argument('--term', default='default')
ap.add_argument('--elastic', action='store_true'); ap.add_argument('--files', type=int, default=0); ap.add_argument('--result', default='')
ap.add_argument('--leftover', type=float, default=0)
a = ap.parse_args()
if a.leftover:
    subprocess.Popen(['sleep', str(a.leftover)], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out = os.environ['JOB_OUT']
json.dump({k: v for k, v in os.environ.items() if k.startswith('JOB_') or k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONPATH')},
          open(os.path.join(out, 'env_seen.json'), 'w'), indent=1)
if a.term == 'ignore':
    signal.signal(signal.SIGTERM, lambda *_: print('SIGTERM ignored', flush=True))
elif a.term.startswith('exit:'):
    signal.signal(signal.SIGTERM, lambda *_: (print('SIGTERM: exiting', flush=True), sys.exit(int(a.term[5:]))))
if a.result:
    json.dump({'pass': a.result == 'pass'}, open(os.path.join(out, 'RESULT.json'), 'w'))
t0 = time.time()
k = 0
while time.time() - t0 < a.sleep:
    if k < a.files:
        open(os.path.join(out, f'part{k}.txt'), 'w').write(str(k) * 100); k += 1
        os.makedirs(os.path.join(out, 'sub', 'deep'), exist_ok=True)
        open(os.path.join(out, 'sub', 'deep', f'x{k}.txt'), 'w').write(str(k) * 1000)
    if a.elastic:
        g = json.load(open(os.path.join(out, 'grant.json')))
        h = json.load(open(os.path.join(out, 'held.json'))) if os.path.exists(os.path.join(out, 'held.json')) else {}
        if (h.get('cores'), h.get('gpu_mem_gib')) != (g['cores'], g['gpu_mem_gib']):
            time.sleep(3)
            json.dump(dict(cores=g['cores'], gpu_mem_gib=g['gpu_mem_gib']), open(os.path.join(out, 'held.json'), 'w'))
            print('held', g, flush=True)
    time.sleep(0.5)
print('done', flush=True)
sys.exit(a.rc)
