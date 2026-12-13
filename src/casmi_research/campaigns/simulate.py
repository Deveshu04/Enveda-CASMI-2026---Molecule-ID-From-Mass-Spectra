#!/usr/bin/env python
# Provenance: original.
"""The `simulate` job of the campaign: ICEBERG spectra for a structures file, in shards, with as many atlas_worker.py
processes as the controller grants (CPU processes, plus GPU processes while the GPU is granted).

    python simulate.py --structures <csv|parquet with order,pid,smiles,tier> [--restore <dir> ...] [--restore-min N]
                       [--shard-size 500] [--threads 1] [--cpu-bs 48] [--gpu-workers 3] [--gpu-bs 32] [--gpu-threads 2]
                       [--manifest] [--yield-grace-min 5]

Shards go to $JOB_OUT/shards in the atlas format (atlas_worker.py); workers take them through claim files, so workers
started later and on either device share one list. --restore copies the shards and the top-level files of earlier runs
first (any layout: every sNNNNN.npz found below the folder). The grant is read from $JOB_OUT/grant.json every 10 s and
what is in use is written to $JOB_OUT/held.json; workers above the grant finish their shard and stop (SIGTERM after
--yield-grace-min). Exit 0: every shard written; 3: stopped by the deadline or SIGTERM; 2: fewer shards restored than
--restore-min; 1: workers kept failing.
"""
import argparse, glob, json, math, os, re, shutil, signal, subprocess, sys, time

SHARD = re.compile(r's(\d{5})\.npz')
KEEP_OUT = {'STOP', 'grant.json', 'held.json', '.exit.json', 'job_status.json', 'log.txt', 'simulate.json', '_upload.json',
            'dataset-metadata.json', 'RESULT.json'}
STATE = dict(term=False)


def jdump(path, obj):
    tmp = f'{path}.part{os.getpid()}'
    json.dump(obj, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)


def jload(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def restore(dirs, out):
    shards, n, top = os.path.join(out, 'shards'), 0, 0
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                src = os.path.join(root, f)
                if SHARD.fullmatch(f):
                    dst = os.path.join(shards, f)
                    if not os.path.exists(dst):
                        shutil.copy(src, dst + '.part'); os.replace(dst + '.part', dst); n += 1
                elif root == d and f not in KEEP_OUT and not os.path.exists(os.path.join(out, f)):
                    shutil.copy(src, os.path.join(out, f)); top += 1
    return n, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--structures', required=True); ap.add_argument('--restore', nargs='*', default=[]); ap.add_argument('--restore-min', type=int, default=0)
    ap.add_argument('--shard-size', type=int, default=500); ap.add_argument('--tier', type=int, default=-1)
    ap.add_argument('--threads', type=int, default=1); ap.add_argument('--cpu-bs', type=int, default=48)
    ap.add_argument('--max-cpu-workers', type=int, default=0); ap.add_argument('--mem-per-worker-gb', type=float, default=3.0)
    ap.add_argument('--gpu-workers', type=int, default=0); ap.add_argument('--gpu-bs', type=int, default=32); ap.add_argument('--gpu-threads', type=int, default=2)
    ap.add_argument('--yield-grace-min', type=float, default=5); ap.add_argument('--manifest', action='store_true')
    ap.add_argument('--out', default=os.environ.get('JOB_OUT')); ap.add_argument('--pkg', default=os.environ.get('JOB_PKG'))
    ap.add_argument('--site', default=os.environ.get('JOB_SITE', 'none'))
    ap.add_argument('--worker-script', default=os.path.join(os.environ.get('JOB_BUNDLE', ''), 'atlas_worker.py'))
    a = ap.parse_args()
    out, t0 = os.path.abspath(a.out), time.time()
    shards = os.path.join(out, 'shards')
    os.makedirs(shards, exist_ok=True)
    os.makedirs(os.path.join(out, 'workers'), exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: STATE.update(term=True))
    for f in glob.glob(os.path.join(shards, '*.claim')) + glob.glob(os.path.join(shards, '*.failed')) + glob.glob(os.path.join(shards, '*.tmp*')):
        os.remove(f)
    for f in glob.glob(os.path.join(out, 'stop_w*')):
        os.remove(f)
    n_rest, n_top = restore([d for d in a.restore if os.path.isdir(d)], out)
    have = len([f for f in os.listdir(shards) if SHARD.fullmatch(f)])
    log(f'restored {n_rest} shards and {n_top} files from {a.restore}; {have} shards present')
    if have < a.restore_min:
        log(f'only {have} shards present, fewer than --restore-min {a.restore_min}: nothing started')
        return 2
    import pandas as pd
    st = pd.read_parquet(a.structures, columns=['order', 'tier']) if a.structures.endswith('.parquet') else pd.read_csv(a.structures, usecols=['order', 'tier'])
    todo = set(range(math.ceil(len(st) / a.shard_size)))
    if a.tier >= 0:
        todo = set((st.order[st.tier == a.tier] // a.shard_size).unique().tolist())
    deadline = float(os.environ.get('JOB_DEADLINE', 0)) or float('inf')
    gpu_total = float(os.environ.get('JOB_GPU_TOTAL_GIB', 0) or 0)
    mem = [int(l.split()[1]) for l in open('/proc/meminfo') if l.startswith('MemAvailable')] if os.path.exists('/proc/meminfo') else []
    mem_cap = int(mem[0] / 2 ** 20 * 0.85 / a.mem_per_worker_gb) if mem else 10 ** 6
    log(f'{len(st)} structures, {len(todo)} shards of {a.shard_size} in the job; memory allows {mem_cap} CPU workers; deadline {time.strftime("%H:%M", time.gmtime(deadline + 19800)) if deadline < 1e12 else "none"} IST')
    W, spawned, crashes, disabled, last_gpu, last_man = {}, dict(cpu=0, gpu=0), dict(cpu=0, gpu=0), set(), 0.0, 0.0
    base = [sys.executable, a.worker_script, '--pkg', a.pkg, '--structures', a.structures, '--out', out, '--site', a.site, '--claim',
            '--shard-size', str(a.shard_size), '--stop-at', str(deadline - 90 if deadline < 1e12 else 0)] + (['--tier', str(a.tier)] if a.tier >= 0 else [])

    def state():
        names = os.listdir(shards)
        done = {int(m.group(1)) for m in map(SHARD.fullmatch, names) if m} & todo
        failed = {int(f[1:6]) for f in names if f.endswith('.failed')} & todo
        claimed = set()
        for f in names:
            if f.endswith('.claim') and int(f[1:6]) in todo:
                try:
                    if int(open(os.path.join(shards, f)).read().split(':')[0]) in W:
                        claimed.add(int(f[1:6]))
                except (OSError, ValueError):
                    pass
        return done, failed, claimed

    def spawn(kind, grant_gpu, n_gpu):
        used = {w['k'] for w in W.values()}
        k = next(i for i in range(100 if kind == 'cpu' else 1000, 10 ** 6) if i not in used)
        spawned[kind] += 1
        stop = os.path.join(out, f'stop_w{k}')
        cmd = base + ['--worker', str(k), '--stop-file', stop]
        if kind == 'cpu':
            cmd += ['--device', 'cpu', '--threads', str(a.threads), '--bs', str(a.cpu_bs)]
        else:
            frac = 0.92 * grant_gpu / n_gpu / gpu_total if gpu_total else 0.0
            cmd += ['--device', 'cuda', '--threads', str(a.gpu_threads), '--bs', str(a.gpu_bs), '--memfrac', f'{min(frac, 0.95):.4f}']
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=open(os.path.join(out, 'workers', f'w{k}.log'), 'ab'), stderr=subprocess.STDOUT)
        W[p.pid] = dict(p=p, kind=kind, k=k, stop=stop, t=time.time(), stop_t=0.0)

    def summary(final=False):
        done, failed, _ = state()
        rows = [json.loads(l) for f in glob.glob(os.path.join(out, 'progress_w*.jsonl')) for l in open(f) if l.strip()]
        now = [r for r in rows if r['t'] >= t0]
        pr = sum(r['predictions'] for r in now)
        wall = max(time.time() - t0, 1)
        s = dict(t=time.time(), structures=len(st), shard_size=a.shard_size, shards_total=len(todo), shards_done=len(done), shards_failed=len(failed), restored=n_rest,
                 this_run=dict(shards=len(now), structures=sum(r['structures'] for r in now), predictions=pr, failed=sum(r['failed'] for r in now),
                               minutes=round(wall / 60, 1), spectra_per_s=round(pr / wall, 2),
                               cpu_spectra_per_s=round(sum(r['predictions'] for r in now if r['device'] == 'cpu') / wall, 2),
                               gpu_spectra_per_s=round(sum(r['predictions'] for r in now if r['device'] != 'cpu') / wall, 2)),
                 workers=dict(live_cpu=sum(w['kind'] == 'cpu' for w in W.values()), live_gpu=sum(w['kind'] == 'gpu' for w in W.values()),
                              spawned=spawned, crashes=crashes, disabled=sorted(disabled)), complete=len(done) + len(failed) >= len(todo), final=final)
        jdump(os.path.join(out, 'simulate.json'), s)
        if a.manifest:
            groups = {}
            for i in sorted(done):
                groups[f'shards_{i // 100:03d}.tar'] = groups.get(f'shards_{i // 100:03d}.tar', 0) + 1
            all_done = len([f for f in os.listdir(shards) if SHARD.fullmatch(f)])
            jdump(os.path.join(out, 'manifest.json'), dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), shards=all_done,
                                                           note=f'{all_done} shards', groups=groups))
        return s

    rc = 3
    while True:
        for pid, w in list(W.items()):
            r = w['p'].poll()
            if r is None:
                continue
            del W[pid]
            if r != 0 and not w['stop_t'] and not STATE['term']:
                crashes[w['kind']] += 1
                tail = open(os.path.join(out, 'workers', f'w{w["k"]}.log'), 'rb').read()[-800:].decode(errors='replace')
                log(f'worker {w["k"]} ({w["kind"]}) exited {r} after {time.time() - w["t"]:.0f} s:', tail.replace('\n', ' | ')[-500:])
                if crashes[w['kind']] >= 4 and w['kind'] not in disabled:
                    disabled.add(w['kind']); log(f'{w["kind"]} workers disabled after {crashes[w["kind"]]} failures')
            if os.path.exists(w['stop']):
                os.remove(w['stop'])
        done, failed, claimed = state()
        left = todo - done - failed
        if not left and not W:
            rc = 0; break
        if (STATE['term'] or time.time() > deadline - 60) and not W:
            break
        if not W and {'cpu', 'gpu'} <= disabled | ({'gpu'} if not a.gpu_workers else set()) | ({'cpu'} if a.max_cpu_workers < 0 else set()):
            rc = 1; break
        if STATE['term'] or time.time() > deadline - 60:
            for w in W.values():
                open(w['stop'], 'w').close()
                if not w['stop_t']:
                    w['stop_t'] = time.time()
                if time.time() - w['stop_t'] > 120:
                    w['p'].send_signal(signal.SIGTERM)
        else:
            g = jload(os.path.join(out, 'grant.json'), {}) or {}
            cores = int(g.get('cores', os.environ.get('JOB_CORES', 1)))
            gpu = float(g.get('gpu_mem_gib', os.environ.get('JOB_GPU_MEM_GIB', 0)) or 0)
            n_gpu = a.gpu_workers if gpu > 0 and 'gpu' not in disabled else 0
            n_cpu = max(0, (cores - n_gpu * a.gpu_threads) // a.threads) if 'cpu' not in disabled and a.max_cpu_workers >= 0 else 0
            n_cpu = min(n_cpu, mem_cap, a.max_cpu_workers or n_cpu)
            for kind, target in (('gpu', n_gpu), ('cpu', n_cpu)):
                live = sorted((w for w in W.values() if w['kind'] == kind and not w['stop_t']), key=lambda w: -w['t'])
                for w in live[target:] if len(live) > target else []:
                    open(w['stop'], 'w').close(); w['stop_t'] = time.time()
                    log(f'worker {w["k"]} ({kind}) asked to stop after its shard: grant is {target} {kind} workers')
                for w in W.values():
                    if w['kind'] == kind and w['stop_t'] and time.time() - w['stop_t'] > 60 * a.yield_grace_min:
                        w['p'].send_signal(signal.SIGTERM)
                unclaimed = len(left - claimed)
                for _ in range(min(target - len(live), 16, unclaimed)):
                    spawn(kind, gpu, n_gpu)
            if n_gpu:
                last_gpu = gpu
        live_gpu = any(w['kind'] == 'gpu' for w in W.values())
        jdump(os.path.join(out, 'held.json'), dict(cores=sum(a.threads if w['kind'] == 'cpu' else a.gpu_threads for w in W.values()),
                                                   gpu_mem_gib=last_gpu if live_gpu else 0.0, t=time.time()))
        if time.time() - last_man > 300:
            s = summary(); last_man = time.time()
            log(f"{s['shards_done']}/{s['shards_total']} shards ({s['shards_failed']} failed); this run {s['this_run']['spectra_per_s']} spectra/s "
                f"(CPU {s['this_run']['cpu_spectra_per_s']}, GPU {s['this_run']['gpu_spectra_per_s']}); workers CPU {s['workers']['live_cpu']}, GPU {s['workers']['live_gpu']}")
        time.sleep(10)
    jdump(os.path.join(out, 'held.json'), dict(cores=0, gpu_mem_gib=0.0, t=time.time()))
    s = summary(final=True)
    log('finished:', json.dumps(s))
    return rc


if __name__ == '__main__':
    sys.exit(main())
