#!/usr/bin/env python
# Provenance: original.
"""ft-eval: the benchmark tier re-simulated with the fine-tuned package, benchmarked against the stock simulator.

    python eval.py --ckpt {ROOT}/runs/ft-train/pkg/ckpt/inten.pt --base-pkg {PKG} --site {SITE} --bundle {BUNDLE} --out <dir> [--threads 2]

The package simulated is <out>/pkg_eval = a copy of --base-pkg (the session's PKG, so the shared SITE matches its wheels and is
never reinstalled) with ckpt/inten.pt replaced by --ckpt; or --pkg as given.

Runs atlas_worker.py (the bundle's, unchanged) on CPU: P = JOB_CORES // threads processes with OMP_NUM_THREADS = threads,
--tier 0 (the 37,011 structures of the benchmark windows, 3 energies each), then atlas_bench.py on bench_np.json and
bench_enveda.json. Stock numbers come from stock_ranks.json (per-molecule ranks of the stock simulator from a hosted-GPU
rehearsal: np top-1 0.602, MRR 0.727; enveda top-1 0.815, MRR 0.890), recomputed on the molecules this run completed.
stock_ranks.json holds per-molecule results on challenge molecules and is not distributed: write it next to this file
with atlas_bench.py run on the stock simulator.
RESULT.json: pass = every benchmark molecule complete and np top-1 >= stock + 0.02 and enveda top-1 >= stock - 0.01.
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np

NEED = {'bench_np': 0.02, 'bench_enveda': -0.01}


def find(bundle, *names):
    for n in names:
        if os.path.exists(os.path.join(bundle, n)):
            return os.path.join(bundle, n)
    raise SystemExit(f'none of {names} in {bundle}')


def summary(ranks):
    r = np.array(ranks, float)
    return dict(top1=round(float((r <= 1).mean()), 4), mrr=round(float((1 / r).mean()), 4), top5=round(float((r <= 5).mean()), 4)) if len(r) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', default=''); ap.add_argument('--ckpt', default=''); ap.add_argument('--base-pkg', default='')
    ap.add_argument('--site', required=True); ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out')); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--shard-size', type=int, default=100); ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--bench', nargs='*', default=None, help='tests only: benchmark files (default: the bundle\'s two)')
    ap.add_argument('--structures', default='', help='tests only: structures file (default: the bundle\'s)')
    a = ap.parse_args()
    t0 = time.time()
    if a.ckpt:
        a.pkg = os.path.join(a.out, 'pkg_eval')
        shutil.rmtree(a.pkg, ignore_errors=True)
        shutil.copytree(a.base_pkg, a.pkg, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy(a.ckpt, os.path.join(a.pkg, 'ckpt', 'inten.pt'))
    worker, bench = find(a.bundle, 'atlas_worker.py'), find(a.bundle, 'atlas_bench.py')
    structures = a.structures or find(a.bundle, 'structures.csv', 'structures.parquet', 'inputs/structures.parquet')
    benches = a.bench or [find(a.bundle, 'bench_np.json', 'inputs/bench_np.json'), find(a.bundle, 'bench_enveda.json', 'inputs/bench_enveda.json')]
    stock = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stock_ranks.json')))
    out = os.path.join(a.out, 'atlas')
    os.makedirs(os.path.join(out, 'shards'), exist_ok=True)
    P = a.workers or max(1, int(os.environ.get('JOB_CORES', os.cpu_count())) // a.threads)
    stop_at = float(os.environ['JOB_DEADLINE']) - 300 if os.environ.get('JOB_DEADLINE') else 0
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), CUDA_VISIBLE_DEVICES='')
    cmd = [sys.executable, worker, '--pkg', a.pkg, '--structures', structures, '--out', out, '--site', a.site, '--device', 'cpu',
           '--shard-size', str(a.shard_size), '--tier', '0', '--stop-at', str(stop_at)]
    print(f'{P} atlas workers x {a.threads} threads on {a.pkg}', flush=True)
    procs = [subprocess.Popen(cmd + ['--worker', str(k), '--workers', str(P)], env=env, stdin=subprocess.DEVNULL,
                              stdout=open(os.path.join(out, f'worker{k}.log'), 'a'), stderr=subprocess.STDOUT) for k in range(P)]
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        print(f'{time.strftime("%H:%M", time.gmtime(time.time() + 5.5 * 3600))} IST: {len(os.listdir(os.path.join(out, "shards")))} shards, '
              f'{sum(p.poll() is None for p in procs)} workers alive', flush=True)
    t_sim = time.time() - t0
    res_path = os.path.join(a.out, 'bench_results.json')
    r = subprocess.run([sys.executable, bench, '--pkg', a.pkg, '--structures', structures, '--shards', os.path.join(out, 'shards'),
                        '--shard-size', str(a.shard_size), '--out', res_path] + benches, env=env, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    rep = json.load(open(res_path)) if r.returncode == 0 and os.path.exists(res_path) else {}
    result = dict(pkg=a.pkg, simulate_minutes=round(t_sim / 60, 1), workers=P, threads=a.threads, worker_exit_codes=[p.returncode for p in procs])
    ok = all(n in rep for n in NEED)
    for name, v in rep.items():
        rows = [m for m in v['per_molecule'] if m['mid'] in stock.get(name, {})]
        s = {m['mid']: stock[name][m['mid']] for m in rows}
        ft = dict(summary([m['rank'] for m in rows]), same_formula=summary([m['rank_same_formula'] for m in rows]))
        st = dict(summary([s[m['mid']][0] for m in rows]), same_formula=summary([s[m['mid']][1] for m in rows]))
        complete = v['molecules_complete'] == v['molecules_total'] and len(rows) == v['molecules_complete']
        d = round(ft['top1'] - st['top1'], 4) if rows else None
        moved = dict(better=sum(m['rank'] < s[m['mid']][0] for m in rows), worse=sum(m['rank'] > s[m['mid']][0] for m in rows))
        result[name] = dict(molecules=f"{v['molecules_complete']}/{v['molecules_total']}", finetuned=ft, stock=st, delta_top1=d,
                            delta_mrr=round(ft['mrr'] - st['mrr'], 4) if rows else None, rank_changes=moved)
        if name in NEED:
            ok = ok and complete and d is not None and d >= NEED[name] - 1e-9
    result['criteria'] = 'all molecules complete; np top-1 >= stock + 0.02; enveda top-1 >= stock - 0.01 (stock on the same molecules)'
    result['pass'] = bool(ok)
    json.dump(result, open(os.path.join(a.out, 'RESULT.json'), 'w'), indent=1)
    print(json.dumps(result, indent=1), flush=True)
    if a.ckpt:
        shutil.rmtree(a.pkg, ignore_errors=True)


if __name__ == '__main__':
    main()
