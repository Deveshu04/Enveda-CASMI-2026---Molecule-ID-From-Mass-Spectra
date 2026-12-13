#!/usr/bin/env python
# Provenance: original.
"""ft-prep: fragment DAGs of the stock ICEBERG generator for the fine-tune spectra, in resumable shards, on CPU processes.

    python prep.py --pkg {PKG} --site {SITE} --data {INPUTS}/casmi26-ft-data --out <dir> [--threads 2] [--minutes 150]
                   [--max-train-units N] [--shard 400] [--bs 32]

Units = unique (structure, collision energy) of spectra.npz: validation units first, then training units in prio order
(a random order of structures), at most --max-train-units of them. Unit u is in shard u // shard, shard s in worker s % P,
P = JOB_CORES // threads processes with `threads` torch threads each. A shard is written once, atomically, as <out>/dags/dNNNNN.npz
(format in ftlib.py); existing shards are skipped. Workers stop at min(JOB_DEADLINE, start + minutes) - margin; a shard cut by
the stop is not written. Exit 0 when every validation shard and at least --min-train-units training units exist.
"""
import argparse, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ftlib


def units(data, max_train):
    d = ftlib.read_spectra(data)[['key', 'smiles', 'ce', 'split', 'prio']]
    u = d.drop_duplicates(['key', 'ce']).assign(tr=lambda x: (x.split != 'val').astype(int))
    u = u.sort_values(['tr', 'prio', 'ce']).reset_index(drop=True)
    nval = int((u.tr == 0).sum())
    return (u.iloc[:nval + max_train] if max_train else u), nval


def safe(gen, sub, log, dev):
    try:
        return ftlib.generate(gen, [r for _, _, r in sub], [c for _, c, _ in sub], dev)
    except Exception as e:
        log('batch fail -> split', len(sub), repr(e)[:200])
        if len(sub) == 1:
            return [None]
        h = len(sub) // 2
        return safe(gen, sub[:h], log, dev) + safe(gen, sub[h:], log, dev)


def worker(a, deadline):
    R, log, jm = ftlib.setup(a.pkg, a.site, a.device, a.threads)
    gen = jm.gen_model_obj
    u, _ = units(a.data, a.max_train_units)
    n_sh = -(-len(u) // a.shard)
    prog = open(os.path.join(a.out, f'progress_w{a.worker}.jsonl'), 'a')
    log(f'worker {a.worker}/{a.workers}: {len(range(a.worker, n_sh, a.workers))} of {n_sh} shards, {a.threads} threads')
    for s in range(a.worker, n_sh, a.workers):
        path = os.path.join(a.out, 'dags', f'd{s:05d}.npz')
        if os.path.exists(path):
            continue
        if time.time() > deadline:
            break
        rows = u.iloc[s * a.shard:(s + 1) * a.shard]
        t0 = time.time()
        roots, bad = {}, 0
        for smi in dict.fromkeys(rows.smiles):
            ok, why = R.smiles_ok(smi)
            if ok:
                roots[smi] = ftlib.canonical(smi)
            else:
                bad += 1
        todo = sorted(((k, float(c), roots[smi]) for k, smi, c in zip(rows.key, rows.smiles, rows.ce) if smi in roots), key=lambda x: (len(x[2]), x[2]))
        got, i, cut = {}, 0, False
        while i < len(todo):
            if time.time() > deadline:
                cut = True
                break
            L = len(todo[min(i + a.bs, len(todo)) - 1][2])
            bs = a.bs if L <= 60 else (a.bs // 2 if L <= 90 else (a.bs // 4 if L <= 140 else a.bs // 8))
            sub = todo[i:i + max(1, bs)]; i += len(sub)
            for (k, c, _), res in zip(sub, safe(gen, sub, log, a.device)):
                if res is not None:
                    got[(k, c)] = res
        if cut:
            log(f'stop time reached inside shard {s}; not written')
            break
        keys = [(k, float(c)) for k, c in zip(rows.key, rows.ce) if (k, float(c)) in got]
        if keys:
            ftlib.save_shard(path, [k for k, _ in keys], [c for _, c in keys], [got[x] for x in keys])
        rec = dict(shard=s, worker=a.worker, t=round(time.time(), 1), seconds=round(time.time() - t0, 1), units=len(rows), written=len(keys),
                   rejected_smiles=bad, failed=len(todo) - len(got), frags=int(sum(got[x]['nfr'] for x in keys)))
        prog.write(json.dumps(rec) + '\n'); prog.flush()
        log(f"shard {s}: {len(keys)}/{len(rows)} units in {rec['seconds']} s ({len(rows) / max(rec['seconds'], 1e-9):.2f}/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True); ap.add_argument('--site', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out')); ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--minutes', type=float, default=150); ap.add_argument('--margin', type=float, default=120)
    ap.add_argument('--max-train-units', type=int, default=0); ap.add_argument('--min-train-units', type=int, default=20000)
    ap.add_argument('--shard', type=int, default=400); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--worker', type=int, default=-1); ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--deadline', type=float, default=0); ap.add_argument('--device', default='cpu', help='tests only: cuda')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'dags'), exist_ok=True)
    if a.worker >= 0:
        return worker(a, a.deadline)
    t0 = time.time()
    deadline = min(float(os.environ.get('JOB_DEADLINE', 'inf')), t0 + a.minutes * 60) - a.margin
    P = a.workers or max(1, int(os.environ.get('JOB_CORES', os.cpu_count())) // a.threads)
    u, nval = units(a.data, a.max_train_units)
    print(f'{len(u)} units ({nval} validation), {-(-len(u) // a.shard)} shards of {a.shard}; {P} processes x {a.threads} threads; '
          f'stop at {time.strftime("%H:%M", time.gmtime(deadline + 5.5 * 3600))} IST', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    base = [sys.executable, os.path.abspath(__file__)] + [f'--{k.replace("_", "-")}={v}' for k, v in vars(a).items() if k not in ('worker', 'workers', 'deadline')]
    procs = [subprocess.Popen(base + [f'--worker={k}', f'--workers={P}', f'--deadline={deadline}'], env=env, stdin=subprocess.DEVNULL,
                              stdout=open(os.path.join(a.out, f'worker{k}.log'), 'a'), stderr=subprocess.STDOUT) for k in range(P)]
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        n = len(os.listdir(os.path.join(a.out, 'dags')))
        print(f'{time.strftime("%H:%M", time.gmtime(time.time() + 5.5 * 3600))} IST: {n} shards, {sum(p.poll() is None for p in procs)} workers alive', flush=True)
    rows = [json.loads(l) for k in range(P) if os.path.exists(os.path.join(a.out, f'progress_w{k}.jsonl'))
            for l in open(os.path.join(a.out, f'progress_w{k}.jsonl')) if l.strip()]
    have = {r['shard']: r['written'] for r in rows}
    n_val_sh = -(-nval // a.shard)
    val_ok = all(s in have or os.path.exists(os.path.join(a.out, 'dags', f'd{s:05d}.npz')) for s in range(n_val_sh))
    n_train = sum(w for s, w in have.items() if s >= n_val_sh)
    summary = dict(units_planned=len(u), validation_units=nval, shards_planned=-(-len(u) // a.shard), shards_written=len(have),
                   units_written=sum(have.values()), train_units_written=n_train, failed=sum(r['failed'] for r in rows),
                   rejected_smiles=sum(r['rejected_smiles'] for r in rows), processes=P, threads=a.threads, minutes=round((time.time() - t0) / 60, 1),
                   units_per_s=round(sum(r['units'] for r in rows) / max(time.time() - t0, 1), 2), exit_codes=[p.returncode for p in procs])
    json.dump(summary, open(os.path.join(a.out, 'prep_summary.json'), 'w'), indent=1)
    print(json.dumps(summary), flush=True)
    sys.exit(0 if val_ok and n_train >= a.min_train_units else 1)


if __name__ == '__main__':
    main()
