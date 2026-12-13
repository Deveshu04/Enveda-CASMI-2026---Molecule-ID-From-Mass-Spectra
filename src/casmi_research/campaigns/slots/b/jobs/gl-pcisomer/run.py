"""Provenance: original.

gl-pcisomer: stock GLACIER on every PubChem isomer of the 225 benchmark molecules of casmi26-pcisomer-inputs, scored against
each molecule's measured spectra the way the notebook computes its GLACIER signal; rank of the truth, top-1 and MRR per group,
and the competitor pairs (truth against GLACIER's best wrong isomer).

    python run.py --glpkg <casmi26-glacier> --site <simulator site> --inputs <casmi26-pcisomer-inputs> --out <dir>
                  [--gpu-workers 2] [--loaders 6] [--bs 64] [--shard-size 1000] [--limit N] [--margin-s 300]

Spectra: glacier_worker.py (a copy of src/casmi_research/isomers/atlas/glacier_worker.py), [M+H]+, token QTOF, 20/40/60 eV, in <out>/sim/shards,
--gpu-workers processes sharing the shards by claim, each with --loaders featurisation processes; a worker that fails is
restarted twice (the second time at half the batch). Every finished shard is scored once into <out>/scores/sNNNNN.csv, so a
restart with the same <out> continues where the last run stopped. JOB_DEADLINE (minus --margin-s), SIGTERM and SIGINT stop
the workers; the tables are then written from what exists.

Score (gl_runner.score_molecule, the notebook's): query = gl_runner.prep_spectrum of each [M+H]+ spectrum; prediction at
ce_bucket(mean of the spectrum's energies) (a "20,40,60" spectrum is predicted at 40 eV, as the notebook does), prep_query,
entropy_sim 0.01 Da / 20 ppm; gl = mean over the molecule's spectra. gl_merged: the same, but a multi-energy spectrum is
compared with gl_runner.merge of the predictions at its energies (the variant the ICEBERG benchmark used). Isomers that
GLACIER rejects (canonicalisation, > 100 heavy atoms) have no score and rank last. Rank = 1 + better + 0.5 * ties.
"""
import argparse, glob, json, os, signal, subprocess, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CES = (20.0, 40.0, 60.0)
ICEBERG_REF = {'enveda': dict(top1=0.489, mrr=0.622), 'np': dict(top1=0.298, mrr=0.486)}
SIG = dict(pending=False)


def on_term(*_):
    SIG['pending'] = True


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_bench(inp, G):
    """Molecules of bench_pc_*.json with prepared queries: [{mid, group, truth, window, q: [(qm, qp, ce_idx, merged_idx)]}]."""
    mols, bad = [], 0
    for path in sorted(glob.glob(os.path.join(inp, 'bench_pc_*.json'))):
        b = json.load(open(path))
        group = b['name'].replace('bench_pc_', '')
        for m in b['molecules']:
            q = []
            for sp in m['spectra']:
                ce = [float(x) for x in sp['ce']]
                ceb = G.ce_bucket(float(np.mean(ce)) if ce else np.nan)
                parts = tuple(CES.index(c) for c in ce) if ce and all(c in CES for c in ce) else None
                if ceb not in CES or not parts:
                    bad += 1
                    continue
                qm, qp = G.prep_spectrum(sp)
                q.append((qm, qp, CES.index(ceb), parts))
            mols.append(dict(mid=m['mid'], group=group, truth=int(m['truth_pid']), window=[int(p) for p in m['window']], q=q))
    return mols, bad


def pick(mols, limit, seed=0):
    """Molecules (random order, both groups) whose windows together hold at most `limit` structures."""
    order = np.random.default_rng(seed).permutation(len(mols))
    keep, have = [], set()
    for i in order:
        new = set(mols[i]['window']) - have
        if len(have) + len(new) <= limit:
            keep.append(mols[i]); have |= new
    return keep, have


def shard_spectra(z):
    cnt = z['cnt'].astype(np.int64)
    end = np.cumsum(cnt.ravel()).reshape(cnt.shape)
    return z['pid'].astype(np.int64), cnt, end - cnt, end, z['mz'].astype(np.float64), z['it'].astype(np.float64)


def score_shard(path, members, mols, G):
    """One shard -> rows (mid, pid, gl, gl_merged, n_spec) for every (molecule, isomer) pair it holds."""
    pids, cnt, start, end, mz, it = shard_spectra(np.load(path))
    rows = []
    for i, p in enumerate(pids.tolist()):
        for mi in members.get(p, ()):
            m = mols[mi]
            if not cnt[i].any():
                rows.append((m['mid'], p, np.nan, np.nan, 0))
                continue
            prep, sims, simm = {}, [], []
            for qm, qp, c, parts in m['q']:
                for key in (c, parts):
                    if key not in prep:
                        idx = (key,) if isinstance(key, int) else key
                        if any(cnt[i, j] == 0 for j in idx):
                            prep[key] = None
                            continue
                        segs = [(mz[start[i, j]:end[i, j]], it[start[i, j]:end[i, j]]) for j in idx]
                        u, w = segs[0] if len(segs) == 1 else G.merge(segs)
                        prep[key] = G.prep_query(np.asarray(u, np.float64), np.asarray(w, np.float64), G.FLOOR, G.TOPK, G.POWER, G.ENTW)
                for key, acc in ((c, sims), (parts, simm)):
                    if prep[key] is not None:
                        s = G.entropy_sim(qm, qp, prep[key][0], prep[key][1], G.TOL, G.PPM)
                        if np.isfinite(s):
                            acc.append(float(s))
            rows.append((m['mid'], p, float(np.mean(sims)) if sims else np.nan, float(np.mean(simm)) if simm else np.nan, len(sims)))
    return rows


def rank_of(v, t):
    v = np.where(np.isfinite(v), v, -np.inf)
    others = np.delete(v, t)
    return 1 + float((others > v[t]).sum()) + 0.5 * float((others == v[t]).sum())


def stats(ranks, sizes):
    r = np.asarray(ranks, float)
    if not len(r):
        return dict(molecules=0)
    return dict(molecules=int(len(r)), top1=round(float((r <= 1).mean()), 4), top5=round(float((r <= 5).mean()), 4),
                top25=round(float((r <= 25).mean()), 4), mrr=round(float((1 / r).mean()), 4), median_window=float(np.median(sizes)),
                chance_top1=round(float(np.mean([1 / n for n in sizes])), 4))


def tables(out, mols, st, done_pids, inp, gate):
    rows = []
    for f in sorted(glob.glob(os.path.join(out, 'scores', 's*.csv'))):
        rows.append(pd.read_csv(f))
    sc = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['mid', 'pid', 'gl', 'gl_merged', 'n_spec'])
    meta = st.set_index('pid')
    key, smi = meta['key'].to_dict(), meta['smiles'].to_dict()
    by = {m: g for m, g in sc.groupby('mid')}
    iso, mol_rows, pairs = [], [], []
    for m in mols:
        g = by.get(m['mid'])
        win = m['window']
        sim = g.set_index('pid').reindex(win) if g is not None else pd.DataFrame(index=win, columns=['gl', 'gl_merged', 'n_spec'])
        simulated = int(sum(p in done_pids for p in win))
        complete = simulated == len(win)
        gl = sim['gl'].to_numpy(float)
        glm = sim['gl_merged'].to_numpy(float)
        t = win.index(m['truth'])
        have = np.array([p in done_pids for p in win])
        sel = np.nonzero(have)[0]
        tt = int(np.nonzero(sel == t)[0][0]) if have[t] else None
        rank = rank_of(gl[sel], tt) if tt is not None else np.nan
        rank_m = rank_of(glm[sel], tt) if tt is not None else np.nan
        wrong = [i for i in sel if i != t and np.isfinite(gl[i])]
        rv = max(wrong, key=lambda i: (gl[i], -win[i])) if wrong else None
        mol_rows.append(dict(group=m['group'], mid=m['mid'], truth_pid=m['truth'], truth_key=key.get(m['truth']), window=len(win), simulated=simulated,
                             scored=int(np.isfinite(gl[sel]).sum()), complete=complete, spectra=len(m['q']), truth_gl=gl[t], truth_gl_merged=glm[t],
                             rank=rank, rank_merged=rank_m, best_wrong_pid=win[rv] if rv is not None else None, best_wrong_gl=gl[rv] if rv is not None else np.nan))
        if rv is not None and have[t]:
            pairs.append(dict(group=m['group'], mid=m['mid'], complete=complete, truth_rank=rank, truth_pid=m['truth'], truth_key=key.get(m['truth']),
                              truth_smiles=smi.get(m['truth']), truth_gl=gl[t], truth_gl_merged=glm[t], rival_pid=win[rv], rival_key=key.get(win[rv]),
                              rival_smiles=smi.get(win[rv]), rival_gl=gl[rv], rival_gl_merged=glm[rv], margin=gl[t] - gl[rv] if np.isfinite(gl[t]) else np.nan))
        for i in sel:
            iso.append((m['group'], m['mid'], win[i], key.get(win[i]), int(i == t), gl[i], glm[i], sim['n_spec'].iloc[i]))
    pd.DataFrame(iso, columns=['group', 'mid', 'pid', 'key', 'is_truth', 'gl', 'gl_merged', 'n_spec']).to_csv(os.path.join(out, 'isomer_scores.csv.gz'),
                                                                                                        index=False, float_format='%.6g')
    mt = pd.DataFrame(mol_rows)
    mt.to_csv(os.path.join(out, 'molecules.csv'), index=False, float_format='%.6g')
    pd.DataFrame(pairs).to_csv(os.path.join(out, 'competitor_pairs.csv'), index=False, float_format='%.6g')
    base = json.load(open(os.path.join(inp, 'mist_baseline.json'))) if os.path.exists(os.path.join(inp, 'mist_baseline.json')) else {}
    mist = {x['mid']: x['ranks'] for x in base.get('molecules', [])}
    groups = {}
    for grp, g in mt[mt.complete].groupby('group'):
        res = dict(gl=stats(g['rank'], g['window']), gl_merged=stats(g['rank_merged'], g['window']), iceberg_reference=ICEBERG_REF.get(grp),
                   truth_without_score=int((~np.isfinite(g['truth_gl'].to_numpy(float))).sum()))
        combos = sorted({c for m in g['mid'] for c in mist.get(m, {})})
        res['mist_same_molecules'] = {c: stats([mist[m][c] for m in g['mid'] if c in mist.get(m, {})], [w for m, w in zip(g['mid'], g['window']) if c in mist.get(m, {})])
                                      for c in combos}
        groups[grp] = res
    n_struct = len(st)
    frac = len(done_pids) / max(n_struct, 1)
    ok = frac >= 0.95 and all(os.path.exists(os.path.join(out, f)) for f in ('isomer_scores.csv.gz', 'molecules.csv', 'competitor_pairs.csv'))
    res = {'pass': bool(ok), 'gate': gate['note'], 'structures': n_struct, 'simulated': len(done_pids), 'simulated_frac': round(frac, 4),
           'molecules': len(mols), 'molecules_complete': int(mt.complete.sum()), 'groups': groups}
    res.update({k: v for k, v in gate.items() if k != 'note'})
    json.dump(res, open(os.path.join(out, 'RESULT.json'), 'w'), indent=1, default=float)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glpkg', required=True); ap.add_argument('--site', required=True); ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out'))
    ap.add_argument('--gpu-workers', type=int, default=2); ap.add_argument('--loaders', type=int, default=6)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--shard-size', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--margin-s', type=float, default=300)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--any-rdkit', action='store_true')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    t0 = time.time()
    out = os.path.abspath(a.out)
    for d in ('sim', 'scores'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    deadline = float(os.environ.get('JOB_DEADLINE') or 0) or float('inf')
    stop_at = deadline - a.margin_s
    sys.path.insert(0, os.path.abspath(a.glpkg))
    import gl_runner as G
    mols, bad = load_bench(a.inputs, G)
    st = pd.read_csv(os.path.join(a.inputs, 'structures.csv'))
    if a.limit:
        mols, keep = pick(mols, a.limit)
        st = st[st.pid.isin(keep)].reset_index(drop=True)
    path = os.path.join(out, 'structures_used.csv')
    if not os.path.exists(path):
        st.to_csv(path, index=False)
    st = pd.read_csv(path)
    members = {}
    for i, m in enumerate(mols):
        for p in m['window']:
            members.setdefault(p, []).append(i)
    n_shards = -(-len(st) // a.shard_size)
    say(f'{len(mols)} molecules, {sum(len(m["q"]) for m in mols)} spectra ({bad} without a usable energy), {len(st)} structures, {n_shards} shards; '
        f'{a.gpu_workers} GPU workers x {a.loaders} loaders, bs {a.bs}; numba {G.HAVE_NUMBA}; stop at {time.strftime("%H:%M:%S", time.gmtime(stop_at)) if np.isfinite(stop_at) else "-"} UTC')
    cmd = [sys.executable, os.path.join(HERE, 'glacier_worker.py'), '--glpkg', a.glpkg, '--site', a.site, '--structures', path, '--out', os.path.join(out, 'sim'),
           '--device', a.device, '--claim', '--loaders', str(a.loaders), '--shard-size', str(a.shard_size), '--threads', '1']
    if np.isfinite(stop_at):
        cmd += ['--stop-at', str(stop_at)]
    if a.any_rdkit:
        cmd += ['--any-rdkit']
    procs, tries = {}, {}

    def launch(k, bs):
        procs[k] = subprocess.Popen(cmd + ['--worker', str(k), '--bs', str(bs)], stdout=open(os.path.join(out, 'sim', f'worker{k}.log'), 'a'), stderr=subprocess.STDOUT)
        tries[k] = tries.get(k, 0) + 1
        say(f'worker {k} started (try {tries[k]}, bs {bs}), pid {procs[k].pid}')

    shard_file = lambda s: os.path.join(out, 'sim', 'shards', f's{s:05d}.npz')
    for k in range(a.gpu_workers):
        launch(k, a.bs)
    scored = {int(os.path.basename(f)[1:6]) for f in glob.glob(os.path.join(out, 'scores', 's*.csv'))}

    def score_new():
        for s in range(n_shards):
            if s not in scored and os.path.exists(shard_file(s)):
                rows = score_shard(shard_file(s), members, mols, G)
                tmp = os.path.join(out, 'scores', f's{s:05d}.csv.part')
                pd.DataFrame(rows, columns=['mid', 'pid', 'gl', 'gl_merged', 'n_spec']).to_csv(tmp, index=False, float_format='%.8g')
                os.replace(tmp, os.path.join(out, 'scores', f's{s:05d}.csv'))
                scored.add(s)
    last = 0
    while True:
        score_new()
        alive = [k for k, p in procs.items() if p.poll() is None]
        if SIG['pending'] or time.time() > stop_at:
            break
        for k, p in procs.items():
            if p.poll() not in (None, 0) and tries[k] < 3 and any(not os.path.exists(shard_file(s)) for s in range(n_shards)):
                say(f'worker {k} exited with {p.returncode}; restarting')
                launch(k, a.bs if tries[k] < 2 else max(8, a.bs // 2))
                alive.append(k)
        if not alive:
            break
        if time.time() - last > 600:
            last = time.time()
            say(f'{sum(os.path.exists(shard_file(s)) for s in range(n_shards))}/{n_shards} shards, {len(scored)} scored, {(time.time() - t0) / 60:.1f} min')
        time.sleep(10)
    for p in procs.values():
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    t_wait = time.time()
    while any(p.poll() is None for p in procs.values()) and time.time() - t_wait < 90:
        time.sleep(2)
    for p in procs.values():
        if p.poll() is None:
            p.kill()
    score_new()
    done = set()
    for s in sorted(scored):
        done |= set(np.load(shard_file(s))['pid'].astype(np.int64).tolist())
    prog = [json.loads(l) for f in glob.glob(os.path.join(out, 'sim', 'progress_w*.jsonl')) for l in open(f) if l.strip()]
    n_pred = sum(r['predictions'] for r in prog)
    gate = dict(note='pass = at least 95% of the structures simulated (their shard written) and the three tables written',
                minutes=round((time.time() - t0) / 60, 1), predictions=n_pred, rejected=sum(r['rejected'] for r in prog),
                shard_seconds=round(sum(r['seconds'] for r in prog), 1), pred_per_s_per_worker=round(n_pred / max(sum(r['seconds'] for r in prog), 1e-9), 1),
                pred_per_s_wall=round(n_pred / max(time.time() - t0, 1e-9), 1), gpu_workers=a.gpu_workers, loaders=a.loaders, bs=a.bs,
                peak_gpu_allocated_gb=max([r['gpu_mem_gb'] for r in prog] or [0]), peak_gpu_reserved_gb=max([r['gpu_reserved_gb'] for r in prog] or [0]),
                stopped_by='signal' if SIG['pending'] else ('deadline' if time.time() > stop_at else 'finished'), worker_tries=tries)
    res = tables(out, mols, st, done, a.inputs, gate)
    say('RESULT', json.dumps({k: v for k, v in res.items() if k != 'groups'}, default=float))
    for grp, r in res['groups'].items():
        say(grp, 'gl', json.dumps(r['gl']), '| merged', json.dumps(r['gl_merged']), '| ICEBERG', json.dumps(r['iceberg_reference']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
