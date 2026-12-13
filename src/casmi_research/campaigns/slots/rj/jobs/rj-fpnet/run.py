"""Provenance: original.

rj-fpnet: fold-safe FPNet score of every candidate of casmi26-rejudge-trainset, and the candidates the simulator jobs
(rj-ice, rj-gl) and rj-cssm score (docs/05-isomer-rejudge-ranker.md, REJUDGE-PLAN.md Task 3).

    python run.py --trainset <casmi26-rejudge-trainset> --fold-safe <casmi26-fold-safe-fpnet>
                  --assets <casmi26-attributed-v4g-reproduction-assets> --out <dir> [--limit N] [--device cuda]
                  [--n-keep 120] [--procs N] [--chunk 256] [--shard-size 0] [--margin-s 120]

Model: a molecule's logits come from fpnet_fold<j>.pt alone, j = its fold_identity (model j was trained without identity
fold j of casmi26-identity-disjoint-validation-folds: the dataset's make_split.py and check_inputs_fold<j>.json); each
checkpoint is checked against the dataset's SHA256SUMS_FIVEFOLD.txt before use. Logits: rejudge_features.fpnet_logits
(this folder's copy of src/casmi_research/rejudge/rejudge_features.py) under float16 autocast on any GPU, the dtype of the notebook's T4
(casmi's ModelBank would take bfloat16 on the A100). Scores: rejudge_features.fpnet_scores with casmi26-v2-pool/fp_bits.npy
and the casmi code of casmi26-v3-models, over --procs CPU processes (default JOB_CORES - 1) in tasks of at most --chunk
SMILES of one molecule.

Candidates: the rows of cands.csv, one per SMILES (the truth's row, else the first in file order; the others are counted
in duplicates_dropped). Kept: the first --n-keep by fpnet_z + 0.25 * doc_z, both z-scores within the molecule over the
candidates with a finite FPNet score ((v - mean) / (std + 1e-12)), the others last, ties in file order; the truth always,
so at most n_keep + 1. doc serves this choice only and is written nowhere.

Output in --out:
- fpnet.csv: mid, smiles, fpnet for every candidate (empty for an unparsable SMILES and for a molecule without spectra);
- items.json: the ice_runner.py / gl_runner.py input (fuse.build_ice_input format), one item per molecule in molecules.json
  order: cands = the kept SMILES in file order; spectra = the molecule's spectra with their measured precursor, mode
  positive, instrument null (the runners' QTOF token, as for timsTOF), ce_ev = the energies, ce_orig = them joined by
  commas, ce_units eV;
- molecules.csv: mid, fold_identity, model (the checkpoint file whose logits scored it; empty without spectra), spectra,
  cands, scored, kept, truth_rank (the truth's place by the channel score, 1 = first; empty when unscored);
- progress.jsonl (one line per shard) and RESULT.json (the pass rule is in it; scores_seconds is the time the main
  process waited for the scoring processes).
Shards of --shard-size molecules (0: enough for about 8 tasks per scoring process) are written to <out>/shards as they
finish, so a restart with the same --out continues. While the processes score one shard, the main process computes the
next shard's logits and queues its tasks, so no process idles at a shard's end. JOB_DEADLINE (minus --margin-s), SIGTERM
and SIGINT stop the queueing of new shards; the queued one is finished and the outputs are written from the shards that
exist. An exception in the main process while scoring tasks may run prints its traceback ("FAILED"), kills the scoring
processes and exits with code 1 (finished shards stay; a restart continues from them).
"""
import argparse, hashlib, importlib.util, json, os, signal, sys, time, traceback, types
from multiprocessing import active_children, get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DOC_W = 0.25
SIG = dict(pending=False)
W = {}


def on_term(*_):
    SIG['pending'] = True


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def init_worker(code, bits_path):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for p in (HERE, code):
        if p not in sys.path:
            sys.path.insert(0, p)
    from casmi import chem
    import rejudge_features
    W.update(chem=chem, bits=np.load(bits_path), score=rejudge_features.fpnet_scores)


def score(task):
    z, smiles = task
    return W['score'](z, smiles, W['bits'], W['chem'])


def abort():
    """For an exception in the main process while scoring tasks may run: logs the traceback, SIGKILLs the scoring
    processes and exits with code 1, skipping the interpreter's exit handlers. The processes ignore SIGTERM (a stop must
    not lose a shard), so Pool.terminate would wait for them for ever, and the pool's exit handler would block on the task
    queue's lock (multiprocessing.pool _help_stuff_finish), which a killed process may hold."""
    say('FAILED\n' + traceback.format_exc())
    for _ in range(2):
        kids = active_children()
        for p in kids:
            p.kill()
        for p in kids:
            p.join(10)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def zscore(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def select(fp, doc, truth, n_keep):
    """Kept mask (first n_keep by the channel score, the truth always) and the truth's channel rank (NaN when unscored)."""
    ok = np.isfinite(fp)
    ch = np.full(len(fp), -np.inf)
    if ok.any():
        ch[ok] = zscore(fp[ok]) + DOC_W * zscore(doc[ok])
    keep = np.zeros(len(fp), bool)
    keep[np.argsort(-ch, kind='stable')[:n_keep]] = True
    keep[truth] = True
    return keep, float(1 + (ch > ch[truth]).sum()) if ok[truth] else np.nan


def read_cands(path, mids):
    """{mid: DataFrame(smiles, src, doc)}, one row per SMILES (the truth's row, else the first in file order), file order
    kept; and the number of rows dropped as duplicates."""
    parts = [c[c.mid.isin(mids)] for c in pd.read_csv(path, usecols=['mid', 'smiles', 'src', 'doc'], keep_default_na=False,
                                                         dtype={'mid': str, 'smiles': str}, chunksize=500_000)]
    c = pd.concat(parts, ignore_index=True)
    c['doc'] = np.nan_to_num(pd.to_numeric(c.doc, errors='coerce').to_numpy(np.float64))
    u = c.sort_values('src', key=lambda s: s != 0, kind='stable').drop_duplicates(['mid', 'smiles']).sort_index()
    return {m: g.reset_index(drop=True) for m, g in u.groupby('mid', sort=False)}, len(c) - len(u)


def item_spectra(spectra):
    return [dict(mz=s['mz'], it=s['it'], prec=float(s['prec']), adduct=s['adduct'], mode='positive', instrument=None,
                 ce_ev=[float(e) for e in s['ce']], ce_orig=','.join(f'{float(e):g}' for e in s['ce']), ce_units='eV') for s in spectra]


def casmi_modules(code):
    """casmi chem, fpnet and spectra.merge_spectra; without numba, casmi.spectra's kernels stay plain Python (merge_spectra
    is plain Python anyway)."""
    sys.path.insert(0, code)
    have = importlib.util.find_spec('numba') is not None
    if not have:
        nb = types.ModuleType('numba')
        nb.njit = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
        nb.prange = range
        sys.modules['numba'] = nb
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    return chem, fpnet, merge_spectra, have


def shard_done(out, k, mids):
    p = os.path.join(out, 'shards', f's{k:05d}.json')
    return os.path.exists(p) and load_json(p)['mids'] == mids


def write_atomic(path, write):
    tmp = path + '.part'
    write(tmp)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(obj, indent=None):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f, indent=indent)
    return write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainset', required=True); ap.add_argument('--fold-safe', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out')); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda'); ap.add_argument('--n-keep', type=int, default=120)
    ap.add_argument('--shard-size', type=int, default=0); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--margin-s', type=float, default=120)
    ap.add_argument('--procs', type=int, default=max(1, int(os.environ.get('JOB_CORES') or os.cpu_count()) - 1))
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    t_start = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, 'shards'), exist_ok=True)
    stop_at = (float(os.environ.get('JOB_DEADLINE') or 0) or float('inf')) - a.margin_s
    code = os.path.join(a.assets, 'casmi26-v3-models', 'code')
    bits_path = os.path.join(a.assets, 'casmi26-v2-pool', 'fp_bits.npy')
    sys.path.insert(0, HERE)
    import torch
    import rejudge_features as RF
    chem, fpnet, merge_spectra, have_numba = casmi_modules(code)
    with open(os.path.join(a.fold_safe, 'SHA256SUMS_FIVEFOLD.txt')) as f:
        sums = {n.strip(): h for h, n in (l.split(maxsplit=1) for l in f if l.strip())}
    bits = np.load(bits_path)

    mols = load_json(os.path.join(a.trainset, 'molecules.json'))
    mols = mols[:a.limit] if a.limit else mols
    cands, dropped = read_cands(os.path.join(a.trainset, 'cands.csv'), {m['mid'] for m in mols})
    missing = [m['mid'] for m in mols if m['mid'] not in cands or (cands[m['mid']].src == 0).sum() != 1]
    assert not missing, f'molecules without exactly one truth row in cands.csv: {missing[:5]}'
    per_mol = np.mean([-(-len(cands[m['mid']]) // a.chunk) for m in mols]) if mols else 1.0
    size = a.shard_size or max(1, int(np.ceil(8 * a.procs / per_mol)))
    shards = [mols[i:i + size] for i in range(0, len(mols), size)]
    say(f'{len(mols)} molecules, {sum(len(c) for c in cands.values())} candidates ({dropped} duplicate rows dropped), {len(shards)} shards of {size}; '
        f'device {a.device}, {a.procs} scoring processes, tasks of {a.chunk} SMILES, numba {have_numba}, torch {torch.__version__}, fp bits {len(bits)}; '
        f'stop at {time.strftime("%H:%M:%S", time.gmtime(stop_at)) if np.isfinite(stop_at) else "-"} UTC')

    banks, models = {}, {}

    def bank(j):
        """(ModelBank holding fpnet_fold<j>.pt alone, its file name)."""
        if j not in banks:
            path = os.path.join(a.fold_safe, f'fpnet_fold{int(j)}.pt')
            name = os.path.basename(path)
            models[name] = sha256(path)
            assert models[name] == sums[name], f'{name}: sha256 differs from SHA256SUMS_FIVEFOLD.txt'
            b = fpnet.ModelBank([path], device=a.device)
            assert len(b.models) == 1 and b.nbits == len(bits), (name, len(b.models), b.nbits)
            if a.device == 'cuda':
                b.dtype = torch.float16
            banks[j] = (b, name)
            say(f'{name} loaded (sha256 {models[name][:12]})')
        return banks[j]

    def logits(m):
        """(z, checkpoint file name); (None, '') for a molecule without spectra."""
        if not m['spectra']:
            return None, ''
        b, name = bank(m['fold_identity'])
        return RF.fpnet_logits(b, m['spectra'], fpnet, chem, merge_spectra), name

    def chunks(shard, zs):
        """Scoring tasks (z, at most --chunk SMILES) of a shard, and the number of tasks per molecule."""
        tasks, n = [], []
        for (z, _), m in zip(zs, shard):
            s = cands[m['mid']].smiles.tolist()
            parts = [s[i:i + a.chunk] for i in range(0, len(s), a.chunk)]
            tasks += [(z, p) for p in parts]
            n.append(len(parts))
        return tasks, n

    def finish(k, shard, zs, n, result, gpu_s):
        """Waits for a shard's scores, selects, writes the shard atomically and its progress line."""
        t0 = time.time()
        flat, scores, i = result.get(), [], 0
        wait = time.time() - t0
        for t in n:
            scores.append(np.concatenate(flat[i:i + t]))
            i += t
        rows, items, logs = [], [], []
        for m, (_, name), fp in zip(shard, zs, scores):
            c = cands[m['mid']]
            truth = int(np.flatnonzero(c.src.to_numpy() == 0)[0])
            keep, rank = select(fp, c.doc.to_numpy(np.float64), truth, a.n_keep)
            rows.append(pd.DataFrame(dict(mid=m['mid'], smiles=c.smiles, fpnet=fp)))
            items.append(dict(mid=m['mid'], cands=c.smiles[keep].tolist(), spectra=item_spectra(m['spectra'])))
            logs.append(dict(mid=m['mid'], fold_identity=m['fold_identity'], model=name, spectra=len(m['spectra']), cands=len(c),
                             scored=int(np.isfinite(fp).sum()), kept=int(keep.sum()), truth_rank=rank))
        mids = [m['mid'] for m in shard]
        write_atomic(os.path.join(out, 'shards', f's{k:05d}.csv'),
                     lambda p: pd.concat(rows, ignore_index=True).to_csv(p, index=False, float_format='%.9g'))
        write_atomic(os.path.join(out, 'shards', f's{k:05d}.json'), dump_json(dict(mids=mids, items=items, molecules=logs)))
        cnt = sum(len(cands[x]) for x in mids)
        run.update(n=run['n'] + len(shard), c=run['c'] + cnt, gpu=run['gpu'] + gpu_s, wait=run['wait'] + wait)
        with open(os.path.join(out, 'progress.jsonl'), 'a') as f:
            f.write(json.dumps(dict(shard=k, molecules=len(shard), candidates=cnt, tasks=len(flat), gpu_s=round(gpu_s, 2), wait_s=round(wait, 2),
                                    done=run['n'], elapsed_s=round(time.time() - t_start, 1))) + '\n')
        say(f'shard {k + 1}/{len(shards)}: {len(shard)} molecules, {len(flat)} tasks, logits {gpu_s:.1f}s, waited {wait:.1f}s for scores')

    stopped_by, t_loop, run, pending = 'finished', time.time(), dict(n=0, c=0, gpu=0.0, wait=0.0), None
    todo = [(k, s) for k, s in enumerate(shards) if not shard_done(out, k, [m['mid'] for m in s])]
    pool = get_context('spawn').Pool(a.procs, initializer=init_worker, initargs=(code, bits_path))
    try:
        for k, shard in todo:
            if SIG['pending'] or time.time() > stop_at:
                stopped_by = 'signal' if SIG['pending'] else 'deadline'
                break
            t0 = time.time()
            zs = [logits(m) for m in shard]
            gpu_s = time.time() - t0
            tasks, n = chunks(shard, zs)
            result = pool.map_async(score, tasks, chunksize=1)
            if pending:
                finish(*pending)
            pending = (k, shard, zs, n, result, gpu_s)
        if pending:
            finish(*pending)
        pool.close()
        pool.join()
    except BaseException:
        abort()
    t_loop = time.time() - t_loop
    n_run, c_run, t_gpu, t_cpu = run['n'], run['c'], run['gpu'], run['wait']

    done = [k for k, s in enumerate(shards) if shard_done(out, k, [m['mid'] for m in s])]
    parts = [load_json(os.path.join(out, 'shards', f's{k:05d}.json')) for k in done]
    fp = pd.concat([pd.read_csv(os.path.join(out, 'shards', f's{k:05d}.csv'), keep_default_na=False, na_values={'fpnet': ['']},
                                dtype={'mid': str, 'smiles': str}) for k in done], ignore_index=True) \
        if done else pd.DataFrame(columns=['mid', 'smiles', 'fpnet'])
    items = [x for p in parts for x in p['items']]
    mol = pd.DataFrame([x for p in parts for x in p['molecules']],
                       columns=['mid', 'fold_identity', 'model', 'spectra', 'cands', 'scored', 'kept', 'truth_rank'])
    write_atomic(os.path.join(out, 'fpnet.csv'), lambda p: fp.to_csv(p, index=False, float_format='%.9g'))
    write_atomic(os.path.join(out, 'items.json'), dump_json(items))
    write_atomic(os.path.join(out, 'molecules.csv'), lambda p: mol.to_csv(p, index=False))

    for name in sorted(set(mol.model) - {''}):
        models.setdefault(name, sha256(os.path.join(a.fold_safe, name)))
    truth = {m: c.smiles[c.src == 0].iloc[0] for m, c in cands.items()}
    kept = np.array([len(x['cands']) for x in items])
    spec = mol.spectra.to_numpy() > 0
    n_spec = int(mol.cands[spec].sum())
    res = {'pass': False, 'rule': 'pass = every molecule done, its truth kept, at most n_keep + 1 kept, the checkpoint of its own identity fold, '
                                  'and finite FPNet scores for at least 99% of the candidates of molecules with spectra',
           'molecules': len(items), 'molecules_planned': len(mols), 'kept_median': float(np.median(kept)) if len(kept) else 0.0,
           'kept_max': int(kept.max()) if len(kept) else 0, 'truth_kept': float(np.mean([truth[x['mid']] in x['cands'] for x in items])) if items else 0.0,
           'truth_forced': float(np.mean(~(mol.truth_rank.to_numpy(float) <= a.n_keep))) if len(mol) else 0.0,
           'model_is_own_fold': bool((mol.model[spec] == 'fpnet_fold' + mol.fold_identity[spec].astype(str) + '.pt').all()),
           'candidates': int(mol.cands.sum()), 'scored_share': round(float(mol.scored[spec].sum() / max(n_spec, 1)), 6),
           'no_spectra': int((~spec).sum()), 'duplicates_dropped': int(dropped), 'n_keep': a.n_keep, 'doc_w': DOC_W, 'limit': a.limit,
           'device': a.device, 'autocast': 'float16' if a.device == 'cuda' else 'off', 'numba': have_numba, 'procs': a.procs,
           'models': models, 'stopped_by': stopped_by, 'seconds': round(time.time() - t_start, 1), 'molecules_this_run': n_run,
           'logits_seconds': round(t_gpu, 1), 'scores_seconds': round(t_cpu, 1),
           'molecules_per_s': round(n_run / max(t_loop, 1e-9), 3), 'candidates_per_s': round(c_run / max(t_loop, 1e-9), 1),
           'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if a.device == 'cuda' else 0.0}
    res['pass'] = bool(res['molecules'] == len(mols) and res['truth_kept'] == 1.0 and res['kept_max'] <= a.n_keep + 1
                       and res['model_is_own_fold'] and res['scored_share'] >= 0.99)
    write_atomic(os.path.join(out, 'RESULT.json'), dump_json(res, indent=1))
    say('RESULT', json.dumps(res))
    return 0


if __name__ == '__main__':
    sys.exit(main())
