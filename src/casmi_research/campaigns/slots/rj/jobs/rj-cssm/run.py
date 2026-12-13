"""Provenance: original.

rj-cssm: cosine of the out-of-fold contrastive spectrum-structure model (CSSM) for every candidate of rj-fpnet's
items.json (docs/05-isomer-rejudge-ranker.md, REJUDGE-PLAN.md Task 5).

    python run.py --items <rj-fpnet items.json> --trainset <casmi26-rejudge-trainset> --cssm <casmi26-cssm-oof-f0> .. <-f4>
                  --out <dir> [--limit N] [--device cpu] [--shard-size 100] [--margin-s 120] [--check K]

Model: a molecule's cosines come from oof_f<k>.pt of the k-th --cssm folder alone, k = its fold_scaffold in molecules.json
(the `fold` of casmi26-folds; model k never trained on fold k nor on the training structures within Tanimoto 0.8 of it:
docs/03-contrastive-encoders.md, train_cssm.py --fold k --nn-drop train). The `fold` stored in the checkpoint must equal k, else the
job fails. Loaded as oof_eval.py:38-40 (torch.load weights_only, CSSM(len(vocab), **config), vocab {adduct: index}) and
run in float32 without autocast on --device, the CPU by default with JOB_CORES torch threads: CPU cosines agree across
machines to about 1e-7, a T4 GPU's differ from them by up to 2e-4 (jobtest of Nov 25), so the notebook cell computes them
on the CPU too. Cosines: rejudge_features.cssm_cosines (this folder's copy of src/casmi_research/rejudge/rejudge_features.py; CSSM from
its copy of src/casmi_research/encoders/standalone/common.py).

Candidates: items.json `cands` (rj-fpnet's kept set, the truth included), the first --limit items when not 0. Spectra: the
molecule's spectra in molecules.json ({mz, it, prec, adduct, ce}, the form the notebook cell passes for test lists); they
must equal the item's (mz, it, prec, adduct, ce = ce_ev, same order), else the job fails before scoring.

Output in --out:
- cssm.csv: mid, smiles, cssm for every candidate of every molecule done, in items.json order (empty for an unparsable
  SMILES and for a molecule without spectra);
- molecules.csv: mid, fold_scaffold, model (the checkpoint file that scored it, empty without spectra), model_fold (the
  `fold` stored in it), spectra, cands, scored;
- progress.jsonl (one line per shard) and RESULT.json (the pass rule is in it).
Shards of --shard-size molecules are written atomically to <out>/shards as they finish, so a restart with the same --out
continues (a shard counts as done when its molecules and candidates are the current ones). JOB_DEADLINE (minus --margin-s),
SIGTERM and SIGINT stop the job before its next shard; the outputs are written from the shards that exist. An exception
prints its traceback ("FAILED") and exits with code 1 (finished shards stay).

--check K: for the first K molecules done that have spectra, the checkpoint of fold_scaffold is loaded again on the CPU as
oof_eval.py:38-40 does and must carry that fold, molecules.csv must name it, and the truth's cosine in cssm.csv must equal
oof_eval.py's own computation within CHECK_TOL: `tokens` and `fp_bits` read from this folder's byte copy of
slots/b/jobs/oof-eval/oof_eval.py, then its scoring lines 140-148. Prints "check ok" or "check FAILED" (exit code 1) with
the largest difference; RESULT.json `check` holds it.
"""
import argparse, ast, hashlib, json, os, signal, sys, time, traceback
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_TOL, PASS_SHARE = 1e-5, 0.99
SIG = dict(pending=False)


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


def load_json(path):
    with open(path) as f:
        return json.load(f)


def try_json(path):
    try:
        return load_json(path)
    except (OSError, ValueError):
        return None


def write_atomic(path, write):
    tmp = path + '.part'
    write(tmp)
    os.replace(tmp, path)


def dump_json(obj, indent=None):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f, indent=indent, allow_nan=False)
    return write


def same_spectra(train, item):
    return len(train) == len(item) and all(
        s['mz'] == t['mz'] and s['it'] == t['it'] and float(s['prec']) == float(t['prec']) and s['adduct'] == t['adduct']
        and [float(e) for e in s['ce']] == [float(e) for e in t['ce_ev']] for s, t in zip(train, item))


def checkpoint(dirs, k):
    return os.path.join(dirs[k], f'oof_f{k}.pt')


def shard_path(out, k):
    return os.path.join(out, 'shards', f's{k:05d}.json')


def shard_done(out, k, shard):
    s = try_json(shard_path(out, k))
    return s is not None and [(r['mid'], r['smiles']) for r in s['molecules']] == [(x['mid'], x['cands']) for x in shard]


def oof_eval_functions(path, fp_bits_n):
    """`tokens` and `fp_bits`, taken verbatim from oof_eval.py."""
    tree = ast.parse(open(path, encoding='utf-8').read())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('fp_bits', 'tokens')]
    ns = dict(np=np, FP_BITS=fp_bits_n)
    exec(compile(ast.Module(body, []), path, 'exec'), ns)
    return ns['tokens'], ns['fp_bits']


def check(a, out, mols, torch, F, common):
    """--check K (module docstring)."""
    tokens, fp_bits = oof_eval_functions(os.path.join(HERE, 'oof_eval.py'), common.FP_BITS)
    cs = pd.read_csv(os.path.join(out, 'cssm.csv'), keep_default_na=False, na_values={'cssm': ['']}, dtype={'mid': str, 'smiles': str})
    val = dict(zip(zip(cs.mid, cs.smiles), cs.cssm.to_numpy(np.float64)))
    log = pd.read_csv(os.path.join(out, 'molecules.csv'), keep_default_na=False, dtype={'mid': str, 'model': str})
    picks = log.mid[log.spectra > 0].tolist()[:a.check]
    nets, rows = {}, []
    for mid in picks:
        m = mols[mid]
        k = int(m['fold_scaffold'])
        path = checkpoint(a.cssm, k)
        if path not in nets:
            c = torch.load(path, map_location='cpu', weights_only=True)
            net = common.CSSM(len(c['vocab']), **c['config']).eval(); net.load_state_dict(c['model'])
            nets[path] = (net, {x: i for i, x in enumerate(c['vocab'])}, int(c['fold']))
        net, vocab, fold = nets[path]
        toks = [tokens(s) for s in m['spectra']]
        bits = torch.from_numpy(np.unpackbits(np.frombuffer(fp_bits(m['smiles']), np.uint8).reshape(1, -1), axis=1)[:, :common.FP_BITS].astype(np.float32))
        with torch.no_grad():
            e = net(torch.from_numpy(np.stack([t[0] for t in toks])), torch.from_numpy(np.stack([t[1] for t in toks])),
                    torch.tensor([t[2] for t in toks], dtype=torch.float32), torch.tensor([vocab.get(t[3], 0) for t in toks]),
                    torch.from_numpy(np.stack([t[4] for t in toks])))[1]
            q = F.normalize(e.mean(0), dim=0)
            ref = float((net.embed_mol(bits) @ q).numpy().astype(np.float64)[0])
        got = float(val.get((mid, m['smiles']), np.nan))
        named = log.model[log.mid == mid].iloc[0]
        diff = abs(got - ref)
        rows.append(dict(mid=mid, fold_scaffold=k, checkpoint_fold=fold, model=named, cssm=got if np.isfinite(got) else None,
                         oof_eval=ref if np.isfinite(ref) else None,
                         diff=diff if np.isfinite(diff) else None, ok=bool(fold == k and named == f'oof_f{k}.pt' and np.isfinite(diff) and diff <= CHECK_TOL)))
    diffs = [r['diff'] for r in rows if r['diff'] is not None]
    res = dict(molecules=len(rows), tol=CHECK_TOL, device_job=a.device, device_reference='cpu', folds=sorted({r['fold_scaffold'] for r in rows}),
               max_abs_diff=max(diffs) if diffs else None, missing=len(rows) - len(diffs), ok=all(r['ok'] for r in rows) if rows else None,
               failed=[r for r in rows if not r['ok']][:5])
    if not rows:
        say('check skipped: no molecule with spectra done')
    else:
        say(f'check {"ok" if res["ok"] else "FAILED"}: {len(rows)} molecules, folds {res["folds"]}, max |truth cosine - oof_eval.py| '
            f'{"-" if res["max_abs_diff"] is None else format(res["max_abs_diff"], ".3g")} (tol {CHECK_TOL:g}), {res["missing"]} without a value'
            + ('' if res['ok'] else f'; {res["failed"]}'))
    return res


def run(a):
    t_start = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, 'shards'), exist_ok=True)
    stop_at = (float(os.environ.get('JOB_DEADLINE') or 0) or float('inf')) - a.margin_s
    sys.path.insert(0, HERE)
    import torch
    import torch.nn.functional as F
    import common
    import rejudge_features as RF
    if a.device == 'cpu':
        torch.set_num_threads(max(1, int(os.environ.get('JOB_CORES') or os.cpu_count())))

    mols ={m['mid']: m for m in load_json(os.path.join(a.trainset, 'molecules.json'))}
    items = load_json(a.items)
    items = items[:a.limit] if a.limit else items
    mids = [x['mid'] for x in items]
    assert len(set(mids)) == len(mids), 'items.json repeats a molecule'
    absent = [x for x in mids if x not in mols]
    assert not absent, f'{len(absent)} items.json molecules not in molecules.json: {absent[:5]}'
    bad = [x for x in mids if not isinstance(mols[x]['fold_scaffold'], int) or not 0 <= mols[x]['fold_scaffold'] < len(a.cssm)]
    assert not bad, f'{len(bad)} molecules without a fold_scaffold in 0..{len(a.cssm) - 1}: {bad[:5]}'
    differ = [x['mid'] for x in items if not same_spectra(mols[x['mid']]['spectra'], x['spectra'])]
    assert not differ, f'{len(differ)} molecules whose items.json spectra differ from molecules.json: {differ[:5]}'
    shards = [items[i:i + a.shard_size] for i in range(0, len(items), a.shard_size)]
    items_sha = sha256(a.items)
    say(f'{len(items)} molecules, {sum(len(x["cands"]) for x in items)} candidates, {sum(not x["spectra"] for x in items)} without spectra, '
        f'{len(shards)} shards of {a.shard_size}; device {a.device}, float32, {torch.get_num_threads()} threads, torch {torch.__version__}; items {a.items} (sha256 {items_sha[:12]}); '
        f'stop at {time.strftime("%H:%M:%S", time.gmtime(stop_at)) + " UTC" if np.isfinite(stop_at) else "-"}')

    nets, models, run_ = {}, {}, dict(n=0, c=0, load=0.0)

    def model(k):
        """(net on --device, adduct vocabulary, checkpoint file name, its stored fold) of fold k."""
        if k not in nets:
            t0 = time.time()
            path = checkpoint(a.cssm, k)
            name = os.path.basename(path)
            models[name] = sha256(path)
            c = torch.load(path, map_location='cpu', weights_only=True)
            if int(c['fold']) != k:
                raise RuntimeError(f'{path} stores fold {c["fold"]}, not {k}')
            net = common.CSSM(len(c['vocab']), **c['config']).eval()
            net.load_state_dict(c['model'])
            nets[k] = (net.to(a.device), {x: i for i, x in enumerate(c['vocab'])}, name, int(c['fold']))
            run_['load'] += time.time() - t0
            say(f'{name} loaded: fold {c["fold"]}, step {c.get("step")}, config {c["config"]}, sha256 {models[name][:12]}')
        return nets[k]

    stopped_by, t_loop = 'finished', time.time()
    for k, shard in enumerate(shards):
        if shard_done(out, k, shard):
            continue
        if SIG['pending'] or time.time() > stop_at:
            stopped_by = 'signal' if SIG['pending'] else 'deadline'
            break
        t0 = time.time()
        recs = []
        for x in shard:
            m = mols[x['mid']]
            net, idx, name, fold = model(m['fold_scaffold']) if m['spectra'] else (None, None, '', None)
            v = RF.cssm_cosines(net, idx, m['spectra'], x['cands']) if m['spectra'] else np.full(len(x['cands']), np.nan)
            recs.append(dict(mid=x['mid'], fold_scaffold=m['fold_scaffold'], model=name, model_fold=fold, spectra=len(m['spectra']),
                             smiles=x['cands'], cssm=[float(y) if np.isfinite(y) else None for y in v]))
        write_atomic(shard_path(out, k), dump_json(dict(shard=k, molecules=recs)))
        cnt = sum(len(x['cands']) for x in shard)
        run_.update(n=run_['n'] + len(shard), c=run_['c'] + cnt)
        with open(os.path.join(out, 'progress.jsonl'), 'a') as f:
            f.write(json.dumps(dict(shard=k, molecules=len(shard), candidates=cnt, seconds=round(time.time() - t0, 2), done=run_['n'],
                                    elapsed_s=round(time.time() - t_start, 1))) + '\n')
        say(f'shard {k + 1}/{len(shards)}: {len(shard)} molecules, {cnt} candidates, {time.time() - t0:.1f}s')
    t_loop = time.time() - t_loop

    recs = [r for k, s in enumerate(shards) if shard_done(out, k, s) for r in load_json(shard_path(out, k))['molecules']]
    cs = pd.DataFrame(dict(mid=[r['mid'] for r in recs for _ in r['smiles']], smiles=[s for r in recs for s in r['smiles']],
                           cssm=np.array([np.nan if v is None else v for r in recs for v in r['cssm']], np.float64)))
    mol = pd.DataFrame([dict(mid=r['mid'], fold_scaffold=r['fold_scaffold'], model=r['model'], model_fold=r['model_fold'], spectra=r['spectra'],
                             cands=len(r['smiles']), scored=sum(v is not None for v in r['cssm'])) for r in recs],
                       columns=['mid', 'fold_scaffold', 'model', 'model_fold', 'spectra', 'cands', 'scored'])
    mol['model_fold'] = mol.model_fold.astype('Int64')
    write_atomic(os.path.join(out, 'cssm.csv'), lambda p: cs.to_csv(p, index=False, float_format='%.9g'))
    write_atomic(os.path.join(out, 'molecules.csv'), lambda p: mol.to_csv(p, index=False))

    for name in sorted({r['model'] for r in recs} - {''} - set(models)):
        models[name] = sha256(os.path.join(a.cssm[int(name[len('oof_f'):-len('.pt')])], name))
    n_plan = sum(len(x['cands']) for x in items)
    n_fin = int(np.isfinite(cs.cssm.to_numpy()).sum())
    spec = [r for r in recs if r['spectra']]
    res = {'pass': False, 'rule': f'pass = every molecule with spectra scored by the checkpoint of its own fold_scaffold (named oof_f<k>.pt, stored '
                                  f'fold k) and finite cosines for at least {PASS_SHARE:.0%} of the candidates of items.json, and --check not failed',
           'molecules': len(recs), 'molecules_planned': len(items), 'candidates': len(cs), 'candidates_planned': n_plan, 'finite': n_fin,
           'finite_share': round(n_fin / max(n_plan, 1), 6), 'no_spectra': len(recs) - len(spec),
           'unscored_with_spectra': sum(r['cssm'].count(None) for r in spec),
           'model_is_own_fold': all(r['model'] == f'oof_f{r["fold_scaffold"]}.pt' and r['model_fold'] == r['fold_scaffold'] for r in spec),
           'models': dict(sorted(models.items())), 'items_sha256': items_sha, 'device': a.device, 'dtype': 'float32, no autocast',
           'limit': a.limit, 'shard_size': a.shard_size, 'stopped_by': stopped_by, 'molecules_this_run': run_['n'],
           'candidates_this_run': run_['c'], 'load_seconds': round(run_['load'], 1), 'loop_seconds': round(t_loop, 1),
           'molecules_per_s': round(run_['n'] / max(t_loop, 1e-9), 3), 'candidates_per_s': round(run_['c'] / max(t_loop, 1e-9), 1),
           'peak_gpu_allocated_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if a.device.startswith('cuda') else 0.0,
           'torch': torch.__version__, 'threads': torch.get_num_threads(), 'check': check(a, out, mols, torch, F, common) if a.check else None}
    res['pass'] = bool(res['model_is_own_fold'] and res['finite_share'] >= PASS_SHARE and (res['check'] or {}).get('ok') is not False)
    res['seconds'] = round(time.time() - t_start, 1)
    write_atomic(os.path.join(out, 'RESULT.json'), dump_json(res, indent=1))
    say('RESULT', json.dumps(res))
    return 1 if (res['check'] or {}).get('ok') is False else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True); ap.add_argument('--trainset', required=True)
    ap.add_argument('--cssm', required=True, nargs=5, help='the folders of casmi26-cssm-oof-f0 .. f4, in fold order')
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out')); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--shard-size', type=int, default=100)
    ap.add_argument('--margin-s', type=float, default=120); ap.add_argument('--check', type=int, default=0)
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    try:
        return run(a)
    except BaseException:
        say('FAILED\n' + traceback.format_exc())
        return 1


if __name__ == '__main__':
    sys.exit(main())
