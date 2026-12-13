"""Provenance: original.

The A100 jobs rj-ice and rj-gl: ICEBERG and GLACIER similarity of every candidate of rj-fpnet's items.json
(docs/05-isomer-rejudge-ranker.md, REJUDGE-PLAN.md Task 4), by the pipeline's own runners. Both job folders hold a byte copy of this
file and of sim_shards.py (the builders refuse a copy that differs, src/casmi_research/campaigns/module_copies.py); --sim picks the simulator.

    python sim_job.py --sim ice|gl --items <rj-fpnet items.json> --assets <casmi26-attributed-v4g-reproduction-assets>
                      --site <simulator site | none> --out <dir> [--procs 2] [--shards-per-proc 8] [--device cuda] [--limit N]
                      [--margin-s 300] [--any-rdkit]

Runners, packages and arguments: sim_shards.runner (the notebook cell uses the same function). Each process runs
    python <runner> <pkg> in.json out.json --device D --budget S --site SITE <sim_shards.runner extra>
Similarity: the runners' score_molecule, the entropy similarity of each covered spectrum to the candidate's predicted spectrum,
averaged over the molecule's spectra that have a prediction (null when none has one). The runners expose no per-spectrum
value.

Site: sim_shards.runner_site. The campaign's {SITE} carries another marker than the casmi26-iceberg wheels give, so the runners
get a private view of it and never install into it.

Shards: the items (the first --limit when not 0) split into procs x shards-per-proc shards (sim_shards.split), run --procs at a
time (sim_shards.run_parallel) until JOB_DEADLINE minus --margin-s. Runner outputs and logs go to <out>/shards and are kept
across a restart with the same --out (finished shards are not run again). SIGTERM or SIGINT stops the runners and writes what
is done. The molecules of a shard that did not finish keep null scores. An exception in this process: traceback ("FAILED") in
the log, the runners killed, exit code 1.

Output in --out: <sim>.json, {mid: {smiles: similarity | null}} for every item and candidate in items.json order;
RESULT.json (pass = at least 95% of the candidate scores non-null; per shard the runner's status, predictions, predictions/s
and peak GPU memory allocated).
"""
import argparse, collections, glob, hashlib, json, os, signal, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_shards

PASS_SHARE = 0.95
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
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path, obj, indent=None):
    tmp = path + '.part'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=indent, allow_nan=False)
    os.replace(tmp, path)


def median(xs):
    xs = sorted(x for x in xs if x)
    return xs[len(xs) // 2] if xs else None


def shard_rows(shards, out_dir):
    rows = []
    for k, s in enumerate(shards):
        path = os.path.join(out_dir, f's{k:05d}.json')
        meta = load_json(path + '.meta.json') or {}
        rows.append(dict(shard=k, molecules=len(s), weight=sum(len(m['cands']) * len(m['spectra']) for m in s),
                         status=meta.get('status') or ('no meta' if os.path.exists(path) else 'not started'),
                         **{f: meta.get(f) for f in ('n_mols_scored', 'n_cands', 'n_scored', 'n_pred', 'n_pred_fail', 'n_bad_smiles', 't_load',
                                                     't_pred', 'pred_per_s', 'max_mem_gb', 'seconds', 'rdkit', 'torch', 'device')},
                         errors=len(meta.get('errors') or [])))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim', required=True, choices=['ice', 'gl']); ap.add_argument('--items', required=True)
    ap.add_argument('--assets', required=True); ap.add_argument('--site', required=True)
    ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out')); ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--shards-per-proc', type=int, default=8); ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--margin-s', type=float, default=300)
    ap.add_argument('--any-rdkit', action='store_true')
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    t_start = time.time()
    out = os.path.abspath(a.out)
    shard_dir = os.path.join(out, 'shards')
    os.makedirs(shard_dir, exist_ok=True)
    stop_at = (float(os.environ.get('JOB_DEADLINE') or 0) or float('inf')) - a.margin_s
    a.assets = os.path.abspath(a.assets)
    runner, pkg, extra = sim_shards.runner(a.sim, a.assets, a.any_rdkit)
    files = {os.path.relpath(p, a.assets).replace(os.sep, '/'): sha256(p) for p in [runner] + sorted(glob.glob(os.path.join(pkg, 'ckpt', '*.pt')))}
    site = sim_shards.runner_site(a.site, os.path.join(a.assets, 'casmi26-iceberg', 'wheels'))

    with open(a.items) as f:
        items = json.load(f)
    items = items[:a.limit] if a.limit else items
    mids = [str(m['mid']) for m in items]
    assert len(set(mids)) == len(mids), 'items.json repeats a molecule'
    shards = sim_shards.split(items, a.procs * a.shards_per_proc)
    say(f'{a.sim}: {len(items)} molecules, {sum(len(m["cands"]) for m in items)} candidates, {sum(not m["spectra"] for m in items)} without spectra; '
        f'{len(shards)} shards, {a.procs} processes on {a.device}; site {site}' + (f' (view of {a.site})' if site != a.site else '') +
        f'; stop at {time.strftime("%H:%M:%S", time.gmtime(stop_at)) + " UTC" if stop_at < float("inf") else "-"}; {json.dumps(files)}')
    earlier = {r['shard'] for r in shard_rows(shards, shard_dir) if r['status'] == 'ok'}
    t_sim = time.time()
    try:
        paths = sim_shards.run_parallel(runner, pkg, site, shards, a.procs, a.device, stop_at - time.time(), extra, workdir=shard_dir,
                                        stop=lambda: SIG['pending'], log=say)
    except BaseException:
        say('FAILED\n' + traceback.format_exc())
        return 1
    t_sim = time.time() - t_sim

    got = sim_shards.merge(paths)
    scores = {mid: {c: got.get(mid, {}).get(c) for c in m['cands']} for mid, m in zip(mids, items)}
    write_json(os.path.join(out, f'{a.sim}.json'), scores)
    rows = shard_rows(shards, shard_dir)
    n_c = sum(len(v) for v in scores.values())
    n_s = sum(x is not None for v in scores.values() for x in v.values())
    status = collections.Counter(r['status'] for r in rows)
    n_pred = sum(r['n_pred'] or 0 for r in rows)
    n_pred_now = sum(r['n_pred'] or 0 for r in rows if r['shard'] not in earlier)
    res = {'pass': bool(n_c and n_s >= PASS_SHARE * n_c), 'rule': f'pass = at least {PASS_SHARE:.0%} of the candidate scores non-null',
           'sim': a.sim, 'molecules': len(items), 'molecules_scored': sum(any(x is not None for x in v.values()) for v in scores.values()),
           'no_spectra': sum(not m['spectra'] for m in items), 'candidates': n_c, 'scored': n_s, 'scored_share': round(n_s / max(n_c, 1), 6),
           'shards': len(shards), 'shard_status': dict(status), 'procs': a.procs, 'device': a.device, 'limit': a.limit,
           'stopped_by': 'signal' if SIG['pending'] else 'deadline' if status.keys() & {'budget', 'not started'} or time.time() > stop_at else 'finished',
           'predictions': n_pred, 'pred_per_s_per_process_median': median(r['pred_per_s'] for r in rows if r['n_pred']),
           'shards_finished_earlier': len(earlier), 'pred_per_s_all_processes': round(n_pred_now / max(t_sim, 1e-9), 2),
           'max_mem_gb_per_process': max((r['max_mem_gb'] or 0 for r in rows), default=0), 'load_s_median': median(r['t_load'] for r in rows),
           'rdkit': sorted({r['rdkit'] for r in rows if r['rdkit']}),
           'sim_seconds': round(t_sim, 1), 'seconds': round(time.time() - t_start, 1),
           'runner_cmd': ['python', os.path.basename(runner), '<pkg>', 'in.json', 'out.json', '--device', a.device.split(':')[0], '--budget', 'S',
                          '--site', 'SITE'] + [os.path.relpath(x, a.assets).replace(os.sep, '/') if os.path.isabs(x) else x for x in extra],
           'site_view': site != a.site, 'files_sha256': files, 'per_shard': rows}
    write_json(os.path.join(out, 'RESULT.json'), res, indent=1)
    say('RESULT', json.dumps({k: v for k, v in res.items() if k != 'per_shard'}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
