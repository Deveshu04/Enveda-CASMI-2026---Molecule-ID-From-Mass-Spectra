"""Provenance: original.

Self-test of the rj-cssm job (run.py) on the first molecules of an rj-fpnet items.json (CPU is enough):

    python src/casmi_research/campaigns/slots/rj/jobs/rj-cssm/selftest.py --items <items.json>
        --trainset <casmi26-rejudge-trainset> --cssm <casmi26-cssm-oof-f0> .. <-f4> [--device cpu] [--out <dir>]

Edge set: the first four items cut to the truth and 11 other candidates; the first without spectra (in molecules.json and
items.json), the second with an unparsable SMILES added. Runs:
- edge: shards of one molecule, --check 5. Expected: exit 0, check ok on the 3 molecules with spectra, cssm.csv in items
  order with NaN exactly for the molecule without spectra and the unparsable SMILES, molecules.csv naming oof_f<fold>.pt with
  that stored fold, pass false (finite share below 99% by construction);
- restart of the edge run: nothing recomputed, outputs byte-identical;
- deadline: JOB_DEADLINE already passed: exit 0, nothing done, check skipped, pass false;
- fault: a shard write fails: FAILED with the traceback, exit 1, earlier shards kept, no RESULT.json; a restart finishes
  with the edge run's cosines;
- fold guard: the folder of one fold holds another fold's checkpoint: FAILED, exit 1;
- spectra guard: an item's precursor differs from molecules.json: FAILED, exit 1;
- real: the first 5 items unchanged, --check 5: exit 0, pass, check ok; prints the largest |difference| to oof_eval.py.
The job folder's copies of rejudge_features.py, common.py and oof_eval.py equal their sources. Prints "selftest ok".
"""
import argparse, filecmp, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
A100 = os.path.normpath(os.path.join(HERE, *[os.pardir] * 5))
SOURCES = {'rejudge_features.py': os.path.join(A100, 'rejudge', 'rejudge_features.py'), 'common.py': os.path.join(A100, 'common.py'),
           'oof_eval.py': os.path.join(A100, 'campaign', 'slots', 'b', 'jobs', 'oof-eval', 'oof_eval.py')}
TIMEOUT_S = 900


def run_py(items, trainset, cssm, out, device, *extra, env=None):
    cmd = [sys.executable, '-X', 'utf8', os.path.join(HERE, 'run.py'), '--items', items, '--trainset', trainset, '--cssm', *cssm,
           '--out', out, '--device', device, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, env=env)
    return r


def ok(r, what):
    assert r.returncode == 0, f'{what}: run.py exited with {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}'
    print(f'{what}: run.py ok', flush=True)


def failed(r, what, text):
    assert r.returncode == 1 and 'FAILED' in r.stdout and text in r.stdout, f'{what}: exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-1500:]}'
    print(f'{what}: FAILED with exit 1 as expected', flush=True)


def read(out):
    cs = pd.read_csv(os.path.join(out, 'cssm.csv'), keep_default_na=False, na_values={'cssm': ['']}, dtype={'mid': str, 'smiles': str})
    log = pd.read_csv(os.path.join(out, 'molecules.csv'), keep_default_na=False, na_values={'model_fold': ['']}, dtype={'mid': str, 'model': str})
    return cs, log, json.load(open(os.path.join(out, 'RESULT.json')))


def edge_set(items, mols, dest):
    by = {m['mid']: m for m in mols}
    its, ms = [], []
    for i, x in enumerate(items[:4]):
        m = dict(by[x['mid']])
        cands = [s for s in x['cands'] if s == m['smiles']] + [s for s in x['cands'] if s != m['smiles']][:11]
        cands = [s for s in x['cands'] if s in set(cands)]
        x = dict(x, cands=cands + (['C1CC'] if i == 1 else []))
        if i == 0:
            x, m = dict(x, spectra=[]), dict(m, spectra=[])
        its.append(x)
        ms.append(m)
    os.makedirs(dest, exist_ok=True)
    json.dump(ms, open(os.path.join(dest, 'molecules.json'), 'w'))
    json.dump(its, open(os.path.join(dest, 'items.json'), 'w'))
    return its, ms


def check_edge(out, its, ms):
    cs, log, res = read(out)
    assert cs.mid.tolist() == [x['mid'] for x in its for _ in x['cands']] and cs.smiles.tolist() == [s for x in its for s in x['cands']], 'cssm.csv rows'
    for x, m in zip(its, ms):
        v = cs.cssm[cs.mid == x['mid']].to_numpy()
        parsable = np.array([Chem.MolFromSmiles(s) is not None for s in x['cands']])
        if m['spectra']:
            assert np.isfinite(v[parsable]).all() and np.isnan(v[~parsable]).all() and (np.abs(v[parsable]) <= 1 + 1e-6).all(), x['mid']
        else:
            assert np.isnan(v).all(), f'{x["mid"]}: cosines without spectra'
        row = log[log.mid == x['mid']].iloc[0]
        want = f'oof_f{m["fold_scaffold"]}.pt' if m['spectra'] else ''
        assert row.model == want and (row.model_fold == m['fold_scaffold'] if m['spectra'] else pd.isna(row.model_fold)), (x['mid'], row.to_dict())
        assert row.cands == len(x['cands']) and row.scored == int(np.isfinite(v).sum()), x['mid']
    n = len(cs)
    assert res['molecules'] == 4 and res['no_spectra'] == 1 and res['unscored_with_spectra'] == 1 and res['model_is_own_fold'], res
    assert res['finite'] == n - len(its[0]['cands']) - 1 and res['candidates_planned'] == n and not res['pass'], res
    assert res['check']['ok'] and res['check']['molecules'] == 3, res['check']
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True); ap.add_argument('--trainset', required=True)
    ap.add_argument('--cssm', required=True, nargs=5); ap.add_argument('--device', default='cpu'); ap.add_argument('--out')
    a = ap.parse_args()
    for f, src in SOURCES.items():
        assert filecmp.cmp(os.path.join(HERE, f), src, shallow=False), f'{f} differs from {src}'
    out = a.out or tempfile.mkdtemp(prefix='rj-cssm-selftest-')
    items = json.load(open(a.items))
    mols = json.load(open(os.path.join(a.trainset, 'molecules.json')))
    edge = os.path.join(out, 'edge_set')
    its, ms = edge_set(items, mols, edge)
    e_items = os.path.join(edge, 'items.json')

    eout = os.path.join(out, 'edge')
    r = run_py(e_items, edge, a.cssm, eout, a.device, '--shard-size', '1', '--check', '5')
    ok(r, 'edge')
    assert 'check ok' in r.stdout, r.stdout[-2000:]
    ref = check_edge(eout, its, ms)
    files = ('cssm.csv', 'molecules.csv', 'progress.jsonl')
    before = {f: open(os.path.join(eout, f), 'rb').read() for f in files}
    assert before['progress.jsonl'].count(b'\n') == 4, 'progress.jsonl: one line per shard'

    ok(run_py(e_items, edge, a.cssm, eout, a.device, '--shard-size', '1', '--check', '5'), 'restart')
    assert {f: open(os.path.join(eout, f), 'rb').read() for f in files} == before, 'a restart changed the outputs'
    assert json.load(open(os.path.join(eout, 'RESULT.json')))['molecules_this_run'] == 0, 'a restart recomputed finished shards'

    dout = os.path.join(out, 'deadline')
    r = run_py(e_items, edge, a.cssm, dout, a.device, '--shard-size', '1', '--check', '5', env=dict(os.environ, JOB_DEADLINE=str(time.time() - 1)))
    ok(r, 'deadline')
    cs, log, res = read(dout)
    assert len(cs) == 0 and len(log) == 0 and res['stopped_by'] == 'deadline' and not res['pass'] and res['check']['molecules'] == 0, res

    fout = os.path.join(out, 'fault')
    os.makedirs(os.path.join(fout, 'shards', 's00001.json.part'))
    failed(run_py(e_items, edge, a.cssm, fout, a.device, '--shard-size', '1'), 'fault', 's00001.json.part')
    shards = os.listdir(os.path.join(fout, 'shards'))
    assert 's00000.json' in shards and 's00001.json' not in shards and not os.path.exists(os.path.join(fout, 'RESULT.json')), shards
    os.rmdir(os.path.join(fout, 'shards', 's00001.json.part'))
    ok(run_py(e_items, edge, a.cssm, fout, a.device, '--shard-size', '1'), 'restart after the fault')
    cs = read(fout)[0]
    assert cs[['mid', 'smiles']].equals(ref[['mid', 'smiles']]) and np.allclose(cs.cssm, ref.cssm, rtol=0, atol=1e-6, equal_nan=True), 'restart after the fault'

    k = ms[1]['fold_scaffold']
    wrong = os.path.join(out, f'wrong-f{k}')
    os.makedirs(wrong, exist_ok=True)
    other = (k + 1) % 5
    try:
        os.link(os.path.join(a.cssm[other], f'oof_f{other}.pt'), os.path.join(wrong, f'oof_f{k}.pt'))
    except OSError:
        shutil.copy(os.path.join(a.cssm[other], f'oof_f{other}.pt'), os.path.join(wrong, f'oof_f{k}.pt'))
    dirs = list(a.cssm)
    dirs[k] = wrong
    failed(run_py(e_items, edge, dirs, os.path.join(out, 'fold-guard'), a.device), 'fold guard', f'stores fold {other}, not {k}')

    bad = json.load(open(e_items))
    bad[2]['spectra'][0]['prec'] += 0.001
    b_items = os.path.join(out, 'items_bad.json')
    json.dump(bad, open(b_items, 'w'))
    failed(run_py(b_items, edge, a.cssm, os.path.join(out, 'spectra-guard'), a.device), 'spectra guard', 'differ from molecules.json')

    real = os.path.join(out, 'real')
    r = run_py(a.items, a.trainset, a.cssm, real, a.device, '--limit', '5', '--check', '5')
    ok(r, 'real')
    cs, log, res = read(real)
    assert res['pass'] and res['check']['ok'] and res['check']['molecules'] == 5 and res['molecules'] == 5 and res['finite_share'] == 1.0, res
    assert log.model.tolist() == [f'oof_f{m["fold_scaffold"]}.pt' for m in mols[:5]] and log.mid.tolist() == [x['mid'] for x in items[:5]], log
    print(f'real: folds {res["check"]["folds"]}, max |truth cosine - oof_eval.py| {res["check"]["max_abs_diff"]:.3g}, '
          f'{res["molecules_per_s"]} molecules/s on {a.device}', flush=True)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    main()
