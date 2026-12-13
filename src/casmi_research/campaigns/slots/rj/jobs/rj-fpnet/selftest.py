"""Provenance: original.

Self-test of the rj-fpnet job (run.py) on the first molecules of casmi26-rejudge-trainset:

    python src/casmi_research/campaigns/slots/rj/jobs/rj-fpnet/selftest.py --trainset <dir> --fold-safe <dir>
        --assets <dir> [--limit 20] [--device cpu] [--out <dir>]

run.py runs with 2 scoring processes, shards of 2 molecules and tasks of 100 SMILES (a molecule spans several tasks).
Run 1: run.py on the first --limit molecules. Run 2: run.py on an edge-case training set made from the first three of them:
one without spectra; one cut to 30 candidates plus an unparsable SMILES, a second row with a competitor's SMILES and a
second row with the truth's SMILES; the third unchanged; then run 2 again on its own output (a restart: nothing recomputed,
outputs unchanged). Fault run (`fault`): a shard write fails while scoring tasks run; run.py must log FAILED and exit 1
within the subprocess timeout, and a restart must finish with the same outputs (FPNet scores within 1e-3). Checks per
molecule: items.json holds the truth, at most N_KEEP + 1 candidates, exactly the first N_KEEP by fpnet_z + 0.25 doc_z
(recomputed here from fpnet.csv and cands.csv; z over the candidates with a finite score, the rest last, ties in file
order) plus the truth, and the measured precursors of the molecule's spectra; fpnet.csv holds every distinct candidate
SMILES once, finite for every parsable one when the molecule has spectra; molecules.csv names fpnet_fold<fold_identity>.pt
as the model that scored it (none without spectra). The job's rejudge_features.py equals src/casmi_research/rejudge/rejudge_features.py.
Prints `selftest ok`.
"""
import argparse, filecmp, json, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.normpath(os.path.join(HERE, *[os.pardir] * 5, 'rejudge', 'rejudge_features.py'))
N_KEEP, DOC_W, FAULT_TIMEOUT_S, FPNET_ATOL = 120, 0.25, 900, 1e-3
SPEC_KEYS = {'mz', 'it', 'prec', 'adduct', 'mode', 'instrument', 'ce_ev', 'ce_orig', 'ce_units'}


def run_py(a, trainset, out, limit, shard_size=2):
    cmd = [sys.executable, '-X', 'utf8', os.path.join(HERE, 'run.py'), '--trainset', trainset, '--fold-safe', a.fold_safe, '--assets', a.assets,
           '--out', out, '--limit', str(limit), '--device', a.device, '--procs', '2', '--shard-size', str(shard_size), '--chunk', '100']
    return subprocess.run(cmd, capture_output=True, text=True, timeout=FAULT_TIMEOUT_S)


def run(a, trainset, out, limit, shard_size=2):
    r = run_py(a, trainset, out, limit, shard_size)
    assert r.returncode == 0, f'run.py exited with {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}'
    print(f'run.py ok: {out}', flush=True)


def fault(a, out, reference):
    """Shards of one molecule; shard 1's temporary file path is made a directory, so its write fails in the main process
    while shard 2's tasks are queued or running. run.py must print FAILED with the traceback and exit 1 (not hang:
    subprocess timeout), leave shard 0 written and shard 1 not; a restart without the obstacle must finish with items.json
    and molecules.csv byte-identical to `reference` (a separate run of the same molecules) and FPNet scores within
    FPNET_ATOL (CPU torch logits differ between processes by float32 rounding on Linux: up to 3e-5 seen)."""
    os.makedirs(os.path.join(out, 'shards', 's00001.csv.part'))
    t = time.time()
    r = run_py(a, a.trainset, out, 3, shard_size=1)
    shards = os.path.join(out, 'shards')
    assert r.returncode == 1 and 'FAILED' in r.stdout and 's00001.csv.part' in r.stdout, f'exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-1500:]}'
    assert os.path.exists(os.path.join(shards, 's00000.json')) and not os.path.exists(os.path.join(shards, 's00001.json')), os.listdir(shards)
    assert not os.path.exists(os.path.join(out, 'RESULT.json')), 'outputs written after a failure'
    print(f'fault: run.py exited 1 after {time.time() - t:.0f}s with the traceback logged', flush=True)
    os.rmdir(os.path.join(shards, 's00001.csv.part'))
    run(a, a.trainset, out, 3, shard_size=1)
    for f in ('items.json', 'molecules.csv'):
        assert open(os.path.join(out, f), 'rb').read() == open(os.path.join(reference, f), 'rb').read(), f'restart after the fault: {f} differs'
    x, y = (pd.read_csv(os.path.join(d, 'fpnet.csv'), keep_default_na=False, na_values={'fpnet': ['']}) for d in (out, reference))
    assert x[['mid', 'smiles']].equals(y[['mid', 'smiles']]) and np.allclose(x.fpnet, y.fpnet, rtol=0, atol=FPNET_ATOL, equal_nan=True), \
        f'restart after the fault: fpnet.csv differs (max {np.nanmax(np.abs(x.fpnet - y.fpnet)):.3g})'


def read_cands(trainset, mids):
    parts = [c[c.mid.isin(mids)] for c in pd.read_csv(os.path.join(trainset, 'cands.csv'), usecols=['mid', 'smiles', 'src', 'doc'],
                                                         keep_default_na=False, chunksize=500_000)]
    return pd.concat(parts, ignore_index=True)


def unique_rows(c):
    """Rows of one molecule, one per SMILES: the truth's row, else the first in file order; file order kept."""
    return c.sort_values('src', key=lambda s: s != 0, kind='stable').drop_duplicates('smiles').sort_index()


def z(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def check(trainset, out, limit):
    mols = json.load(open(os.path.join(trainset, 'molecules.json')))
    mols = mols[:limit] if limit else mols
    cands = read_cands(trainset, {m['mid'] for m in mols})
    fp = pd.read_csv(os.path.join(out, 'fpnet.csv'), keep_default_na=False, na_values={'fpnet': ['', 'nan', 'NaN']})
    items = json.load(open(os.path.join(out, 'items.json')))
    log = pd.read_csv(os.path.join(out, 'molecules.csv'), keep_default_na=False).set_index('mid')
    res = json.load(open(os.path.join(out, 'RESULT.json')))
    assert [it['mid'] for it in items] == [m['mid'] for m in mols], 'items.json molecules'
    assert res['pass'] and res['molecules'] == len(mols) and res['truth_kept'] == 1.0, res
    assert list(fp.columns) == ['mid', 'smiles', 'fpnet'], list(fp.columns)
    assert not fp.duplicated(['mid', 'smiles']).any(), 'fpnet.csv rows not unique'
    for m, it in zip(mols, items):
        mid = m['mid']
        c = unique_rows(cands[cands.mid == mid])
        truth = c.smiles[c.src == 0]
        assert len(truth) == 1, mid
        truth = truth.iloc[0]
        f = fp[fp.mid == mid].set_index('smiles').fpnet
        assert sorted(f.index) == sorted(c.smiles), f'{mid}: fpnet.csv candidates'
        sc = f.reindex(c.smiles).to_numpy(np.float64)
        parsable = np.array([Chem.MolFromSmiles(s) is not None for s in c.smiles])
        assert np.isnan(sc[~parsable]).all(), f'{mid}: score for an unparsable SMILES'
        if m['spectra']:
            assert np.isfinite(sc[parsable]).all(), f'{mid}: NaN for a parsable SMILES'
        else:
            assert np.isnan(sc).all(), f'{mid}: scores without spectra'
        ok = np.isfinite(sc)
        ch = np.full(len(sc), -np.inf)
        if ok.any():
            ch[ok] = z(sc[ok]) + DOC_W * z(c.doc.to_numpy(np.float64)[ok])
        smi = c.smiles.to_numpy()
        want = set(smi[np.argsort(-ch, kind='stable')[:N_KEEP]]) | {truth}
        assert truth in it['cands'] and len(it['cands']) <= N_KEEP + 1 and len(set(it['cands'])) == len(it['cands']), mid
        assert set(it['cands']) == want, f'{mid}: kept set differs from the channel rule ({len(set(it["cands"]) ^ want)} differ)'
        assert [s for s in smi if s in want] == it['cands'], f'{mid}: kept candidates not in file order'
        assert len(it['spectra']) == len(m['spectra']) and all(set(s) == SPEC_KEYS for s in it['spectra']), f'{mid}: spectra fields'
        assert [s['prec'] for s in it['spectra']] == [s['prec'] for s in m['spectra']], f'{mid}: precursors'
        assert [s['ce_ev'] for s in it['spectra']] == [s['ce'] for s in m['spectra']], f'{mid}: energies'
        assert all(s['mode'] == 'positive' and s['adduct'] == '[M+H]+' for s in it['spectra']), mid
        model = f'fpnet_fold{m["fold_identity"]}.pt' if m['spectra'] else ''
        assert log.loc[mid, 'model'] == model, f'{mid}: model {log.loc[mid, "model"]!r}, fold_identity {m["fold_identity"]}'
        assert log.loc[mid, 'kept'] == len(it['cands']), mid
    return mols, cands, fp, items, res


def edge_trainset(trainset, mols, dest):
    """molecules.json and cands.csv of three molecules: no spectra; 30 candidates plus three edge rows; unchanged."""
    os.makedirs(dest, exist_ok=True)
    m0, m1, m2 = mols[:3]
    json.dump([dict(m0, spectra=[]), m1, m2], open(os.path.join(dest, 'molecules.json'), 'w'))
    full = pd.read_csv(os.path.join(trainset, 'cands.csv'), keep_default_na=False, chunksize=500_000)
    c = pd.concat([x[x.mid.isin({m0['mid'], m1['mid'], m2['mid']})] for x in full], ignore_index=True)
    c1 = c[c.mid == m1['mid']]
    c1 = pd.concat([c1[c1.src == 0], c1[c1.src != 0].head(29)]).sort_index()
    rival = c1[c1.src != 0].iloc[0]
    extra = pd.DataFrame([dict(rival, pid=-1, smiles='C1CC', key14='EDGEUNPARSABLE', src=1, doc=0.0),
                          dict(rival, pid=-2, key14='EDGEDUPLICATE0', src=2),
                          dict(rival, pid=-3, smiles=c1.smiles[c1.src == 0].iloc[0], key14='EDGETRUTHDUPLI', src=2, doc=9.0)])
    out = pd.concat([c[c.mid == m0['mid']], c1, extra, c[c.mid == m2['mid']]], ignore_index=True)
    out.to_csv(os.path.join(dest, 'cands.csv'), index=False)
    return rival.smiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trainset', required=True); ap.add_argument('--fold-safe', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--limit', type=int, default=20); ap.add_argument('--device', default='cpu'); ap.add_argument('--out')
    a = ap.parse_args()
    assert a.limit >= 3, '--limit must be at least 3'
    assert filecmp.cmp(os.path.join(HERE, 'rejudge_features.py'), SOURCE, shallow=False), f'rejudge_features.py differs from {SOURCE}'
    out = a.out or tempfile.mkdtemp(prefix='rj-fpnet-selftest-')

    run(a, a.trainset, os.path.join(out, 'run'), a.limit)
    mols, *_ = check(a.trainset, os.path.join(out, 'run'), a.limit)
    ref = os.path.join(out, 'run')
    if a.limit != 3:
        ref = os.path.join(out, 'run3')
        run(a, a.trainset, ref, 3)
    fault(a, os.path.join(out, 'fault'), ref)

    edge, eout = os.path.join(out, 'edge_trainset'), os.path.join(out, 'edge')
    rival = edge_trainset(a.trainset, mols, edge)
    run(a, edge, eout, 0)
    emols, cands, fp, items, res = check(edge, eout, 0)
    files = ('fpnet.csv', 'items.json', 'molecules.csv', 'progress.jsonl')
    before = {f: open(os.path.join(eout, f), 'rb').read() for f in files}
    assert before['progress.jsonl'].count(b'\n') == 2, 'progress.jsonl: one line per shard'
    run(a, edge, eout, 0)
    assert {f: open(os.path.join(eout, f), 'rb').read() for f in files} == before, 'a restart changed the outputs'
    assert json.load(open(os.path.join(eout, 'RESULT.json')))['molecules_this_run'] == 0, 'a restart recomputed finished shards'
    m0, m1 = emols[0]['mid'], emols[1]['mid']
    assert fp[fp.mid == m0].fpnet.isna().all() and items[0]['spectra'] == [], 'molecule without spectra'
    f1 = fp[fp.mid == m1].set_index('smiles').fpnet
    assert np.isnan(f1['C1CC']) and np.isfinite(f1[rival]) and len(f1) == 31, 'edge rows of the cut molecule'
    assert len(items[1]['cands']) == 31 and 'C1CC' in items[1]['cands'], 'all 31 distinct candidates of the cut molecule kept'
    assert res['duplicates_dropped'] == 2 and res['no_spectra'] == 1, res
    print('selftest ok', flush=True)


if __name__ == '__main__':
    main()
