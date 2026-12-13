"""Provenance: original.

Evaluation of the five out-of-fold contrastive models (jobs cssm-oof-f0..f4) and their complementarity with GLACIER.

1. OOF table: every good training spectrum, ranked by the model whose fold left its structure out (from the jobs'
   <name>_oof.npz), summarised per library and for the timsTOF libraries (enveda-np-examples, enveda-180).
2. PubChem-isomer windows of casmi26-pcisomer-inputs: each model embeds the molecule's spectra (mean embedding) and scores
   every isomer; scores are z-scored within the window per model. OOF z of an isomer = the z of the model of its own fold
   (folds.npz by key); reference z = the z of the truth's fold model for every isomer (it saw the training structures of
   the other folds). Offset = mean over windows of (mean z of competitors that are training structures - mean z of the
   other competitors). Complementarity: among molecules where stock GLACIER (gl-pcisomer) ranks a competitor first,
   the share where the OOF z of the truth exceeds that competitor's, with a Wilson 95% interval.
RESULT.json: pass = cases >= MIN_CASES and precision >= MIN_PREC and |OOF offset| <= MAX_OFFSET (rule written in it).

    python oof_eval.py --root {ROOT} --folds {INPUTS}/casmi26-folds --pcisomer {INPUTS}/casmi26-pcisomer-inputs --out {OUT}
"""
import argparse, glob, json, math, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

MIN_CASES, MIN_PREC, MAX_OFFSET = 20, 0.6, 0.1
ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True); ap.add_argument('--folds', required=True); ap.add_argument('--pcisomer', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--gl', default='', help='gl-pcisomer output folder (default {root}/runs/gl-pcisomer)')
ap.add_argument('--jobs', default='cssm-oof-f0,cssm-oof-f1,cssm-oof-f2,cssm-oof-f3,cssm-oof-f4')
A = ap.parse_args()
CORES = int(os.environ.get('JOB_CORES', os.cpu_count()))
torch.set_num_threads(CORES)
os.makedirs(A.out, exist_ok=True)
R = dict(rule=f'pass = cases >= {MIN_CASES} and precision >= {MIN_PREC} and |offset_oof| <= {MAX_OFFSET} SD', problems=[])

# models and OOF tables
nets, tabs = {}, []
for job in A.jobs.split(','):
    d = os.path.join(A.root, 'runs', job)
    ck = sorted(p for p in glob.glob(os.path.join(d, 'oof_f*.pt')) if not p.endswith('_last.pt'))
    if not ck:
        R['problems'].append(f'{job}: no checkpoint'); continue
    c = torch.load(ck[0], map_location='cpu', weights_only=True)
    net = CSSM(len(c['vocab']), **c['config']).eval(); net.load_state_dict(c['model'])
    nets[int(c['fold'])] = (net, {a: i for i, a in enumerate(c['vocab'])})
    t = glob.glob(os.path.join(d, 'oof_f*_oof.npz'))
    if t:
        tabs.append(dict(np.load(t[0])))
    else:
        R['problems'].append(f'{job}: no OOF table')
log(f'models for folds {sorted(nets)}, OOF tables {len(tabs)}')
R['folds_present'] = sorted(nets)

if tabs:
    libs = [str(x) for x in tabs[0]['libs']]
    rr = np.concatenate([t['rr'] for t in tabs]); lib = np.concatenate([t['lib'] for t in tabs])
    fold = np.concatenate([np.full(len(t['rr']), int(t['fold'])) for t in tabs])
    mrr = np.concatenate([t['mol_rr'] for t in tabs]); mfold = np.concatenate([np.full(len(t['mol_rr']), int(t['fold'])) for t in tabs])
    np.savez(os.path.join(A.out, 'oof_table.npz'), row=np.concatenate([t['row'] for t in tabs]), sidx=np.concatenate([t['sidx'] for t in tabs]),
             fold=fold, lib=lib, rr=rr, cos=np.concatenate([t['cos'] for t in tabs]), mol_key=np.concatenate([t['mol_key'] for t in tabs]),
             mol_fold=mfold, mol_rr=mrr, libs=np.array(libs, dtype=str))
    summ = {}
    groups = {'all': np.ones(len(rr), bool), 'timsTOF (enveda-np-examples + enveda-180)': np.isin(lib, [libs.index(x) for x in ('enveda-np-examples', 'enveda-180') if x in libs])}
    groups.update({x: lib == i for i, x in enumerate(libs)})
    for name, sel in groups.items():
        if sel.any():
            summ[name] = dict(spectra=int(sel.sum()), mrr=round(float(rr[sel].mean()), 4), top1=round(float((rr[sel] == 1).mean()), 4))
    summ['per_fold'] = {int(k): dict(spectra=int((fold == k).sum()), mrr=round(float(rr[fold == k].mean()), 4),
                                     mol_mrr=round(float(mrr[mfold == k].mean()), 4)) for k in np.unique(fold)}
    R['oof_table'] = summ
    log('OOF table', json.dumps(summ))

# PubChem-isomer windows
fz = np.load(os.path.join(A.folds, 'folds.npz'))
fold_of = {}
for k, f in zip(fz['key'].tolist(), fz['fold'].tolist()):
    fold_of.setdefault(k.decode(), set()).add(int(f))
train_keys = {k.decode() for k in fz['key'][fz['train']].tolist()}
import pandas as pd
st = pd.read_csv(os.path.join(A.pcisomer, 'structures.csv'), usecols=['pid', 'key', 'smiles'])
pid_key, pid_smi = dict(zip(st.pid, st.key)), dict(zip(st.pid, st.smiles))
mols = []
for f in sorted(glob.glob(os.path.join(A.pcisomer, 'bench_pc_*.json'))):
    b = json.load(open(f))
    for m in b['molecules']:
        mols.append(dict(group=b['name'].replace('bench_pc_', ''), mid=m['mid'], truth=m['truth_pid'], window=m['window'], spectra=m['spectra']))
log(f'{len(mols)} benchmark molecules, {sum(len(m["window"]) for m in mols):,} isomers')


def fp_bits(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    global _GENS
    if '_GENS' not in globals():
        _GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
                 rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return bytes(FP_BITS // 8)
    return np.packbits(np.concatenate([g.GetFingerprintAsNumPy(m) for g in _GENS]).astype(np.uint8)).tobytes()


def tokens(sp):
    mz, it, prec = np.asarray(sp['mz'], np.float32), np.asarray(sp['it'], np.float32), float(sp['prec'])
    om, oi = np.zeros(128, np.float32), np.zeros(128, np.float32)
    ok = mz <= prec + 1.5
    mx = it[ok].max() if ok.any() else 0.0
    if mx > 0:
        sel = np.flatnonzero(ok & (it >= 0.001 * mx))
        if len(sel) > 128:
            sel = np.sort(sel[np.argsort(-it[sel], kind='stable')[:128]])
        om[:len(sel)], oi[:len(sel)] = mz[sel], np.sqrt(it[sel] / mx)
    ce = np.asarray(sp.get('ce') or [], np.float32)
    return om, oi, prec, sp.get('adduct', '[M+H]+'), np.array([ce.mean() / 100 if len(ce) else 0.0, len(ce) / 4, float(len(ce) > 0)], np.float32)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


pids = sorted({p for m in mols for p in m['window']})
t0 = time.time()
if os.name == 'nt' or CORES == 1:
    FPS = dict(zip(pids, map(fp_bits, [pid_smi[p] for p in pids])))
else:
    with Pool(CORES) as pool:
        FPS = dict(zip(pids, pool.map(fp_bits, [pid_smi[p] for p in pids], chunksize=500)))
log(f'fingerprints of {len(pids):,} isomers in {time.time() - t0:.0f} s')

rows, per_mol = [], []
with torch.no_grad():
    for m in mols:
        win = list(m['window'])
        tk = pid_key[m['truth']]
        if len(win) < 2 or len(fold_of.get(tk, ())) != 1 or not m['spectra']:
            continue
        ft = next(iter(fold_of[tk]))
        if ft not in nets:
            continue
        toks = [tokens(s) for s in m['spectra']]
        bits = torch.from_numpy(np.unpackbits(np.frombuffer(b''.join(FPS[p] for p in win), np.uint8).reshape(len(win), -1), axis=1)[:, :FP_BITS].astype(np.float32))
        z = {}
        for k, (net, vocab) in nets.items():
            e = net(torch.from_numpy(np.stack([t[0] for t in toks])), torch.from_numpy(np.stack([t[1] for t in toks])),
                    torch.tensor([t[2] for t in toks], dtype=torch.float32), torch.tensor([vocab.get(t[3], 0) for t in toks]),
                    torch.from_numpy(np.stack([t[4] for t in toks])))[1]
            q = F.normalize(e.mean(0), dim=0)
            s = (net.embed_mol(bits) @ q).numpy().astype(np.float64)
            z[k] = (s - s.mean()) / (s.std() + 1e-12)
        keys = [pid_key[p] for p in win]
        fk = [next(iter(fold_of[k])) if len(fold_of.get(k, ())) == 1 else -1 for k in keys]
        oof = np.array([z[f][i] if f in z else np.nan for i, f in enumerate(fk)])
        ref = z[ft]
        is_t = np.array([p == m['truth'] for p in win]); is_tr = np.array([k in train_keys for k in keys])
        for i, p in enumerate(win):
            rows.append((m['group'], m['mid'], p, keys[i], fk[i], bool(is_t[i]), bool(is_tr[i]), round(float(oof[i]), 4), round(float(ref[i]), 4)))
        ti = int(np.flatnonzero(is_t)[0])
        comp = ~is_t & np.isfinite(oof)
        rank = lambda v: 1 + int((v[comp] > v[ti]).sum()) + 0.5 * int((v[comp] == v[ti]).sum())
        a, b = comp & is_tr, comp & ~is_tr
        per_mol.append(dict(group=m['group'], mid=m['mid'], window=len(win), truth_fold=ft, rank_oof=rank(oof), rank_ref=rank(ref),
                            n_train_comp=int(a.sum()), off_oof=float(oof[a].mean() - oof[b].mean()) if a.any() and b.any() else np.nan,
                            off_ref=float(ref[a].mean() - ref[b].mean()) if a.any() and b.any() else np.nan,
                            z_truth_oof=float(oof[ti])))
log(f'{len(per_mol)} windows scored')
sc = pd.DataFrame(rows, columns=['group', 'mid', 'pid', 'key', 'fold', 'is_truth', 'is_train', 'z_oof', 'z_ref'])
sc.to_csv(os.path.join(A.out, 'pc_scores.csv.gz'), index=False)
pm = pd.DataFrame(per_mol)
pm.to_csv(os.path.join(A.out, 'pc_molecules.csv'), index=False)
pc = {}
for g, d in [('all', pm)] + list(pm.groupby('group')) if len(pm) else []:
    o = d.dropna(subset=['off_oof'])
    pc[g] = dict(molecules=len(d), top1_oof=round(float((d.rank_oof == 1).mean()), 4), mrr_oof=round(float((1 / d.rank_oof).mean()), 4),
                 top1_ref=round(float((d.rank_ref == 1).mean()), 4), mrr_ref=round(float((1 / d.rank_ref).mean()), 4),
                 offset_windows=len(o), offset_oof=round(float(o.off_oof.mean()), 4) if len(o) else None,
                 offset_oof_se=round(float(o.off_oof.std(ddof=1) / math.sqrt(len(o))), 4) if len(o) > 1 else None,
                 offset_ref=round(float(o.off_ref.mean()), 4) if len(o) else None,
                 offset_ref_se=round(float(o.off_ref.std(ddof=1) / math.sqrt(len(o))), 4) if len(o) > 1 else None)
R['pcisomer'] = pc
log('pcisomer', json.dumps(pc))

# complementarity with stock GLACIER
gl_dir = A.gl or os.path.join(A.root, 'runs', 'gl-pcisomer')
cp_file = os.path.join(gl_dir, 'competitor_pairs.csv')
comp = None
if os.path.exists(cp_file) and len(sc):
    cp = pd.read_csv(cp_file)
    cp = cp[cp.complete.astype(bool)] if 'complete' in cp else cp
    zo = {(r.mid, r.pid): r.z_oof for r in sc.itertuples()}
    zr = {(r.mid, r.pid): r.z_ref for r in sc.itertuples()}
    res = {}
    for name, sel in (('gl_prefers_competitor', cp.truth_rank > 1), ('gl_prefers_truth', cp.truth_rank == 1)):
        d = cp[sel]
        k = n = kr = 0
        for r in d.itertuples():
            a, b = zo.get((r.mid, r.truth_pid)), zo.get((r.mid, r.rival_pid))
            if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
                continue
            n += 1; k += int(a > b); kr += int(zr[(r.mid, r.truth_pid)] > zr[(r.mid, r.rival_pid)])
        res[name] = dict(cases=n, oof_prefers_truth=k, precision=round(k / n, 4) if n else None, wilson95=wilson(k, n),
                         ref_prefers_truth=kr, ref_precision=round(kr / n, 4) if n else None)
    comp = res['gl_prefers_competitor']
    R['complementarity'] = res
    log('complementarity', json.dumps(res))
else:
    R['problems'].append(f'no {cp_file}: complementarity not measured')

off = pc.get('all', {}).get('offset_oof')
R['pass'] = bool(comp is not None and comp['cases'] >= MIN_CASES and comp['precision'] is not None and comp['precision'] >= MIN_PREC
                 and off is not None and abs(off) <= MAX_OFFSET and len(nets) == 5)
R['gate'] = R['rule'] + ' and all five fold models present'
json.dump(R, open(os.path.join(A.out, 'RESULT.json'), 'w'), indent=1)
log('RESULT', json.dumps({k: R[k] for k in ('pass', 'gate', 'problems')}))
