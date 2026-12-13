"""Provenance: original.

MIST-NP gate: the released init encoder against each adapted variant.

    python eval.py --mistaug {INPUTS}/casmi26-mist-aug --real {INPUTS}/casmi26-mist-npreal --pcisomer {INPUTS}/casmi26-pcisomer-inputs
        --adapted clean={ROOT}/runs/mist-np-clean/mist_np_clean.ckpt --adapted tims={ROOT}/runs/mist-np-tims/mist_np_tims.ckpt
        --out {OUT} [--init msg] [--mode spec] [--workers 64]

Two benchmarks, featurised as the voter does (src/casmi_research/encoders/mist/mist_aug.py, lowest positive adduct, mean unit prediction over spectra):
(1) the unseen-NP evaluation set of casmi26-mist-npreal (natural products of train.parquet outside every MassSpecGym split
and CANOPUS train, their clusters held out of all MIST-NP training): rank of the truth among its same-formula PubChem decoys;
(2) the PubChem-isomer windows of casmi26-pcisomer-inputs (protocol of src/casmi_research/encoders/mist/mist_aug_bench.py), per group and for the 151
molecules outside MassSpecGym train. Ties count half. Gate per variant: on (1) top-1 >= released + `np_gain` with a paired
bootstrap (molecules resampled, 2,000 draws) 5th percentile of the top-1 difference above 0, and on the 141 enveda-180
molecules of (2) top-1 >= released - `enveda_loss`. RESULT.json: pass (any variant passed), use (the variants that passed),
every number and n.
"""
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mistnp as mn

ap = argparse.ArgumentParser()
ap.add_argument('--mistaug', required=True)
ap.add_argument('--real', required=True)
ap.add_argument('--pcisomer', required=True)
ap.add_argument('--adapted', action='append', default=[], help='variant=checkpoint path')
ap.add_argument('--out', required=True)
ap.add_argument('--init', default='msg')
ap.add_argument('--mode', default='spec')
ap.add_argument('--workers', type=int, default=int(os.environ.get('JOB_CORES', 8)))
ap.add_argument('--np-gain', type=float, default=0.03)
ap.add_argument('--enveda-loss', type=float, default=0.02)
ap.add_argument('--limit', type=int, default=0, help='evaluation-set molecules (tests)')
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)


def fp_chunk(smiles):
    return np.packbits(np.unpackbits(mn.morgan_packed(smiles), axis=1, bitorder='little'), axis=1)


def rank_of(U, ti, p):
    """Rank of row ti of unpacked unit-normalised candidates U by cosine to p; ties half."""
    s = U @ p
    return 1 + float((s > s[ti]).sum()) + 0.5 * float((s == s[ti]).sum() - 1)


def unit_rows(packed, bitorder):
    U = np.unpackbits(packed, axis=1, count=4096, bitorder=bitorder).astype(np.float32)
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)


def stats(r):
    r = np.array(r, float)
    return dict(n=len(r), top1=round(float((r <= 1).mean()), 4), mrr=round(float((1 / r).mean()), 4)) if len(r) else dict(n=0)


if __name__ == '__main__':
    import pandas as pd
    import torch
    import mist_aug as ma
    ma.INPUT = os.path.dirname(os.path.abspath(A.mistaug))
    torch.set_num_threads(min(A.workers, 32))
    models = {'released': ma.load(A.init)}
    for a in A.adapted:
        k, v = a.split('=', 1)
        if os.path.isfile(v):
            models[k] = ma.load(v)
        else:
            mn.say('missing', k, v)
    mn.say('models', list(models))

    em = pd.read_parquet(mn.find_one(A.real, 'evalset/molecules.parquet'))
    sp = mn.load_npz(A.real, 'evalset/spectra.npz')
    dec = mn.load_npz(A.real, 'evalset/decoys.npz')
    n_ev = len(em) if not A.limit else min(A.limit, len(em))
    groups = {}
    for r in range(len(sp['key_idx'])):
        groups.setdefault(int(sp['key_idx'][r]), []).append(r)
    ev = {k: {} for k in models}
    for i in range(n_ev):
        rows = groups.get(i, [])
        have = sorted({ma.SLOT[str(sp['adduct'][r])] for r in rows if str(sp['adduct'][r]) in ma.SLOT})
        a, b = dec['start'][i], dec['start'][i + 1]
        if not have or b <= a:
            continue
        adduct = next(x for x, s in ma.SLOT.items() if s == have[0])
        use = [r for r in rows if str(sp['adduct'][r]) == adduct]
        spectra = [(sp['mz'][sp['start'][r]:sp['start'][r + 1]], sp['it'][sp['start'][r]:sp['start'][r + 1]]) for r in use]
        try:
            items = ma.items_for(spectra, float(np.median(sp['prec'][use])), em.formula.iloc[i], adduct, A.mode)
        except Exception:
            items = []
        if not items:
            continue
        U = unit_rows(np.concatenate([dec['own'][i:i + 1], dec['fp'][a:b]]), 'little')
        for k, m in models.items():
            ev[k][i] = rank_of(U, 0, ma.unit(ma.predict([m], items).mean(0)))
    common = sorted(set.intersection(*[set(v) for v in ev.values()]))
    mn.say('evaluation set', n_ev, 'scored by every model', len(common))

    mols = []
    for g, f in (('np', 'bench_pc_np.json'), ('enveda-180', 'bench_pc_enveda.json')):
        mols += [dict(m, group=g) for m in json.load(open(mn.find_one(A.pcisomer, f)))['molecules']]
    form = pd.read_csv(mn.find_one(A.pcisomer, 'molecules.csv')).set_index('mid').formula.to_dict()
    st = pd.read_csv(mn.find_one(A.pcisomer, 'structures.csv'), usecols=['pid', 'smiles'])
    with Pool(A.workers) as pool:
        F = np.concatenate(pool.map(fp_chunk, [list(st.smiles.values[i:i + 2000]) for i in range(0, len(st), 2000)]))
    row = dict(zip(st.pid.values, range(len(st))))
    msg_train = set(np.load(mn.find_one(os.path.join(A.mistaug, 'data', 'compact', 'msg', 'train'), 'structure_ids.npy')).astype(str).tolist())
    pc = {k: {} for k in models}
    for m in mols:
        items = ma.items_for([(s['mz'], s['it']) for s in m['spectra']], float(np.median([s['prec'] for s in m['spectra']])), form[m['mid']], '[M+H]+', A.mode)
        if not items:
            continue
        win = [row[p] for p in m['window']]
        U = unit_rows(F[win], 'big')
        ti = m['window'].index(m['truth_pid'])
        for k, mod in models.items():
            pc[k][m['mid']] = rank_of(U, ti, ma.unit(ma.predict([mod], items).mean(0)))
    sets = {'pc_np': [m['mid'] for m in mols if m['group'] == 'np'], 'pc_enveda': [m['mid'] for m in mols if m['group'] == 'enveda-180'],
            'pc_unseen151': [m['mid'] for m in mols if m['mid'] not in msg_train]}
    table = {'evalset': {k: stats([v[i] for i in common]) for k, v in ev.items()},
             'evalset_tims': {k: stats([v[i] for i in common if em.tims.iloc[i]]) for k, v in ev.items()},
             'evalset_np_examples': {k: stats([v[i] for i in common if em.np_examples.iloc[i]]) for k, v in ev.items()}}
    for s, ids in sets.items():
        table[s] = {k: stats([v[i] for i in ids if i in v]) for k, v in pc.items()}
    rng = np.random.default_rng(0)
    verdict = {}
    for k in models:
        if k == 'released':
            continue
        d = np.array([(ev[k][i] <= 1) - (ev['released'][i] <= 1) for i in common], float)
        boots = d[rng.integers(len(d), size=(2000, len(d)))].mean(1) if len(d) else np.zeros(1)
        gain, lower = float(d.mean()) if len(d) else 0.0, float(np.percentile(boots, 5))
        loss = table['pc_enveda']['released']['top1'] - table['pc_enveda'][k]['top1']
        verdict[k] = dict(evalset_n=len(d), evalset_top1_gain=round(gain, 4), bootstrap_p05=round(lower, 4), enveda_n=table['pc_enveda'][k]['n'],
                          enveda_loss=round(loss, 4), passed=bool(gain >= A.np_gain - 1e-9 and lower > 0 and loss <= A.enveda_loss + 1e-9))
    use = [k for k, v in verdict.items() if v['passed']]
    result = {'pass': bool(use), 'use': use, 'verdict': verdict, 'table': table, 'init': A.init, 'mode': A.mode,
              'gate': f'per variant: unseen-NP evaluation set top-1 >= released + {A.np_gain} with paired bootstrap 5th percentile > 0, '
                      f'and pcisomer enveda-180 top-1 >= released - {A.enveda_loss}'}
    json.dump(result, open(os.path.join(A.out, 'RESULT.json'), 'w'), indent=1)
    json.dump(dict(evalset={k: {int(i): r for i, r in v.items()} for k, v in ev.items()}, pcisomer=pc), open(os.path.join(A.out, 'ranks.json'), 'w'))
    for s, t in table.items():
        mn.say(s, json.dumps(t))
    mn.say('RESULT', json.dumps({k: result[k] for k in ('pass', 'use', 'verdict')}))
