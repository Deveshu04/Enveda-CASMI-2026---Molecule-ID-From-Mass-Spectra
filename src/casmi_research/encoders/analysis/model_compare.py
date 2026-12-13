"""Provenance: original.

Which contrastive models should the notebook ensemble average?

Lists as in src/casmi_research/encoders/analysis/train_offset.py: each held-out molecule (crc32 validation fold and enveda-np-examples) with up
to 40 same-formula structures from the training library and COCONUT, scored on its test-adduct spectra. Every model's
cosines are kept; each ensemble (mean cosine over its models, as in the notebook) is then scored by the answer's MRR
among all candidates, among unseen candidates only (what the same-formula overlay ranks), top-1 among unseen, and the
training offset (mean z of training-library minus unseen candidates). Paired differences against the first ensemble
come with their standard error.

    python src/casmi_research/encoders/analysis/model_compare.py <work dir> <checkpoint> [...] --ens name=stem,stem [...]
"""
import argparse, os, sys, zlib, numpy as np, pandas as pd, pyarrow.parquet as pq, torch
sys.path.insert(0, os.path.dirname(__file__))
from class3_sim import fp_mass, tokens, unpack, CSSM, F_norm, log
from isomer_bench import formula, TEST_ADDUCTS

N_ISO, MAX_MOL = 40, 800


def rank_rr(s, cand):
    return 1.0 / (1 + int((s[1:][cand] > s[0]).sum()))


def main(work, ckpts, ens):
    par = pd.read_parquet('ds_parents/parents.parquet')
    par['formula'] = np.load(os.path.join(work, 'parent_formula.npy'), allow_pickle=True)
    ids = pq.read_table('data/train.parquet', columns=['inchikey14', 'ingest_lib']).to_pandas()
    np_keys = set(ids.inchikey14[ids.ingest_lib == 'enveda-np-examples'])
    val_keys = {k for k in ids.inchikey14.unique() if zlib.crc32(k.encode()) % 40 == 0} | np_keys
    del ids
    val = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_ev',
                                                       'ms2_mzs', 'ms2_normalized_intensities'],
                        filters=[('inchikey14', 'in', sorted(val_keys)), ('adduct', 'in', sorted(TEST_ADDUCTS))]).to_pandas()
    par = par[~par.key.isin(set(val.inchikey14))]
    par['trained'] = (par.src == 'library') & ~par.key.isin(val_keys)
    by_f = par.groupby('formula').indices
    nets = {}
    for cp in ckpts:
        ck = torch.load(cp, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model'])
        nets[os.path.basename(cp)[:-3]] = (net, {a: i for i, a in enumerate(ck['vocab'])})
    rng = np.random.default_rng(0)
    mols = val.drop_duplicates('inchikey14')
    mols = mols.assign(np_=mols.inchikey14.isin(np_keys)).sort_values('np_', ascending=False)
    lists = []
    for k, smi, is_np in zip(mols.inchikey14, mols.normalized_smiles, mols.np_):
        f = formula(smi)
        if f not in by_f or len(by_f[f]) < 2: continue
        iso = by_f[f]; iso = iso if len(iso) <= N_ISO else rng.choice(iso, N_ISO, replace=False)
        tr = par.trained.values[iso]
        sub = val[val.inchikey14 == k].head(16)
        cands = [smi] + list(par.smiles.values[iso])
        fps = [fp_mass(c) for c in cands]
        Fp = unpack(np.frombuffer(b''.join(x[0] if x else bytes(1024) for x in fps), np.uint8).reshape(len(cands), -1))
        TOK = [tokens(np.asarray(a, np.float64), np.asarray(b, np.float64), p) for a, b, p in zip(sub.ms2_mzs, sub.ms2_normalized_intensities, sub.precursor_mz)]
        OM = torch.from_numpy(np.stack([a for a, _ in TOK])); OI = torch.from_numpy(np.stack([b for _, b in TOK]))
        ce = np.array([np.mean(c) if c is not None and len(c) else 0.0 for c in sub.collision_energy_ev], np.float32)
        nce = np.array([len(c) if c is not None else 0 for c in sub.collision_energy_ev], np.float32)
        cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
        prec = torch.from_numpy(sub.precursor_mz.values.astype(np.float32))
        scores = {}
        with torch.no_grad():
            for name, (net, voc) in nets.items():
                _, e = net(OM, OI, prec, torch.tensor([voc.get(a, 0) for a in sub.adduct]), cef)
                scores[name] = (net.embed_mol(Fp) @ F_norm(e.mean(0))).numpy()
        lists.append((bool(is_np), tr, scores))
        if len(lists) >= MAX_MOL: break
    log(len(lists), 'lists,', sum(l[0] for l in lists), 'natural products')

    groups = {n: [n] for n in nets} | ens
    rows = []
    for gname, members in groups.items():
        for i, (is_np, tr, scores) in enumerate(lists):
            s = np.mean([scores[m] for m in members], 0)
            z = (s - s.mean()) / (s.std() + 1e-9)
            r = dict(ens=gname, mol=i, np=is_np, rr_all=rank_rr(s, np.ones_like(tr)))
            if (~tr).any():
                r |= dict(rr_unseen=rank_rr(s, ~tr), top1_unseen=float(rank_rr(s, ~tr) == 1))
            if tr.any() and (~tr).any():
                r['offset'] = z[1:][tr].mean() - z[1:][~tr].mean()
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(work, 'model_compare.csv'), index=False)
    ref = next(iter(ens)) if ens else next(iter(nets))
    base = d[d.ens == ref].set_index('mol').rr_unseen
    d['d_unseen'] = d.rr_unseen - d.mol.map(base)
    g = d.groupby(['np', 'ens'], sort=False)
    out = g[['rr_all', 'rr_unseen', 'top1_unseen', 'offset', 'd_unseen']].mean().round(4)
    out['d_unseen_se'] = g.d_unseen.sem().round(4); out['n'] = g.size()
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print(f'paired differences in rr_unseen against {ref}'); print(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('work'); ap.add_argument('ckpts', nargs='+'); ap.add_argument('--ens', nargs='*', default=[])
    A = ap.parse_args()
    main(A.work, A.ckpts, {e.split('=')[0]: e.split('=')[1].split(',') for e in A.ens})
