"""Provenance: original.

Does the contrastive model score structures it was trained on differently from unseen ones?

For held-out molecules (crc32 validation fold and enveda-np-examples) the answer is listed with up to 40 same-formula
structures from the training library and COCONUT. Within each list the contrastive scores are z-scored (population
SD); the mean z of training-library and unseen (COCONUT, held-out library) non-answer candidates is reported per model
and for the ensemble, with the answer's mean z and MRR as reference. A positive training offset would push known
structures above unseen answers.

    python src/casmi_research/encoders/analysis/train_offset.py <work dir> <checkpoint> [...]
"""
import os, sys, zlib, numpy as np, pandas as pd, pyarrow.parquet as pq, torch
sys.path.insert(0, os.path.dirname(__file__))
from class3_sim import fp_mass, tokens, unpack, CSSM
from isomer_bench import formula, TEST_ADDUCTS

N_ISO, MAX_MOL = 40, 600


def main(work, ckpts):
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
    nets = []
    for cp in ckpts:
        ck = torch.load(cp, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model'])
        nets.append((os.path.basename(cp), net, {a: i for i, a in enumerate(ck['vocab'])}))
    rng = np.random.default_rng(0)
    mols = val.drop_duplicates('inchikey14')
    mols = mols.assign(np_=mols.inchikey14.isin(np_keys)).sort_values('np_', ascending=False)
    rows = []
    for k, smi, is_np in zip(mols.inchikey14, mols.normalized_smiles, mols.np_):
        f = formula(smi)
        if f not in by_f: continue
        iso = by_f[f]; iso = iso if len(iso) <= N_ISO else rng.choice(iso, N_ISO, replace=False)
        tr = par.trained.values[iso]
        if tr.all() or not tr.any(): continue                          # both kinds needed for a within-list contrast
        sub = val[val.inchikey14 == k].head(16)
        cands = [smi] + list(par.smiles.values[iso])
        fps = [fp_mass(c) for c in cands]
        Fp = unpack(np.frombuffer(b''.join(x[0] if x else bytes(1024) for x in fps), np.uint8).reshape(len(cands), -1))
        TOK = [tokens(np.asarray(a, np.float64), np.asarray(b, np.float64), p) for a, b, p in zip(sub.ms2_mzs, sub.ms2_normalized_intensities, sub.precursor_mz)]
        OM = torch.from_numpy(np.stack([a for a, _ in TOK])); OI = torch.from_numpy(np.stack([b for _, b in TOK]))
        ce = np.array([np.mean(c) if c is not None and len(c) else 0.0 for c in sub.collision_energy_ev], np.float32)
        nce = np.array([len(c) if c is not None else 0 for c in sub.collision_energy_ev], np.float32)
        cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
        scores = {}
        with torch.no_grad():
            for name, net, voc in nets:
                _, e = net(OM, OI, torch.from_numpy(sub.precursor_mz.values.astype(np.float32)), torch.tensor([voc.get(a, 0) for a in sub.adduct]), cef)
                q = e.mean(0); q = q / q.norm()
                scores[name] = (net.embed_mol(Fp) @ q).numpy()
        scores['ensemble'] = np.mean([scores[n] for n, _, _ in nets], 0)
        for name, s in scores.items():
            z = (s - s.mean()) / (s.std() + 1e-9)
            rows.append(dict(model=name, np=bool(is_np), n=len(cands), truth_z=z[0], trained_z=z[1:][tr].mean(), unseen_z=z[1:][~tr].mean(),
                             rr=1.0 / (1 + int((s[1:] > s[0]).sum())), rr_vs_trained=1.0 / (1 + int((s[1:][tr] > s[0]).sum())),
                             rr_vs_unseen=1.0 / (1 + int((s[1:][~tr] > s[0]).sum())), frac_trained=tr.mean()))
        if len(rows) // len(scores) >= MAX_MOL: break
    d = pd.DataFrame(rows); d.to_csv(os.path.join(work, 'train_offset.csv'), index=False)
    d['offset'] = d.trained_z - d.unseen_z
    g = d.groupby(['model', 'np'])
    out = g[['truth_z', 'trained_z', 'unseen_z', 'offset', 'rr', 'rr_vs_trained', 'rr_vs_unseen', 'frac_trained', 'n']].mean().round(3)
    out['offset_se'] = g.offset.sem().round(3); out['count'] = g.size()
    pd.set_option('display.width', 250)
    print(out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
