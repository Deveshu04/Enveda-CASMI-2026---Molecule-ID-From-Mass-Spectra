"""Provenance: original. Imports frag_rescore.py, the MetFrag-lite re-scorer of the community pipelines, from ref/ (not
distributed; see [Datasets] in docs/references.md).

Same-formula isomer ranking where the community pipeline has no ICEBERG/GLACIER evidence.

The pipeline re-ranks each formula group of its final list by its fused score plus 0.5 z(MetFrag-lite) when a
molecule has no [M+H]+ / [M+NH4]+ / [M-H2O+H]+ spectrum. Held-out molecules (crc32 validation fold and
enveda-np-examples, never trained on by the contrastive models) are scored on their other-adduct spectra only:
the answer among up to 40 same-formula library/COCONUT structures, by MetFrag-lite (ref/frag_rescore.py), by the
contrastive ensemble, and by their z-sums. The same is reported for the covered adducts as a reference.

    python src/casmi_research/isomers/analysis/isomer_bench.py <work dir> <checkpoint> [...]
"""
import os, sys, zlib, numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'ref')
from class3_sim import fp_mass, tokens, unpack, F_norm, CSSM, log
import frag_rescore

COVERED = {'[M+H]+', '[M+NH4]+', '[M-H2O+H]+'}
TEST_ADDUCTS = COVERED | {'[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-'}
N_ISO, MAX_MOL = 40, 800


def formula(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m is not None else None


def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def rr(scores):
    return 1.0 / (1 + int((np.asarray(scores)[1:] > scores[0]).sum()))


def main(work, ckpts):
    par = pd.read_parquet('ds_parents/parents.parquet')
    fcache = os.path.join(work, 'parent_formula.npy')
    if os.path.exists(fcache):
        par['formula'] = np.load(fcache, allow_pickle=True)
    else:
        with Pool(os.cpu_count()) as p:
            par['formula'] = p.map(formula, par.smiles.tolist(), chunksize=4000)
        np.save(fcache, par.formula.fillna('').values.astype(str))
    ids = pq.read_table('data/train.parquet', columns=['inchikey14', 'ingest_lib']).to_pandas()
    np_keys = set(ids.inchikey14[ids.ingest_lib == 'enveda-np-examples'])
    keys = sorted({k for k in ids.inchikey14.unique() if zlib.crc32(k.encode()) % 40 == 0} | np_keys)
    del ids
    val = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev',
                                                       'ms2_mzs', 'ms2_normalized_intensities'],
                        filters=[('inchikey14', 'in', keys), ('adduct', 'in', sorted(TEST_ADDUCTS))]).to_pandas()
    par = par[~par.key.isin(set(val.inchikey14))]                       # the answer is added explicitly
    by_f = par.groupby('formula').indices
    nets, vocabs = [], []
    for cp in ckpts:
        ck = torch.load(cp, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model'])
        nets.append(net); vocabs.append({a: i for i, a in enumerate(ck['vocab'])})
    rng = np.random.default_rng(0); fr_cache = {}
    rows = []
    mols = val.drop_duplicates('inchikey14')
    mols = mols.assign(np_=mols.inchikey14.isin(np_keys)).sort_values('np_', ascending=False)
    for situation in ('gap', 'covered'):
        n_done = 0
        for k, smi, is_np in zip(mols.inchikey14, mols.normalized_smiles, mols.np_):
            sub = val[(val.inchikey14 == k) & (val.adduct.isin(COVERED) == (situation == 'covered'))]
            f = formula(smi)
            if sub.empty or f not in by_f or len(by_f[f]) < 3: continue
            iso = by_f[f]; iso = iso if len(iso) <= N_ISO else rng.choice(iso, N_ISO, replace=False)
            cands = [smi] + list(par.smiles.values[iso])
            spec = [dict(mz=np.asarray(a, float), it=np.asarray(b, float), adduct=ad, prec=float(p), mode=1 if mo == 'positive' else -1)
                    for a, b, ad, p, mo in zip(sub.ms2_mzs, sub.ms2_normalized_intensities, sub.adduct, sub.precursor_mz, sub.ionization_mode)][:16]
            fr = frag_rescore.score_molecule(spec, cands, cache=fr_cache)
            fr = np.array([x if x is not None else -1.0 for x in fr])
            TOK = [tokens(np.asarray(a, np.float64), np.asarray(b, np.float64), p) for a, b, p in zip(sub.ms2_mzs, sub.ms2_normalized_intensities, sub.precursor_mz)]
            OM = torch.from_numpy(np.stack([a for a, _ in TOK])); OI = torch.from_numpy(np.stack([b for _, b in TOK]))
            ce = np.array([np.mean(c) if c is not None and len(c) else 0.0 for c in sub.collision_energy_ev], np.float32)
            nce = np.array([len(c) if c is not None else 0 for c in sub.collision_energy_ev], np.float32)
            cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
            fps = [fp_mass(c) for c in cands]
            Fp = unpack(np.frombuffer(b''.join(x[0] if x else bytes(1024) for x in fps), np.uint8).reshape(len(cands), -1))
            cs = 0
            with torch.no_grad():
                for net, voc in zip(nets, vocabs):
                    _, e = net(OM, OI, torch.from_numpy(sub.precursor_mz.values.astype(np.float32)), torch.tensor([voc.get(a, 0) for a in sub.adduct]), cef)
                    cs = cs + (net.embed_mol(Fp) @ F_norm(e.mean(0))).numpy() / len(nets)
            rows.append(dict(situation=situation, np=bool(is_np), n=len(cands), adducts=','.join(sorted(set(sub.adduct))),
                             frag=rr(fr), cs=rr(cs), **{f'frag+{l}cs': rr(z(fr) + l * z(cs)) for l in (0.5, 1.0, 2.0)}))
            n_done += 1
            if n_done >= MAX_MOL: break
        log(situation, n_done, 'molecules')
    d = pd.DataFrame(rows); d.to_csv(os.path.join(work, 'isomer_bench.csv'), index=False)
    cols = ['frag', 'cs', 'frag+0.5cs', 'frag+1.0cs', 'frag+2.0cs']
    print(d.groupby(['situation', 'np'])[cols + ['n']].mean().round(3).assign(count=d.groupby(['situation', 'np']).size()))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
