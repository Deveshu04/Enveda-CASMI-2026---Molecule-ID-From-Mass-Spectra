"""Provenance: original. Executes ref/casmi_engine/derive.py, the structure generator of a community pipeline (not
distributed; see [Datasets] in docs/references.md).

Class-3 simulation on the 250 enveda-np-examples: can contrastive-chosen parents rebuild a structure that is in no
database?

Each panel structure is removed from the parent sets (training library without the validation fold, and COCONUT).
Parents are structures whose mass differs from the answer's by a one- or two-step transformation of the community
generator (ref/casmi_engine/derive.py), ranked by the contrastive score of the molecule's spectra (mean of the
cssm checkpoints; the panel was never trained on). The top-K parents are derived and the products ranked by the same
score. Reports how often the answer is generated and its MRR@25 among the generated structures.

    python src/casmi_research/isomers/novel_structures/analysis/class3_sim.py <work dir> <checkpoint> [<checkpoint> ...]
"""
import os, sys, types, zlib, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
sys.path.insert(0, 'src/casmi_research/encoders/standalone')
from common import CSSM, FP_BITS

KS = (5, 10, 20, 40)
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

chem = types.SimpleNamespace(MASS={'C': 12.0, 'H': 1.00782503, 'N': 14.0030740, 'O': 15.9949146, 'S': 31.9720707, 'Cl': 34.9688527})
derive = types.ModuleType('derive'); derive.__dict__['chem'] = chem
exec(open('ref/casmi_engine/derive.py', encoding='utf8').read().replace('from . import chem', ''), derive.__dict__)
COMBO_D = np.sort(np.array([m for _, m in derive._combos(2)]))
_GENS = None


def fp_mass(smi):
    global _GENS
    if _GENS is None:
        _GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
                 rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)]
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    return np.packbits(np.concatenate([g.GetFingerprintAsNumPy(m) for g in _GENS]).astype(np.uint8)).tobytes(), Descriptors.ExactMolWt(m)


def tokens(mz, it, prec, npeak=128):
    keep = (mz <= prec + 1.5)
    mz, it = mz[keep], it[keep]
    om, oi = np.zeros(npeak, np.float32), np.zeros(npeak, np.float32)
    if len(it) == 0 or it.max() <= 0: return om, oi
    mx = it.max(); sel = np.flatnonzero(it >= 0.001 * mx)
    if len(sel) > npeak: sel = np.sort(sel[np.argsort(-it[sel])[:npeak]])
    om[:len(sel)] = mz[sel]; oi[:len(sel)] = np.sqrt(it[sel] / mx)
    return om, oi


def unpack(packed):
    return torch.from_numpy(np.unpackbits(packed, axis=1)[:, :FP_BITS].astype(np.float32))


def main(work, ckpts):
    os.makedirs(work, exist_ok=True)
    t = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib']).to_pandas()
    np_keys = set(t.inchikey14[t.ingest_lib == 'enveda-np-examples'])
    s = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']]
    is_val = s.inchikey14.map(lambda k: zlib.crc32(k.encode()) % 40 == 0) | s.inchikey14.isin(np_keys)
    coc = pd.read_csv('data/coconut/COCONUT4MetFrag_april.csv', usecols=['clean_smiles', 'inchikey'])
    par = pd.concat([pd.DataFrame({'key': s.inchikey14[~is_val].values, 'smiles': s.normalized_smiles[~is_val].values, 'src': 'library'}),
                     pd.DataFrame({'key': coc.inchikey.str[:14].values, 'smiles': coc.clean_smiles.values, 'src': 'coconut'})])
    par = par.drop_duplicates('key').reset_index(drop=True)
    cache = os.path.join(work, 'parents.npz')
    if os.path.exists(cache):
        z = np.load(cache); FP, MASS, keep = z['fp'], z['mass'], z['keep']
    else:
        with Pool(os.cpu_count()) as p:
            res = p.map(fp_mass, par.smiles.tolist(), chunksize=2000)
        keep = np.array([r is not None for r in res])
        FP = np.frombuffer(b''.join(r[0] for r in res if r is not None), np.uint8).reshape(-1, FP_BITS // 8)
        MASS = np.array([r[1] for r in res if r is not None])
        np.savez(cache, fp=FP, mass=MASS, keep=keep)
    par = par[keep].reset_index(drop=True)
    log(f'parents {len(par):,} (library {int((par.src == "library").sum()):,}, COCONUT {int((par.src == "coconut").sum()):,})')

    q = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs',
                                                     'ms2_normalized_intensities'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    del t
    truth = q.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    mols = list(truth.index)
    TOK = [tokens(np.asarray(a, np.float64), np.asarray(b, np.float64), p) for a, b, p in zip(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz)]
    OM = torch.from_numpy(np.stack([a for a, _ in TOK])); OI = torch.from_numpy(np.stack([b for _, b in TOK]))
    ce = np.array([np.mean(c) if c is not None and len(c) else 0.0 for c in q.collision_energy_ev], np.float32)
    nce = np.array([len(c) if c is not None else 0 for c in q.collision_energy_ev], np.float32)
    cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
    S = np.zeros((len(mols), len(par)), np.float32)
    nets, QM = [], {m: [] for m in mols}
    with torch.no_grad():
        for cp in ckpts:
            ck = torch.load(cp, map_location='cpu', weights_only=True)
            net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model']); nets.append(net)
            voc = {a: i for i, a in enumerate(ck['vocab'])}
            _, e = net(OM, OI, torch.from_numpy(q.precursor_mz.values.astype(np.float32)), torch.tensor([voc.get(a, 0) for a in q.adduct]), cef)
            Q = torch.stack([F_norm(e[torch.from_numpy((q.inchikey14 == m).values)].mean(0)) for m in mols])
            for m, v in zip(mols, Q): QM[m].append(v)
            for i in range(0, len(par), 20000):
                S[:, i:i + 20000] += (Q @ net.embed_mol(unpack(FP[i:i + 20000])).T).numpy() / len(ckpts)
            log('scored parents with', os.path.basename(cp))

    def cs(smiles, m):
        r = [fp_mass(x) for x in smiles]
        ok = [i for i, x in enumerate(r) if x is not None]
        out = np.full(len(smiles), -9.0)
        if not ok: return out
        Fp = unpack(np.frombuffer(b''.join(r[i][0] for i in ok), np.uint8).reshape(len(ok), -1))
        with torch.no_grad():
            sc = 0
            for net, qm in zip(nets, QM[m]):
                sc = sc + (net.embed_mol(Fp) @ qm).numpy()
        out[ok] = sc / len(nets)
        return out

    rows = []
    for mi, m in enumerate(mols):
        tm = fp_mass(truth[m])[1]
        d = tm - MASS
        j = np.clip(np.searchsorted(COMBO_D, d), 1, len(COMBO_D) - 1)
        ok = (np.minimum(np.abs(COMBO_D[j] - d), np.abs(COMBO_D[j - 1] - d)) <= 0.003) & (par.key.values != m)
        cand = np.flatnonzero(ok)
        cand = cand[np.argsort(-S[mi, cand])]
        r = {'mol': m, 'n_parents': len(cand), 'oracle_parent': False}
        prods = {}
        for k_i, p in enumerate(cand[:max(KS)]):
            for x in derive.derive(par.smiles[p], float(d[p]), tol=0.003, max_steps=2, max_per_analog=300):
                mm = Chem.MolFromSmiles(x)
                if mm is None: continue
                key = Chem.MolToInchiKey(mm)[:14]
                if key not in prods: prods[key] = (x, k_i)
        keys = list(prods)
        sc = cs([prods[k][0] for k in keys], m) if keys else np.zeros(0)
        for K in KS:
            sel = [i for i, k in enumerate(keys) if prods[k][1] < K]
            order = [keys[i] for i in sorted(sel, key=lambda i: -sc[i])]
            r[f'gen@{K}'] = m in order
            r[f'rr@{K}'] = 1 / (order.index(m) + 1) if m in order and order.index(m) < 25 else 0.0
            r[f'n@{K}'] = len(order)
        rows.append(r)
        if (mi + 1) % 25 == 0:
            d_ = pd.DataFrame(rows)
            log(f'{mi + 1} molecules |', ' '.join(f'K={K}: generated {d_[f"gen@{K}"].mean():.3f} MRR {d_[f"rr@{K}"].mean():.3f} n {d_[f"n@{K}"].median():.0f}' for K in KS))
    d_ = pd.DataFrame(rows); d_.to_csv(os.path.join(work, 'class3_sim.csv'), index=False)
    log('final |', ' '.join(f'K={K}: generated {d_[f"gen@{K}"].mean():.3f} MRR@25 {d_[f"rr@{K}"].mean():.3f} median n {d_[f"n@{K}"].median():.0f}' for K in KS))


def F_norm(v): return v / v.norm()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
