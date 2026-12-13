"""Provenance: original.

Gate for a contrastive analogue channel, measured on the 250 enveda-np-examples.

For every panel molecule, two situations: the answer is a database structure (it stays in the 10 ppm window of
library + COCONUT structures) or it is novel (removed from the window and from the parents). Candidates from the
channel are one/two-step derivatives of the top-40 contrastive parents (as in class3_sim.py). Writes per molecule the
contrastive scores of the window and of the generated structures, so that insertion rules can be replayed:
`src/casmi_research/isomers/novel_structures/analysis/class3_gate_replay.py`.

    python src/casmi_research/isomers/novel_structures/analysis/class3_gate.py <work dir with parents.npz> <checkpoint> [...]
"""
import os, sys, json
import numpy as np, pandas as pd, torch
from rdkit import Chem
sys.path.insert(0, os.path.dirname(__file__))
from class3_sim import derive, fp_mass, tokens, unpack, F_norm, COMBO_D, CSSM, log
import pyarrow.parquet as pq, zlib

K_PAR, PPM = int(os.environ.get('K_PAR', 40)), 10
OWN = os.environ.get('OWN_TRANSFORMS') == '1'             # our transformation list (src/casmi_research/isomers/novel_structures/cells/analog_gen.py) instead of the community one
if OWN:
    AG = {'np': np}; exec(open('src/casmi_research/isomers/novel_structures/cells/analog_gen.py', encoding='utf8').read(), AG)


def main(work, ckpts):
    t = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'ingest_lib']).to_pandas()
    np_keys = set(t.inchikey14[t.ingest_lib == 'enveda-np-examples'])
    s = t.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']]
    is_val = s.inchikey14.map(lambda k: zlib.crc32(k.encode()) % 40 == 0) | s.inchikey14.isin(np_keys)
    coc = pd.read_csv('data/coconut/COCONUT4MetFrag_april.csv', usecols=['clean_smiles', 'inchikey'])
    lib = pd.DataFrame({'key': s.inchikey14[~is_val].values, 'smiles': s.normalized_smiles[~is_val].values, 'src': 'library'})
    par = pd.concat([lib, pd.DataFrame({'key': coc.inchikey.str[:14].values, 'smiles': coc.clean_smiles.values, 'src': 'coconut'})])
    par = par.drop_duplicates('key').reset_index(drop=True)
    z = np.load(os.path.join(work, 'parents.npz')); FP, MASS, keep = z['fp'], z['mass'], z['keep']
    par = par[keep].reset_index(drop=True)
    del t

    q = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs',
                                                     'ms2_normalized_intensities'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    truth = q.drop_duplicates('inchikey14').set_index('inchikey14').normalized_smiles
    mols = list(truth.index)
    TOK = [tokens(np.asarray(a, np.float64), np.asarray(b, np.float64), p) for a, b, p in zip(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz)]
    OM = torch.from_numpy(np.stack([a for a, _ in TOK])); OI = torch.from_numpy(np.stack([b for _, b in TOK]))
    ce = np.array([np.mean(c) if c is not None and len(c) else 0.0 for c in q.collision_energy_ev], np.float32)
    nce = np.array([len(c) if c is not None else 0 for c in q.collision_energy_ev], np.float32)
    cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
    nets, QM = [], {m: [] for m in mols}
    S_path = os.path.join(work, 'parent_scores.npy')
    S = np.load(S_path) if os.path.exists(S_path) else np.zeros((len(mols), len(par)), np.float32)
    with torch.no_grad():
        for cp in ckpts:
            ck = torch.load(cp, map_location='cpu', weights_only=True)
            net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model']); nets.append(net)
            voc = {a: i for i, a in enumerate(ck['vocab'])}
            _, e = net(OM, OI, torch.from_numpy(q.precursor_mz.values.astype(np.float32)), torch.tensor([voc.get(a, 0) for a in q.adduct]), cef)
            Q = torch.stack([F_norm(e[torch.from_numpy((q.inchikey14 == m).values)].mean(0)) for m in mols])
            for m, v in zip(mols, Q): QM[m].append(v)
            if not os.path.exists(S_path):
                for i in range(0, len(par), 20000):
                    S[:, i:i + 20000] += (Q @ net.embed_mol(unpack(FP[i:i + 20000])).T).numpy() / len(ckpts)
                log('scored parents with', os.path.basename(cp))
    if not os.path.exists(S_path): np.save(S_path, S)

    def cs(smiles, m):
        r = [fp_mass(x) for x in smiles]
        ok = [i for i, x in enumerate(r) if x is not None]
        out = np.full(len(smiles), -9.0)
        if ok:
            Fp = unpack(np.frombuffer(b''.join(r[i][0] for i in ok), np.uint8).reshape(len(ok), -1))
            with torch.no_grad():
                out[ok] = sum((net.embed_mol(Fp) @ qm).numpy() for net, qm in zip(nets, QM[m])) / len(nets)
        return out

    out = []
    for mi, m in enumerate(mols):
        tm = fp_mass(truth[m])[1]
        win = np.flatnonzero(np.abs(MASS - tm) <= tm * PPM * 1e-6)
        win_keys = par.key.values[win]
        d = tm - MASS
        if OWN:
            ok = AG['delta_matches'](d, 0.003) & (par.key.values != m)
        else:
            j = np.clip(np.searchsorted(COMBO_D, d), 1, len(COMBO_D) - 1)
            ok = (np.minimum(np.abs(COMBO_D[j] - d), np.abs(COMBO_D[j - 1] - d)) <= 0.003) & (par.key.values != m)
        cand = np.flatnonzero(ok); cand = cand[np.argsort(-S[mi, cand])][:K_PAR]
        prods, pinfo = {}, {}
        for p in cand:
            gen = AG['derivatives'](par.smiles[p], tm, 0.003) if OWN else derive.derive(par.smiles[p], float(d[p]), tol=0.003, max_steps=2, max_per_analog=300)
            for x in gen:
                mm = Chem.MolFromSmiles(x)
                if mm is None: continue
                k = Chem.MolToInchiKey(mm)[:14]; prods.setdefault(k, x)
                best, n = pinfo.get(k, (-9.0, 0)); pinfo[k] = (max(best, float(S[mi, p])), n + 1)
        wset = set(win_keys)
        gk = [k for k in prods if k not in wset and k != m]           # products already in the window are database structures
        gs = cs([prods[k] for k in gk], m) if gk else np.zeros(0)
        t_score = float(cs([truth[m]], m)[0])
        out.append(dict(mol=m, truth_score=t_score, truth_in_window=bool(m in wset), truth_generated=bool(m in prods),
                        window=[(k, float(v)) for k, v in zip(win_keys, S[mi, win]) if k != m],
                        generated=[(k, float(v), *pinfo[k]) for k, v in zip(gk, gs)],
                        truth_parent=list(pinfo.get(m, (None, 0)))))
        if (mi + 1) % 25 == 0: log(f'{mi + 1} molecules')
    json.dump(out, open(os.path.join(work, f'class3_gate{"_own" if OWN else ""}_k{K_PAR}.json'), 'w'))
    log('written', len(out))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
