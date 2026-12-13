"""Provenance: original. Imports frag_rescore.py, the MetFrag-lite re-scorer of the community pipelines, from ref/ (not
distributed; see [Datasets] in docs/references.md).

Run the notebook's overlay cell (src/casmi_research/isomers/cells/same_formula_overlay.py) end to end on a simulated test set.

The enveda NP examples play the hidden test: their spectra form test.parquet, and each list is the answer plus up to
24 same-formula library/COCONUT structures (NP examples and the crc32 validation fold removed from the library, so the
answer is an unseen structure as in class 2). the base order sorts each list by z(MetFrag-lite) plus a constant bonus for the answer, the bonus chosen so the answer
is first in P_TOP of the lists (a pipeline right about half the time whose competitors are plausible under fragment
evidence, not random). Every list is eligible
(library_max 0.5). The notebook cells run unchanged except that the checkpoints come from the command line. Reported:
MRR@25 before and after per configuration, for all lists and for the linked ones.

    python src/casmi_research/isomers/analysis/overlay_sim.py <work dir> <checkpoint> [...] [--p-top 0.45]
"""
import os, sys, zlib, shutil, tempfile, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, 'ref')
import frag_rescore
from isomer_bench import formula

N_LIST, SEED = 25, 0
CONFIGS = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.25), (1.0, 0.5), (2.0, 0.0), (2.0, 0.5)]


def rr(text, answer):
    s = text.split(';')
    return 1.0 / (1 + s.index(answer)) if answer in s else 0.0


def main(work, ckpts, P_TOP):
    root, comp = (tempfile.mkdtemp(prefix=p) for p in ('root', 'comp'))
    ids = pq.read_table('data/train.parquet', columns=['inchikey14', 'ingest_lib']).to_pandas()
    np_keys = set(ids.inchikey14[ids.ingest_lib == 'enveda-np-examples'])
    val_keys = {k for k in ids.inchikey14.unique() if zlib.crc32(k.encode()) % 40 == 0} | np_keys
    pd.DataFrame({'inchikey14': sorted(set(ids.inchikey14) - val_keys)}).to_parquet(os.path.join(comp, 'train.parquet'))
    del ids
    t = pq.read_table('data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz',
                                                     'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities', 'instrument_type'],
                      filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    par = pd.read_parquet('ds_parents/parents.parquet')
    par['formula'] = np.load(os.path.join(work, 'parent_formula.npy'), allow_pickle=True)
    par = par[~par.key.isin(val_keys)]
    by_f = par.groupby('formula').indices
    rng = np.random.default_rng(SEED)
    mols = t.drop_duplicates('inchikey14')
    mid = {k: f'np{i:03d}' for i, k in enumerate(mols.inchikey14)}
    lists, fr_cache = {}, {}
    for k, smi in zip(mols.inchikey14, mols.normalized_smiles):
        iso = by_f.get(formula(smi), np.array([], int))
        iso = iso if len(iso) <= N_LIST - 1 else rng.choice(iso, N_LIST - 1, replace=False)
        cands = [smi] + list(par.smiles.values[iso])
        sub = t[t.inchikey14 == k]
        spec = [dict(mz=np.asarray(a, float), it=np.asarray(b, float), adduct=ad, prec=float(p), mode=1 if mo == 'positive' else -1)
                for a, b, ad, p, mo in zip(sub.ms2_mzs, sub.ms2_normalized_intensities, sub.adduct, sub.precursor_mz, sub.ionization_mode)][:16]
        fr = np.array([x if x is not None else -1.0 for x in frag_rescore.score_molecule(spec, cands, cache=fr_cache)])
        lists[k] = (cands, (fr - fr.mean()) / (fr.std() + 1e-9) + rng.normal(0, 1e-6, len(fr)))
    bonus = min(np.linspace(0, 4, 81), key=lambda b: abs(np.mean([np.argmax(z + b * (np.arange(len(z)) == 0)) == 0
                                                                    for _, z in lists.values()]) - P_TOP))
    rows, answer = [], {}
    for k, (cands, z) in lists.items():
        order = np.argsort(-(z + bonus * (np.arange(len(z)) == 0)), kind='stable')
        rows.append((mid[k], ';'.join(cands[i] for i in order)))
        answer[mid[k]] = cands[0]
    print(f'answer bonus {bonus:.2f} sd over z(MetFrag-lite)')
    pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(os.path.join(root, 'submission_base.csv'), index=False)
    pd.DataFrame({'molecule_id': [r[0] for r in rows], 'library_max': 0.5}).to_parquet(os.path.join(root, 'frozen_candidate_evidence.parquet'))
    t.assign(molecule_id=t.inchikey14.map(mid)).to_parquet(os.path.join(comp, 'test.parquet'))

    from pathlib import Path
    ns = {'ROOT': Path(root), 'COMP': Path(comp), 'SUBMITTED': 'sim', 'well_formed': lambda p: None, 'shutil': shutil}
    for f in ('src/casmi_research/integration/cells/contrastive_scores.py', 'src/casmi_research/baseline/cells/02_fingerprint.py', 'src/casmi_research/baseline/cells/04_fingerprint_network.py', 'src/casmi_research/integration/cells/cssm_list_scores.py'):
        src = open(f, encoding='utf8').read().replace("sorted(glob.glob('/kaggle/input/**/cssm*.pt', recursive=True))", repr(list(ckpts)))
        exec(compile(src, f, 'exec'), ns)
    score, memo = ns['cssm_scores'], {}

    def cached(path, lists):                    # every configuration scores the same lists
        key = tuple(sorted(lists))
        if key not in memo:
            memo[key] = score(path, lists)
        return memo[key]
    ns['cssm_scores'] = cached
    overlay = open('src/casmi_research/isomers/cells/same_formula_overlay.py', encoding='utf8').read()
    base = pd.read_csv(os.path.join(root, 'submission_base.csv'), dtype=str, keep_default_na=False)
    before = np.array([rr(s, answer[m]) for m, s in zip(base.molecule_id, base.smiles)])
    print(f'{len(base)} simulated molecules, base MRR {before.mean():.4f} (answer top-1 {np.mean(before == 1):.3f})')
    for alpha, net in CONFIGS:
        shutil.copyfile(os.path.join(root, 'submission_base.csv'), os.path.join(root, 'submission.csv'))
        src = overlay.replace('OV_ALPHA, OV_TAU, OV_NET = 0.5, 0.9, 0.0', f'OV_ALPHA, OV_TAU, OV_NET = {alpha}, 0.9, {net}')
        exec(compile(src, 'overlay', 'exec'), ns)
        after = pd.read_csv(os.path.join(root, 'submission.csv'), dtype=str, keep_default_na=False)
        a = np.array([rr(s, answer[m]) for m, s in zip(after.molecule_id, after.smiles)])
        d = a - before
        linked = np.array([m in ns.get('NET', {}) for m in after.molecule_id])
        msg = f'alpha {alpha} net {net}: MRR {a.mean():.4f} ({d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}), better {int((d > 0).sum())}, worse {int((d < 0).sum())}'
        if linked.any():
            msg += f' | linked {linked.sum()}: {d[linked].mean():+.4f}, unlinked {d[~linked].mean():+.4f}'
        print(msg)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('work'); ap.add_argument('ckpts', nargs='+'); ap.add_argument('--p-top', type=float, default=0.45)
    A = ap.parse_args()
    main(A.work, A.ckpts, A.p_top)
