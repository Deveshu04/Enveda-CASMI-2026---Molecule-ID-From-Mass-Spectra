"""Provenance: original.

Inputs of the slot-A MIST-NP jobs that come from train.parquet (Kaggle CPU kernel; output copied to dataset
your-username/casmi26-mist-npreal): python mist_np_real.py <config.json>.

evalset/: the unseen-NP evaluation set. Natural products of train.parquet = structures of `enveda-np-examples` or pool
structures that are both training structures and in an open NP database (pool_meta `src` 3); unseen = InChIKey first block in
no MassSpecGym split and not in CANOPUS train (casmi26-mist-aug `structure_ids.npy`); at most `eval_max` molecules in crc32
order, each with up to `per_mol` positive spectra (crc32 order, top 60 peaks), its cluster (casmi26-folds) and its
same-formula PubChem decoys (casmi26-mist-decoys, own structure removed, little-endian packed).
real/: positive spectra of every other training structure for the timsTOF-weighted variant. Hold-outs of an evaluation
structure (pcisomer truth or evaluation-set molecule): its whole cluster when the cluster has at most `cluster_cap`
structures (held_clusters.json), otherwise the structure and every structure within Morgan r2 2048 Tanimoto 0.8 of it
(held_keys.json, folds keys); the generic-scaffold clusters reach 69,663 structures, so whole-cluster hold-outs of large
clusters would remove most of the data. Up to `per_mol` spectra per structure and adduct.
Spectra files: key index, adduct, precursor m/z, timsTOF flag, offsets, m/z and intensity (float32, top 60 by intensity).
"""
import glob, json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.parquet as pq

T0 = time.time()
say = lambda *a: print(f'[{time.time() - T0:.0f}s]', *a, flush=True)
cfg = json.load(open(sys.argv[1]))
OUT = cfg['out']
POS = ('[M+H]+', '[M+Na]+', '[M+K]+', '[M-H2O+H]+', '[M+NH4]+')
COLS = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct', 'instrument_type', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']


def found(pattern):
    hits = sorted(glob.glob('/kaggle/input/**/' + pattern, recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def crc(s):
    return zlib.crc32(s.encode())


def read_group(i):
    t = pq.ParquetFile(TRAIN).read_row_group(i, columns=COLS).to_pandas()
    t = t[t.adduct.isin(POS) & (t.ms2_mzs.map(len) > 0)]
    keep = t.inchikey14.isin(WANT).values
    t = t[keep]
    out = []
    for r in t.itertuples():
        mz, it = np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32)
        top = np.argsort(-it, kind='stable')[:60]
        o = np.sort(top)
        out.append((r.inchikey14, r.adduct, float(r.precursor_mz), r.instrument_type == 'timsTOF', r.ingest_lib, mz[o], it[o],
                    crc(f'{r.inchikey14}:{r.adduct}:{float(r.precursor_mz):.4f}:{len(mz)}:{float(it.sum()):.6f}')))
    return out


def fp2048(smiles):
    """Morgan r2 2048 bits as uint64 words [n, 32] (zeros when unparsable)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 256), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
    return out.view(np.uint64)


def write_spectra(path, rows, keys):
    kid = {k: i for i, k in enumerate(keys)}
    lens = np.array([len(r[5]) for r in rows], np.int64)
    np.savez(path, key_idx=np.array([kid[r[0]] for r in rows], np.int32), adduct=np.array([r[1] for r in rows]), prec=np.array([r[2] for r in rows], np.float32),
             tims=np.array([r[3] for r in rows], bool), start=np.concatenate([[0], np.cumsum(lens)]), mz=np.concatenate([r[5] for r in rows]),
             it=np.concatenate([r[6] for r in rows]), keys=np.array(keys))


if __name__ == '__main__':
    os.makedirs(f'{OUT}/evalset', exist_ok=True)
    os.makedirs(f'{OUT}/real', exist_ok=True)
    TRAIN = max(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=os.path.getsize)
    meta = pq.ParquetFile(TRAIN).read(columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
    libs = meta.groupby('inchikey14').ingest_lib.agg(lambda x: sorted(set(x)))
    first = meta.drop_duplicates('inchikey14').set_index('inchikey14')
    say('train structures', len(libs))
    F = pd.read_parquet(found('casmi26-folds/structures.parquet'), columns=['key', 'inchikey14', 'smiles', 'cluster', 'pc_truth', 'train'])
    CAP = cfg.get('cluster_cap', 2000)
    size = F.groupby('cluster').size()
    clus = F[F.inchikey14 != ''].drop_duplicates('inchikey14').set_index('inchikey14').cluster
    held = {c for c in set(F.cluster[F.pc_truth.astype(bool)]) if size[c] <= CAP}
    pool = pd.read_parquet(found('pool_meta.parquet'), columns=['key', 'src'])
    np_keys = set(pool.key[pool.src == 3])
    key_of = F[F.inchikey14 != ''].drop_duplicates('inchikey14').set_index('inchikey14').key
    seen = set()
    for p in glob.glob('/kaggle/input/**/compact/msg/**/structure_ids.npy', recursive=True) + glob.glob('/kaggle/input/**/compact/canopus/train/**/structure_ids.npy', recursive=True):
        seen |= set(np.load(p).astype(str).tolist())
    say('MSG any + CANOPUS train structures', len(seen), 'np pool keys', len(np_keys), 'held clusters (pcisomer)', len(held))
    is_np = pd.Series({k: ('enveda-np-examples' in l) or (key_of.get(k) in np_keys) for k, l in libs.items()})
    unseen = pd.Series({k: (k not in seen) and (key_of.get(k, k) not in seen) for k in libs.index})
    cand = sorted([k for k in libs.index if is_np[k] and unseen[k] and k in clus.index and clus[k] not in held], key=crc)
    say('NP train structures', int(is_np.sum()), 'unseen', int((is_np & unseen).sum()), 'eligible', len(cand))

    WANT = set(cand)
    with Pool(cfg['workers']) as p:
        rows = [r for part in p.map(read_group, range(pq.ParquetFile(TRAIN).num_row_groups)) for r in part]
    by = {}
    for r in sorted(rows, key=lambda r: r[7]):
        by.setdefault(r[0], []).append(r)
    ev_keys = [k for k in cand if k in by][:cfg['eval_max']]
    ev_rows = [r for k in ev_keys for r in by[k][:cfg['per_mol']]]
    write_spectra(f'{OUT}/evalset/spectra.npz', ev_rows, ev_keys)
    em = pd.DataFrame(dict(key=ev_keys, smiles=[first.normalized_smiles[k] for k in ev_keys], formula=[first.molecular_formula[k] for k in ev_keys],
                           cluster=[clus[k] for k in ev_keys], libs=['|'.join(libs[k]) for k in ev_keys], n_spec=[min(len(by[k]), cfg['per_mol']) for k in ev_keys],
                           tims=[any(r[3] for r in by[k][:cfg['per_mol']]) for k in ev_keys], np_examples=['enveda-np-examples' in libs[k] for k in ev_keys]))
    em.to_parquet(f'{OUT}/evalset/molecules.parquet')
    say('evalset', len(em), 'spectra', len(ev_rows), 'tims molecules', int(em.tims.sum()), 'libs', em.libs.str.split('|').explode().value_counts().head(8).to_dict())

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    X = os.path.dirname(found('decoy_fp.npy'))
    dfp, dstart, dforms = np.load(f'{X}/decoy_fp.npy', mmap_mode='r'), np.load(f'{X}/decoy_start.npy'), json.load(open(f'{X}/decoy_forms.json'))
    at = {f: (a, b) for f, a, b in zip(dforms, dstart[:-1], dstart[1:])}
    own, blocks, start = [], [], [0]
    for s, f in zip(em.smiles, em.formula):
        o = np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.uint8), bitorder='little')
        a, b = at.get(f, (0, 0))
        d = np.packbits(np.unpackbits(np.asarray(dfp[a:b]), axis=1), axis=1, bitorder='little') if b > a else np.zeros((0, 512), np.uint8)
        d = d[(d != o).any(1)]
        own.append(o); blocks.append(d); start.append(start[-1] + len(d))
    np.savez(f'{OUT}/evalset/decoys.npz', own=np.stack(own), fp=np.concatenate(blocks), start=np.array(start, np.int64))
    sizes = np.diff(start)
    say('evalset decoys median', float(np.median(sizes)), 'none for', int((sizes == 0).sum()))

    q = pd.concat([F[F.pc_truth.astype(bool)][['key', 'smiles', 'cluster']],
                   pd.DataFrame(dict(key=[key_of.get(k, k) for k in em.key], smiles=em.smiles.values, cluster=em.cluster.values))])
    held = {c for c in q.cluster if size[c] <= CAP}
    big = q[~q.cluster.isin(held)]
    with Pool(cfg['workers']) as p:
        FP = np.concatenate(p.map(fp2048, [list(F.smiles.values[i:i + 20000]) for i in range(0, len(F), 20000)]))
    QP = fp2048(list(big.smiles.values))
    nf = np.bitwise_count(FP).sum(1)
    near = np.zeros(len(F), bool)
    for x in QP:
        inter = np.bitwise_count(FP & x).sum(1)
        near |= inter >= 0.8 * (nf + np.bitwise_count(x).sum() - inter)
    held_keys = set(F.key.values[near]) | set(big.key)
    say('hold-outs: whole clusters', len(held), f'(<= {CAP} structures); structures near the', len(big), 'evaluation structures of larger clusters', len(held_keys))
    WANT = {k for k in libs.index if k in clus.index and clus[k] not in held and key_of.get(k, k) not in held_keys}
    with Pool(cfg['workers']) as p:
        rows = [r for part in p.map(read_group, range(pq.ParquetFile(TRAIN).num_row_groups)) for r in part]
    by = {}
    for r in sorted(rows, key=lambda r: r[7]):
        by.setdefault((r[0], r[1]), []).append(r)
    tr_rows = [r for v in by.values() for r in v[:cfg['per_mol']]]
    tr_keys = sorted({r[0] for r in tr_rows})
    write_spectra(f'{OUT}/real/spectra.npz', tr_rows, tr_keys)
    pd.DataFrame(dict(key=tr_keys, smiles=[first.normalized_smiles[k] for k in tr_keys], formula=[first.molecular_formula[k] for k in tr_keys],
                      cluster=[clus[k] for k in tr_keys])).to_parquet(f'{OUT}/real/structures.parquet')
    json.dump(sorted(held), open(f'{OUT}/held_clusters.json', 'w'))
    json.dump(sorted(held_keys), open(f'{OUT}/held_keys.json', 'w'))
    summary = dict(held_keys=len(held_keys), held_big_queries=len(big), cluster_cap=CAP, evalset=len(em), evalset_spectra=len(ev_rows), evalset_tims=int(em.tims.sum()), evalset_np_examples=int(em.np_examples.sum()),
                   real_structures=len(tr_keys), real_spectra=len(tr_rows), real_tims_spectra=int(sum(r[3] for r in tr_rows)), held_clusters=len(held),
                   decoy_median=float(np.median(sizes)), decoy_none=int((sizes == 0).sum()))
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1)
    say('done', json.dumps(summary))
