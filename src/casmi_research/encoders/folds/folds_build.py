"""Provenance: original.

Kaggle CPU kernel: structure clusters and 5 folds for out-of-fold training (dataset your-username/casmi26-folds).

Structures: train.parquet, the candidate pool (casmi26-folds-inputs/pool_meta.parquet) and the PubChem-isomer benchmark
(casmi26-pcisomer-inputs/structures.csv). Cluster = generic Murcko scaffold, scaffolds merged by exact Butina at Morgan r2
2048 Tanimoto >= 0.6 (acyclic structures: Butina on the molecule). Fold = crc32(cluster) % 5; inner validation =
crc32('inner:' + cluster) % 10 == 0. nn_drop bit k: a training structure outside fold k with Tanimoto >= 0.8 to a training
structure of fold k; nn_drop_ext bit k: the same against the non-training structures of fold k. Format: docs/03-contrastive-encoders.md.
"""
import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd

LOOKUP = ''
README = ''
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
IN = os.environ.get('FOLDS_IN', '/kaggle/input')
found = lambda pat: sorted(glob.glob(IN + '/**/' + pat, recursive=True), key=len)
try:
    import rdkit
except ImportError:
    whl = [w for w in found('rdkit-*.whl') if 'cp%d%d-' % sys.version_info[:2] in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
import rdkit
from multiprocessing import Pool
from numba import njit, prange, types
from numba.extending import intrinsic
OUT = os.environ.get('FOLDS_OUT', '/kaggle/working/folds')
SAMPLE = int(os.environ.get('FOLDS_SAMPLE', '0'))
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, 'folds_lookup.py'), 'w').write(LOOKUP)
open(os.path.join(OUT, 'README.md'), 'w').write(README)
sys.path.insert(0, OUT)
import folds_lookup as fl
log('rdkit', rdkit.__version__, 'cores', os.cpu_count())


@intrinsic
def popc(typingctx, x):
    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])
    return types.int64(types.uint64), codegen


@njit(inline='always')
def inter(a, b):
    s = 0
    for w in range(a.shape[0]):
        s += popc(a[w] & b[w])
    return s


@njit(parallel=True)
def count_nb(F, pc, lo, hi, perm, thr):
    cnt = np.zeros(F.shape[0], np.int64)
    for t in prange(F.shape[0]):
        i = perm[t]
        c = 0
        for j in range(lo[i], hi[i]):
            if j != i:
                x = inter(F[i], F[j])
                u = pc[i] + pc[j] - x
                if u > 0 and x >= thr * u:
                    c += 1
        cnt[i] = c
    return cnt


@njit
def butina(F, pc, lo, hi, order, thr):
    cen = np.full(F.shape[0], -1, np.int64)
    for t in range(order.shape[0]):
        i = order[t]
        if cen[i] >= 0:
            continue
        cen[i] = i
        for j in range(lo[i], hi[i]):
            if cen[j] < 0:
                x = inter(F[i], F[j])
                u = pc[i] + pc[j] - x
                if u > 0 and x >= thr * u:
                    cen[j] = i
    return cen


@njit(parallel=True)
def near_folds(Fq, pq, fq, Fr, pr, fr, lo, hi, perm, thr):
    out = np.zeros(Fq.shape[0], np.uint8)
    for t in prange(Fq.shape[0]):
        i = perm[t]
        m = 0
        for j in range(lo[i], hi[i]):
            if fr[j] == fq[i] or (m >> fr[j]) & 1:
                continue
            x = inter(Fq[i], Fr[j])
            u = pq[i] + pr[j] - x
            if u > 0 and x >= thr * u:
                m |= 1 << fr[j]
        out[i] = m
    return out


def popcount(F):
    return np.unpackbits(F.view(np.uint8), axis=1).sum(1).astype(np.int64)


def windows(pq, pr, thr):
    return (np.searchsorted(pr, thr * pq - 1e-9, 'left').astype(np.int64),
            np.searchsorted(pr, pq / thr + 1e-9, 'right').astype(np.int64))


def cluster_butina(F, thr):
    """Exact Butina (no reordering): returns the centroid index of every row."""
    pc = popcount(F)
    srt = np.argsort(pc, kind='stable')
    Fs, ps = np.ascontiguousarray(F[srt]), pc[srt]
    lo, hi = windows(ps, ps, thr)
    perm = np.random.default_rng(0).permutation(len(Fs)).astype(np.int64)
    t = time.time()
    cnt = count_nb(Fs, ps, lo, hi, perm, thr)
    log(f'  neighbour counts of {len(Fs):,} in {time.time() - t:.0f} s: mean {cnt.mean():.1f}, max {cnt.max():,}')
    order = np.lexsort((srt, -cnt)).astype(np.int64)
    t = time.time()
    cen = butina(Fs, ps, lo, hi, order, thr)
    log(f'  Butina in {time.time() - t:.0f} s: {len(np.unique(cen)):,} clusters')
    out = np.empty(len(F), np.int64)
    out[srt] = srt[cen]
    return out


def feat(a):
    smi, need_key = a
    m = fl.mol_of(smi)
    if m is None:
        return None
    sc, _ = fl.scaffold_of(m)
    return sc, fl.morgan(m).tobytes(), fl.key_of(m) if need_key else ''


def pmap(f, xs):
    if os.name == 'nt':
        return list(map(f, xs))
    with Pool(os.cpu_count()) as p:
        return p.map(f, xs, chunksize=2000)


def scaffold_fp(sc):
    m = fl.mol_of(sc[2:] if sc.startswith('M:') else sc)
    return fl.morgan(m).tobytes() if m is not None else bytes(fl.FP_BITS // 8)


# structures
tr = pd.read_parquet([p for p in found('train.parquet') if 'enveda' in p.lower() or 'competitions' in p][0],
                     columns=['inchikey14', 'normalized_smiles']).drop_duplicates('inchikey14')
ts = pd.read_parquet(found('train_structs.parquet')[0], columns=['inchikey14', 'key'])
tr = tr.merge(ts, on='inchikey14', how='left').rename(columns={'normalized_smiles': 'smiles'})
tr['key'] = tr.key.fillna('')
pool = pd.read_parquet(found('pool_meta.parquet')[0], columns=['key', 'smiles', 'train_sid'])
pc = pd.read_csv([p for p in found('structures.csv') if 'pcisomer' in p][0], usecols=['key', 'smiles', 'src'])
if SAMPLE:
    tr, pool, pc = tr.sample(SAMPLE, random_state=0), pool.sample(2 * SAMPLE, random_state=0), pc.sample(SAMPLE, random_state=0)
log(f'train {len(tr):,} (no RDKit key yet {(tr.key == "").sum():,}), pool {len(pool):,}, pcisomer {len(pc):,}')
S = pd.DataFrame(dict(key=tr.key.values, inchikey14=tr.inchikey14.values, smiles=tr.smiles.values, train=True))
extra = pool[pool.train_sid < 0][['key', 'smiles']]
S = pd.concat([S, extra.assign(inchikey14='', train=False)], ignore_index=True)
known = set(S.key)
S = pd.concat([S, pc[~pc.key.isin(known)][['key', 'smiles']].drop_duplicates('key').assign(inchikey14='', train=False)], ignore_index=True)
log(f'{len(S):,} structures')

t = time.time()
R = pmap(feat, list(zip(S.smiles.tolist(), (S.key == '').tolist())))
ok = np.array([r is not None for r in R])
S['scaffold'] = [r[0] if r else '' for r in R]
rk = np.array([r[2] if r else '' for r in R], dtype=object)
fill = (S.key.values == '') & (rk != '')
S.loc[fill, 'key'] = rk[fill]
S.loc[S.key == '', 'key'] = S.inchikey14[S.key == '']
FP = np.zeros((len(S), fl.FP_BITS // 64), np.uint64)
for i, r in enumerate(R):
    if r:
        FP[i] = np.frombuffer(r[1], np.uint64)
del R
log(f'featurised in {time.time() - t:.0f} s: {(~ok).sum():,} unparsable, {(ok & (S.scaffold == "")).sum():,} acyclic, '
    f'{S.scaffold[ok & (S.scaffold != "")].nunique():,} scaffolds ({S.scaffold.str.startswith("M:").sum():,} non-generic fallbacks), '
    f'RDKit key differs from train inchikey14 for {(S.train & (S.key != S.inchikey14)).sum():,} training structures, '
    f'duplicate keys {S.key.duplicated().sum():,}')
S['pool'] = S.train & S.key.isin(set(pool.key[pool.train_sid >= 0])) | ~S.train & S.key.isin(set(pool.key))
S['pc_truth'] = S.key.isin(set(pc.key[pc.src == 1]))
S['pc_isomer'] = S.key.isin(set(pc.key[pc.src != 1]))

# scaffold clusters
scaf = np.array(sorted(set(S.scaffold[ok & (S.scaffold != '')])), dtype=object)
t = time.time()
SF = np.frombuffer(b''.join(pmap(scaffold_fp, scaf.tolist())), np.uint64).reshape(len(scaf), -1)
log(f'{len(scaf):,} scaffold fingerprints in {time.time() - t:.0f} s')
cs = cluster_butina(SF, fl.T_CLUSTER)
scaf_cluster = np.array(['S:' + s for s in scaf[cs]], dtype=object)
cl = pd.Series(scaf_cluster, index=scaf)

# acyclic clusters
acy = ok & (S.scaffold == '').values
ak = S.key.values[acy]
first = ~pd.Series(ak).duplicated().values
AF = FP[np.flatnonzero(acy)[first]]
ca = cluster_butina(AF, fl.T_CLUSTER)
acy_keys = ak[first]
acl = pd.Series(np.array(['A:' + k for k in acy_keys[ca]], dtype=object), index=acy_keys)

cluster = np.empty(len(S), dtype=object)
ring = ok & (S.scaffold != '').values
cluster[ring] = cl.reindex(S.scaffold.values[ring]).values
cluster[acy] = acl.reindex(ak).values
cluster[~ok] = ['X:' + k for k in S.key.values[~ok]]
S['cluster'] = cluster
uc = pd.unique(S.cluster)
fmap = pd.Series([fl.fold_of(c) for c in uc], index=uc)
imap = pd.Series([fl.inner_of(c) for c in uc], index=uc)
S['fold'] = fmap.reindex(S.cluster.values).values.astype(np.int8)
S['inner'] = imap.reindex(S.cluster.values).values.astype(bool)

# near neighbours of training structures in other folds
t = time.time()
trn = np.flatnonzero(S.train.values & ok)
Fq, pq, fq = FP[trn], popcount(FP[trn]), S.fold.values[trn].astype(np.int64)
srt = np.argsort(pq, kind='stable')
Fr, pr, fr = np.ascontiguousarray(Fq[srt]), pq[srt], fq[srt]
lo, hi = windows(pq, pr, fl.T_NEAR)
perm = np.random.default_rng(1).permutation(len(trn)).astype(np.int64)
nn = near_folds(Fq, pq, fq, Fr, pr, fr, lo, hi, perm, fl.T_NEAR)
S['nn_drop'] = np.uint8(0)
S.loc[trn, 'nn_drop'] = nn
log(f'near neighbours among training structures in {time.time() - t:.0f} s')
t = time.time()
oth = np.flatnonzero(~S.train.values & ok)
po = popcount(FP[oth])
srt = np.argsort(po, kind='stable')
Fr, pr, fr = np.ascontiguousarray(FP[oth][srt]), po[srt], S.fold.values[oth][srt].astype(np.int64)
lo, hi = windows(pq, pr, fl.T_NEAR)
nx = near_folds(Fq, pq, fq, Fr, pr, fr, lo, hi, perm, fl.T_NEAR)
S['nn_drop_ext'] = np.uint8(0)
S.loc[trn, 'nn_drop_ext'] = nx
log(f'near neighbours among the other structures in {time.time() - t:.0f} s')

# outputs
cols = ['key', 'inchikey14', 'smiles', 'scaffold', 'cluster', 'fold', 'inner', 'train', 'pool', 'pc_truth', 'pc_isomer', 'nn_drop', 'nn_drop_ext']
S[cols].to_parquet(os.path.join(OUT, 'structures.parquet'), index=False)
n_by = S[ring].groupby('scaffold').agg(n=('key', 'size'), n_train=('train', 'sum'))
sc_df = pd.DataFrame(dict(scaffold=scaf, cluster=scaf_cluster, centroid=cs == np.arange(len(scaf))))
sc_df = sc_df.join(n_by, on='scaffold')
sc_df.to_parquet(os.path.join(OUT, 'scaffolds.parquet'), index=False)
cen_s, cen_a = np.flatnonzero(cs == np.arange(len(scaf))), np.flatnonzero(ca == np.arange(len(acy_keys)))
np.savez(os.path.join(OUT, 'centroids.npz'), fp=np.concatenate([SF[cen_s], AF[cen_a]]).view(np.uint8),
         cluster=np.array(['S:' + s for s in scaf[cen_s]] + ['A:' + k for k in acy_keys[cen_a]], dtype=str),
         kind=np.array(['S'] * len(cen_s) + ['A'] * len(cen_a), dtype=str))

# summary
T = S[S.train]
size = S.groupby('cluster').size().sort_values(ascending=False)
tsize = T.groupby('cluster').size().sort_values(ascending=False)
summ = dict(rdkit=rdkit.__version__, structures=len(S), train=int(S.train.sum()), pool=int(S.pool.sum()), pc_truth=int(S.pc_truth.sum()),
            pc_isomer=int(S.pc_isomer.sum()), unparsable=int((~ok).sum()), acyclic=int(acy.sum()), scaffolds=len(scaf),
            clusters=int(S.cluster.nunique()), scaffold_clusters=int(len(cen_s)), acyclic_clusters=int(len(cen_a)),
            train_clusters=int(T.cluster.nunique()),
            largest_clusters=[(c, int(n), int(tsize.get(c, 0))) for c, n in size.head(15).items()],
            largest_train_share=float(tsize.iloc[0] / len(T)),
            train_per_fold=T.fold.value_counts().reindex(range(fl.NFOLD), fill_value=0).astype(int).tolist(),
            all_per_fold=S.fold.value_counts().reindex(range(fl.NFOLD), fill_value=0).astype(int).tolist(),
            pc_truth_per_fold=S[S.pc_truth].fold.value_counts().reindex(range(fl.NFOLD), fill_value=0).astype(int).tolist(),
            inner_share_train=float(T.inner.mean()),
            nn_drop_per_fold=[int(((T.nn_drop.values >> k) & 1).sum()) for k in range(fl.NFOLD)],
            nn_drop_ext_per_fold=[int(((T.nn_drop_ext.values >> k) & 1).sum()) for k in range(fl.NFOLD)],
            train_size_per_fold=[int(((T.fold != k) & ~T.inner & ((T.nn_drop.values >> k) & 1 == 0)).sum()) for k in range(fl.NFOLD)],
            inner_size_per_fold=[int(((T.fold != k) & T.inner & ((T.nn_drop.values >> k) & 1 == 0)).sum()) for k in range(fl.NFOLD)])

# check the runtime lookup on structures it has not seen by key
fm = fl.FoldMap(OUT)
smp = S[ok].sample(3000, random_state=0)
got = [fm.cluster(s, key='?') for s in smp.smiles]
agree = np.array(got) == smp.cluster.values
acyc = (smp.scaffold == '').values
summ['lookup_check'] = dict(n=len(smp), agree_ring=float(agree[~acyc].mean()), agree_acyclic=float(agree[acyc].mean()) if acyc.any() else None,
                            agree_by_key=float(np.mean([fm.cluster(s) == c for s, c in zip(smp.smiles[:500], smp.cluster[:500])])))
summ['minutes'] = round((time.time() - T0) / 60, 1)
json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
for f in sorted(os.listdir(OUT)):
    print(f'{f:22s} {os.path.getsize(os.path.join(OUT, f)) / 1e6:8.1f} MB')
