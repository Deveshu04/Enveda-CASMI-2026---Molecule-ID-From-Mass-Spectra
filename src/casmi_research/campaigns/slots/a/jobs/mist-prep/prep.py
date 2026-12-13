"""Provenance: original.

MIST-NP training data: python prep.py --atlas DIR --folds DIR --decoys DIR --real DIR --mistaug DIR --out DIR
[--workers N] [--limit-files K] [--limit-real N] [--mode spec].

Pool atlas (docs/04-isomer-rescoring.md; DIR = the Kaggle dataset or {ROOT}/runs/gl-atlas, parquet files; or, for tests,
glacier_worker npz shards with formulas plus pool_meta.parquet below DIR): every predicted spectrum
([M+H]+, QTOF, 20/40/60 eV) of a pool structure becomes one row of a coleygroup/MIST compact cache: the 10 most intense
peaks with their GLACIER fragment formula (an [M]+ fragment with a hydrogen is written as [M+H]+ of the formula minus H,
their canonical form; otherwise ion [M]+), intensities as predicted (max 1), then the precursor formula token.
Real spectra (casmi26-mist-npreal `real/`, for mist-np-tims): featurised per spectrum by src/casmi_research/encoders/mist/mist_aug.py in --mode, as
the voter and mist-eval featurise test spectra. Hold-outs by structure cluster (casmi26-folds): `held` = the clusters of
the PubChem-isomer truths and of the unseen-NP evaluation set when the cluster has at most 2,000 structures
(`held_clusters.json` of casmi26-mist-npreal), else those structures and their Tanimoto >= 0.8 neighbours (`held_keys.json`);
`val` = inner validation clusters of the pool; `train` = the rest. Decoys per formula: PubChem same-formula decoys
(casmi26-mist-decoys) plus up to `pool_cap` pool structures of the formula.
Output: np/{train,val} and real/train (compact caches plus `formula_id.npy`; real also `tims.npy`), decoys/
(decoy_fp.npy little-endian packed, decoy_start.npy, decoy_forms.json), split.parquet, summary.json.
"""
import argparse, glob, json, os, re, subprocess, sys, zlib
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mistnp as mn

ap = argparse.ArgumentParser()
ap.add_argument('--atlas', required=True)
ap.add_argument('--folds', required=True)
ap.add_argument('--decoys', required=True)
ap.add_argument('--real', required=True)
ap.add_argument('--mistaug', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--mode', default='spec')
ap.add_argument('--workers', type=int, default=int(os.environ.get('JOB_CORES', 8)))
ap.add_argument('--peaks', type=int, default=10)
ap.add_argument('--pool-cap', type=int, default=256)
ap.add_argument('--limit-files', type=int, default=0)
ap.add_argument('--limit-real', type=int, default=0)
A = ap.parse_args()
H, QTOF, UNKNOWN, M_PLUS = 1, 3, 4, 5

try:
    import pyarrow.parquet as pq
except ImportError:
    site = os.path.join(A.out, 'site')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', site, 'pyarrow'], check=True)
    sys.path.insert(0, site)
    import pyarrow.parquet as pq
import pandas as pd
import mist_aug as ma
ma.INPUT = os.path.dirname(os.path.abspath(A.mistaug))
ma.setup()
EL = {e: i for i, e in enumerate(mn.ELEMENTS)}


def formula_vec(f):
    v = np.zeros(18, np.int16)
    for a, n in re.findall(r'([A-Z][a-z]?)(\d*)', f or ''):
        if a not in EL:
            return None
        v[EL[a]] += int(n or 1)
    return v if v.any() else None


def read_npz(path):
    """A glacier_worker shard (GLACIER-ATLAS.md "Shards", written with --formulas) as the parquet columns."""
    z = np.load(path)
    end = np.cumsum(z['cnt'].ravel()).reshape(z['cnt'].shape)
    start = end - z['cnt']
    vec = {f: formula_vec(f) for f in z['forms'].astype(str)}
    rows = []
    for i, p in enumerate(z['pid']):
        if not z['ok'][i]:
            continue
        for e in range(z['cnt'].shape[1]):
            a, b = start[i, e], end[i, e]
            if b > a:
                fv = [vec[f] for f in z['forms'][z['fid'][a:b]].astype(str)]
                if any(v is None for v in fv):
                    continue
                rows.append(dict(pid=int(p), formula=POOL_FORMULA.get(int(p)), collision_energy=float(z['ces'][e]), intensity=z['it'][a:b],
                                 frag_ion=z['ion'][a:b], frag_counts=np.stack(fv).ravel()))
    return pd.DataFrame(rows, columns=['pid', 'formula', 'collision_energy', 'intensity', 'frag_ion', 'frag_counts'])


def shard(path):
    """Compact rows of one atlas file: (pid, form_vec, ion_vec, intens, lengths, formula)."""
    t = read_npz(path) if path.endswith('.npz') else pq.read_table(path, columns=['pid', 'formula', 'collision_energy', 'intensity', 'frag_ion', 'frag_counts']).to_pandas()
    t = t[t.pid.map(SPLIT).isin(['train', 'val']).values]
    n, W = len(t), mn.WIDTH
    form, ion, inten, lens = np.zeros((n, W, 18), np.int16), np.zeros((n, W), np.uint8), np.zeros((n, W), np.float16), np.zeros(n, np.uint8)
    ok = np.zeros(n, bool)
    roots = {}
    for i, (f, it, fi, fc) in enumerate(zip(t.formula.values, t.intensity.values, t.frag_ion.values, t.frag_counts.values)):
        if f not in roots:
            roots[f] = formula_vec(f)
        root = roots[f]
        if root is None or it is None or not len(it):
            continue
        it = np.asarray(it, np.float32)
        counts = np.asarray(fc, np.int16).reshape(-1, 18)
        fion = np.asarray(fi, np.int8)
        top = np.argsort(-it, kind='stable')[:A.peaks]
        c, a = counts[top].copy(), np.where(fion[top] == 1, M_PLUS, 0).astype(np.uint8)
        shift = (a == M_PLUS) & (c[:, H] >= 1)
        c[shift, H] -= 1
        a[shift] = 0
        good = (c >= 0).all(1) & (c.sum(1) > 0)
        c, a, v = c[good], a[good], it[top][good]
        m = len(v)
        form[i, :m], ion[i, :m], inten[i, :m] = c, a, v
        form[i, m], ion[i, m], inten[i, m] = root, 0, 1.0
        lens[i] = m + 1
        ok[i] = m > 0
    return t.pid.values[ok], form[ok], ion[ok], inten[ok], lens[ok], t.formula.values[ok]


def real_chunk(lo_hi):
    """Compact rows of real spectra lo..hi-1 featurised by mist_aug in --mode: (row index, form_vec, ion_vec, intens, lengths)."""
    lo, hi = lo_hi
    W = mn.WIDTH
    idx, form, ion, inten, lens = [], [], [], [], []
    for r in range(lo, hi):
        k = R['key_idx'][r]
        f = RS_FORM[k]
        if f is None or R['adduct'][r] not in ma.THEIR_ION:
            continue
        a, b = R['start'][r], R['start'][r + 1]
        try:
            x = ma.featurize(ma.peak_table([(R['mz'][a:b], R['it'][a:b])], float(R['prec'][r]), A.mode), f, R['adduct'][r])
        except Exception:
            x = None
        if x is None or len(x[2]) < 2:
            continue
        m = min(len(x[2]), W)
        F, I, V = np.zeros((W, 18), np.int16), np.zeros(W, np.uint8), np.zeros(W, np.float16)
        F[:m], I[:m], V[:m] = x[0][:m], x[1][:m], x[2][:m]
        idx.append(r); form.append(F); ion.append(I); inten.append(V); lens.append(m)
    if not idx:
        return np.zeros(0, np.int64), np.zeros((0, W, 18), np.int16), np.zeros((0, W), np.uint8), np.zeros((0, W), np.float16), np.zeros(0, np.uint8)
    return np.array(idx), np.stack(form), np.stack(ion), np.stack(inten), np.array(lens, np.uint8)


def fps(smiles):
    return mn.morgan_packed(smiles)


if __name__ == '__main__':
    os.makedirs(A.out, exist_ok=True)
    ctx = get_context('fork')
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(A.atlas, '**', 'glacier_atlas_*.parquet'), recursive=True))
    if files:
        S = pd.read_parquet(mn.find_one(A.atlas, 'structures.parquet'), columns=['pid', 'key', 'smiles', 'formula', 'ok'])
    else:
        files = sorted(glob.glob(os.path.join(A.atlas, '**', 'shards', 's*.npz'), recursive=True))
        S = pd.read_parquet(mn.find_one(A.atlas, 'pool_meta.parquet'), columns=['pid', 'key', 'smiles', 'formula'])
    POOL_FORMULA = dict(zip(S.pid.values.tolist(), S.formula.values))
    Fd = pd.read_parquet(mn.find_one(A.folds, 'structures.parquet'), columns=['key', 'cluster', 'inner', 'pc_truth'])
    held_clusters = set(json.load(open(mn.find_one(A.real, 'held_clusters.json'))))
    held_keys = set(json.load(open(mn.find_one(A.real, 'held_keys.json'))))
    info = Fd.drop_duplicates('key').set_index('key')
    cl, inner = S.key.map(info.cluster), S.key.map(info.inner)
    missing = cl.isna()
    cl = cl.where(~missing, 'K:' + S.key)
    inner = inner.where(~missing, [zlib.crc32(('inner:K:' + k).encode()) % 10 == 0 for k in S.key]).astype(bool)
    S['cluster'], S['split'] = cl.values, np.where(cl.isin(held_clusters) | S.key.isin(held_keys), 'held', np.where(inner, 'val', 'train'))
    SPLIT = dict(zip(S.pid.values, S.split.values))
    mn.say('pool structures', len(S), 'split', S.split.value_counts().to_dict(), 'not in folds', int(missing.sum()), 'held clusters', len(held_clusters), 'held keys', len(held_keys))

    files = files[:A.limit_files] if A.limit_files else files
    with ctx.Pool(min(A.workers, len(files))) as pool:
        parts = pool.map(shard, files, chunksize=1)
    pid = np.concatenate([p[0] for p in parts])
    arrays = dict(form_vec=np.concatenate([p[1] for p in parts]), ion_vec=np.concatenate([p[2] for p in parts]),
                  intens=np.concatenate([p[3] for p in parts]), lengths=np.concatenate([p[4] for p in parts]))
    rforms = np.concatenate([p[5] for p in parts])
    del parts
    mn.say('atlas spectra', len(pid), 'from', len(files), 'files')
    used = np.unique(pid)
    smi = S.set_index('pid').smiles
    with ctx.Pool(A.workers) as pool:
        fpu = np.concatenate(pool.map(fps, [list(smi.loc[used[i:i + 2000]].values) for i in range(0, len(used), 2000)]))
    good_fp = fpu.any(1)
    fp_of = dict(zip(used, range(len(used))))
    row_fp = np.array([fp_of[p] for p in pid])
    keep = good_fp[row_fp]

    RS = pd.read_parquet(mn.find_one(A.real, 'real/structures.parquet'))
    R = mn.load_npz(A.real, 'real/spectra.npz')
    assert list(R['keys'].astype(str)) == RS.key.astype(str).tolist()
    assert not set(RS.cluster) & held_clusters, 'a real training structure sits in a held cluster'
    RS_FORM = [f if formula_vec(f) is not None else None for f in RS.formula]
    n_real = len(R['key_idx']) if not A.limit_real else min(A.limit_real, len(R['key_idx']))
    with ctx.Pool(A.workers) as pool:
        rp = pool.map(real_chunk, [(i, min(i + 2000, n_real)) for i in range(0, n_real, 2000)])
    ridx = np.concatenate([p[0] for p in rp])
    real = dict(form_vec=np.concatenate([p[1] for p in rp]), ion_vec=np.concatenate([p[2] for p in rp]), intens=np.concatenate([p[3] for p in rp]),
                lengths=np.concatenate([p[4] for p in rp]))
    del rp
    rkeys = R['key_idx'][ridx]
    with ctx.Pool(A.workers) as pool:
        rfp = np.concatenate(pool.map(fps, [list(RS.smiles.values[i:i + 2000]) for i in range(0, len(RS), 2000)]))
    rgood = rfp[rkeys].any(1)
    mn.say('real spectra', n_real, 'featurised', len(ridx), 'with fingerprints', int(rgood.sum()), 'tims', int(R['tims'][ridx].sum()))

    forms = sorted(set(rforms[keep]) | set(RS.formula.values[rkeys[rgood]]))
    fid_of = {f: i for i, f in enumerate(forms)}
    X = os.path.dirname(mn.find_one(A.decoys, 'decoy_fp.npy'))
    dfp, dstart, dforms = np.load(f'{X}/decoy_fp.npy', mmap_mode='r'), np.load(f'{X}/decoy_start.npy'), json.load(open(f'{X}/decoy_forms.json'))
    pc = {f: (a, b) for f, a, b in zip(dforms, dstart[:-1], dstart[1:]) if b > a}
    S_ok = S[S.split.isin(['train', 'val']) & S.pid.isin(used)]
    by_form = S_ok.groupby('formula').pid.apply(lambda x: x.values).to_dict()
    out_fp, start = [], [0]
    for f in forms:
        bits = []
        if f in pc:
            bits.append(np.packbits(np.unpackbits(np.asarray(dfp[pc[f][0]:pc[f][1]]), axis=1), axis=1, bitorder='little'))
        own = by_form.get(f, np.zeros(0, np.int64))
        if len(own) > A.pool_cap:
            own = rng.choice(own, A.pool_cap, replace=False)
        own = np.array([fp_of[p] for p in own], np.int64)
        own = own[good_fp[own]] if len(own) else own
        if len(own):
            bits.append(fpu[own])
        block = np.unique(np.concatenate(bits), axis=0) if bits else np.zeros((0, 512), np.uint8)
        out_fp.append(block)
        start.append(start[-1] + len(block))
    os.makedirs(os.path.join(A.out, 'decoys'), exist_ok=True)
    np.save(os.path.join(A.out, 'decoys', 'decoy_fp.npy'), np.concatenate(out_fp))
    np.save(os.path.join(A.out, 'decoys', 'decoy_start.npy'), np.array(start, np.int64))
    json.dump(forms, open(os.path.join(A.out, 'decoys', 'decoy_forms.json'), 'w'))
    sizes = np.diff(start)
    mn.say('decoys', len(forms), 'formulas, median', float(np.median(sizes)), 'none for', float((sizes == 0).mean()))

    summary = dict(pool_structures=S.split.value_counts().to_dict(), held_clusters=len(held_clusters), files=len(files), decoy_formulas=len(forms),
                   decoys=int(start[-1]), decoy_median=float(np.median(sizes)), decoy_none=float((sizes == 0).mean()), mode=A.mode)
    split_of = np.array([SPLIT[p] for p in pid])
    for sp in ('train', 'val'):
        rows = np.flatnonzero(keep & (split_of == sp))
        rows = rows[rng.permutation(len(rows))]
        arr = {k: v[rows] for k, v in arrays.items()}
        arr['peak_type'] = np.zeros_like(arr['ion_vec'])
        arr['peak_type'][np.arange(len(rows)), arr['lengths'].astype(np.int64) - 1] = 3
        arr['instruments'] = np.full(len(rows), QTOF, np.uint8)
        arr['fingerprints'] = fpu[row_fp[rows]]
        mn.write_compact(os.path.join(A.out, 'np', sp), arr, 'np_pool_glacier', sp,
                         extra=dict(formula_id=np.array([fid_of[f] for f in rforms[rows]], np.int64), pid=pid[rows]))
        summary['np_' + sp] = dict(rows=len(rows), structures=int(len(np.unique(pid[rows]))), mean_peaks=float(arr['lengths'].mean() - 1) if len(rows) else 0)
        mn.say('np', sp, summary['np_' + sp])
    rows = np.flatnonzero(rgood)
    rows = rows[rng.permutation(len(rows))]
    arr = {k: v[rows] for k, v in real.items()}
    arr['peak_type'] = np.zeros_like(arr['ion_vec'])
    arr['peak_type'][np.arange(len(rows)), arr['lengths'].astype(np.int64) - 1] = 3
    arr['instruments'] = np.full(len(rows), UNKNOWN, np.uint8)
    arr['fingerprints'] = rfp[rkeys[rows]]
    mn.write_compact(os.path.join(A.out, 'real', 'train'), arr, 'train_parquet_real', 'train',
                     extra=dict(formula_id=np.array([fid_of[f] for f in RS.formula.values[rkeys[rows]]], np.int64), tims=R['tims'][ridx[rows]], key_idx=rkeys[rows]))
    summary['real_train'] = dict(rows=len(rows), structures=int(len(np.unique(rkeys[rows]))), tims_rows=int(R['tims'][ridx[rows]].sum()),
                                 mean_peaks=float(arr['lengths'].mean() - 1) if len(rows) else 0)
    S[['pid', 'key', 'formula', 'cluster', 'split']].to_parquet(os.path.join(A.out, 'split.parquet'))
    json.dump(summary, open(os.path.join(A.out, 'summary.json'), 'w'), indent=1)
    mn.say('done', json.dumps(summary))
