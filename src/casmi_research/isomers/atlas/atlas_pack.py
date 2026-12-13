"""Provenance: original.

Pool atlas packing: npz shards of glacier_worker.py (--formulas, --shard-size 2000) -> the parquet files of GLACIER-ATLAS.md.
The Kaggle pack kernel (build_glacier_atlas.py pack) and the slot-A job gl-atlas both use this file, so both write one format.

    python atlas_pack.py --pool pool_meta.parquet --out <dir> --source <dir> [--source <dir> ...] [--complete-only]

A source is any folder holding npz shards (sNNNNN.npz at any depth) or a packed atlas (glacier_atlas_NNN.parquet files with
their structures.parquet). Shard s = pool rows s*2000 .. s*2000+1999; file NNN = shards 40*NNN .. 40*NNN+39. A file already
in <out> is kept when it holds all its shards, rewritten when more of them are now available; --complete-only writes only
files whose 40 shards all exist. structures.parquet and manifest.json in <out> are rewritten every time.
"""
import argparse, glob, hashlib, json, os, re, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

SIZE, GROUP, PROTON = 2000, 40, 1.007276466812
MIST = ['C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si']
FORM = re.compile(r'([A-Z][a-z]?)(\d*)')
SCHEMA = pa.schema([('pid', pa.int64()), ('key', pa.string()), ('smiles', pa.string()), ('formula', pa.string()), ('adduct', pa.string()),
                    ('instrument', pa.string()), ('precursor_mz', pa.float64()), ('collision_energy', pa.float32()),
                    ('mz', pa.list_(pa.float32())), ('intensity', pa.list_(pa.float32())), ('frag_formula', pa.list_(pa.string())),
                    ('frag_ion', pa.list_(pa.int8())), ('frag_counts', pa.list_(pa.int16()))])
GLACIER = dict(package='ahmedberatozer/casmi26-glacier', gl_runner_sha256='5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca',
               glacier_pt_sha256='9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12', adduct='[M+H]+', instrument_token='QTOF',
               collision_energies=[20.0, 40.0, 60.0])


def fname(g):
    return f'glacier_atlas_{g:03d}.parquet'


def counts(forms):
    c = np.zeros((len(forms), len(MIST)), np.int16)
    for i, f in enumerate(forms):
        for e, n in FORM.findall(str(f)):
            c[i, MIST.index(e)] += int(n or 1)
    return c


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def shard_rows(n_pool, s):
    return min(SIZE, n_pool - s * SIZE)


def scan(sources, n_pool):
    """-> npz {shard: path}, packed {shard: (folder, status DataFrame of the shard)} of complete shards."""
    npz, packed = {}, {}
    for src in sources:
        if not src or not os.path.isdir(src):
            continue
        for f in sorted(glob.glob(os.path.join(src, '**', 's[0-9][0-9][0-9][0-9][0-9].npz'), recursive=True)):
            npz.setdefault(int(os.path.basename(f)[1:6]), f)
        for sp in sorted(glob.glob(os.path.join(src, '**', 'structures.parquet'), recursive=True)):
            d = os.path.dirname(sp)
            st = pd.read_parquet(sp, columns=['pid', 'ok', 'reason', 'n_spectra', 'file'])
            st = st[st.reason != 'not simulated']
            for s, g in st.groupby(st.pid.to_numpy() // SIZE):
                if len(g) == shard_rows(n_pool, int(s)) and all(os.path.exists(os.path.join(d, f)) for f in set(g.file) if f):
                    packed.setdefault(int(s), (d, g))
    return npz, packed


def npz_table(path, meta):
    z = np.load(path)
    pid, ok, why, cnt, ces = z['pid'], z['ok'], z['why'], z['cnt'].astype(np.int64), z['ces']
    mz, it, fid, forms, ion = z['mz'], z['it'], z['fid'], z['forms'], z['ion']
    fc = counts(forms.tolist())
    end = np.cumsum(cnt.ravel())
    start = end - cnt.ravel()
    ii, cc = np.nonzero(cnt > 0)
    flat = ii * cnt.shape[1] + cc
    m = meta.loc[pid[ii]]
    offs = np.concatenate([[0], np.cumsum(cnt.ravel()[flat])]).astype(np.int32)
    sel = np.concatenate([np.arange(start[f], end[f]) for f in flat]) if len(flat) else np.zeros(0, np.int64)
    lst = lambda o, v: pa.ListArray.from_arrays(pa.array(o), v)
    t = pa.table({'pid': pa.array(pid[ii], pa.int64()), 'key': pa.array(m['key'].tolist(), pa.string()), 'smiles': pa.array(m['smiles'].tolist(), pa.string()),
                  'formula': pa.array(m['formula'].tolist(), pa.string()), 'adduct': pa.array(['[M+H]+'] * len(ii), pa.string()),
                  'instrument': pa.array(['QTOF'] * len(ii), pa.string()), 'precursor_mz': pa.array(m['mass'].to_numpy(np.float64) + PROTON),
                  'collision_energy': pa.array(ces[cc], pa.float32()), 'mz': lst(offs, pa.array(mz[sel], pa.float32())),
                  'intensity': lst(offs, pa.array(it[sel], pa.float32())), 'frag_formula': lst(offs, pa.array(forms[fid[sel]].tolist(), pa.string())),
                  'frag_ion': lst(offs, pa.array(ion[sel], pa.int8())),
                  'frag_counts': lst(offs * len(MIST), pa.array(fc[fid[sel]].ravel(), pa.int16()))}, schema=SCHEMA)
    status = pd.DataFrame(dict(pid=pid.astype(np.int64), ok=ok.astype(bool), reason=why.astype(str), n_spectra=(cnt > 0).sum(1)))
    return t, status


def pack(pool_path, out, sources, complete_only=False, readme=None, extra=None, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    pool = pd.read_parquet(pool_path)
    meta = pool.set_index('pid')
    n_pool = len(pool)
    n_shards = -(-n_pool // SIZE)
    npz, packed = scan(list(sources) + [out], n_pool)
    have = set(npz) | set(packed)
    in_out = scan([out], n_pool)[1]
    status, written, cache = [], [], {}
    for g in range(-(-n_shards // GROUP)):
        group = list(range(g * GROUP, min((g + 1) * GROUP, n_shards)))
        avail = [s for s in group if s in have]
        if not avail or (complete_only and len(avail) < len(group)):
            continue
        name = fname(g)
        target = os.path.join(out, name)
        if os.path.exists(target) and set(avail) <= set(in_out):
            for s in avail:
                st = in_out[s][1]
                status.append(st[['pid', 'ok', 'reason', 'n_spectra']].assign(file=np.where(st.ok.to_numpy(), name, '')))
            continue
        tmp = target + '.part'
        w = pq.ParquetWriter(tmp, SCHEMA, compression='zstd')
        for s in avail:
            if s in npz:
                t, st = npz_table(npz[s], meta)
            else:
                d, st = packed[s]
                lo, hi = s * SIZE, s * SIZE + SIZE
                parts = []
                for f in sorted(set(st.file) - {''}):
                    path = os.path.join(d, f)
                    if path not in cache:
                        cache.clear()
                        cache[path] = pq.read_table(path)
                    full = cache[path]
                    p = full.column('pid').to_numpy()
                    parts.append(full.filter(pa.array((p >= lo) & (p < hi))))
                t = pa.concat_tables(parts).cast(SCHEMA) if parts else SCHEMA.empty_table()
                st = st[['pid', 'ok', 'reason', 'n_spectra']]
            w.write_table(t, row_group_size=max(1, t.num_rows))
            status.append(st.assign(file=np.where(st.ok.to_numpy(), name, '')))
        w.close()
        cache.clear()
        os.replace(tmp, target)
        written.append(name)
        log(f'{name}: {len(avail)}/{len(group)} shards ({time.time() - t0:.0f} s)')
    stt = pd.concat(status, ignore_index=True) if status else pd.DataFrame(columns=['pid', 'ok', 'reason', 'n_spectra', 'file'])
    res = pool.merge(stt, on='pid', how='left')
    res['ok'] = res['ok'].astype('boolean').fillna(False).astype(bool)
    res['n_spectra'] = res['n_spectra'].fillna(0).astype(int)
    res['reason'] = res['reason'].fillna('not simulated')
    res['file'] = res['file'].fillna('')
    res.to_parquet(os.path.join(out, 'structures.parquet.part'), index=False)
    os.replace(os.path.join(out, 'structures.parquet.part'), os.path.join(out, 'structures.parquet'))
    files = {}
    for f in sorted(glob.glob(os.path.join(out, 'glacier_atlas_*.parquet'))):
        n = os.path.basename(f)
        prev = (json.load(open(os.path.join(out, 'manifest.json'))).get('files', {}).get(n) if os.path.exists(os.path.join(out, 'manifest.json')) else None)
        files[n] = prev if prev and n not in written and prev.get('bytes') == os.path.getsize(f) else dict(
            spectra=pq.ParquetFile(f).metadata.num_rows, bytes=os.path.getsize(f), sha256=sha(f))
    done = sorted(have)
    man = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), structures=n_pool, structures_with_spectra=int(res.ok.sum()),
               structures_simulated=int((res.reason != 'not simulated').sum()), spectra=int(sum(v['spectra'] for v in files.values())),
               shards=len(done), shards_expected=n_shards, missing_shards=[s for s in range(n_shards) if s not in have],
               rejected_reasons=res.loc[~res.ok, 'reason'].value_counts().to_dict(), files=files, glacier=GLACIER, mist_order=MIST, **(extra or {}))
    json.dump(man, open(os.path.join(out, 'manifest.json.part'), 'w'), indent=1)
    os.replace(os.path.join(out, 'manifest.json.part'), os.path.join(out, 'manifest.json'))
    if readme:
        open(os.path.join(out, 'README.md'), 'w', encoding='utf8').write(readme)
    return man, written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True); ap.add_argument('--out', required=True); ap.add_argument('--source', action='append', default=[])
    ap.add_argument('--complete-only', action='store_true'); ap.add_argument('--readme', default='')
    a = ap.parse_args()
    man, written = pack(a.pool, a.out, a.source, a.complete_only, open(a.readme, encoding='utf8').read() if a.readme else None)
    print(json.dumps({k: v for k, v in man.items() if k != 'files'})[:2000])


if __name__ == '__main__':
    main()
