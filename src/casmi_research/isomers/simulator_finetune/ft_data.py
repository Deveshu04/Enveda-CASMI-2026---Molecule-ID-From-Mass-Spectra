"""Provenance: original.

Training data for the ICEBERG intensity fine-tune: timsTOF [M+H]+ spectra at one collision energy (20, 40 or 60 eV).

    python src/casmi_research/isomers/simulator_finetune/ft_data.py push     # local: writes runs/kernels/nb_ft_data/ (this file plus payload) and pushes it
    python run.py                                              # on a Kaggle CPU kernel with the competition attached

Rows: ingest_lib enveda-180, instrument timsTOF, positive, adduct [M+H]+, collision_energy_orig '20', '40' or '60'. Excluded: every
structure (inchikey14) of the atlas benchmark tier (tier 0 of structures.parquet: the 308 benchmark molecules and every pool structure
in their 10 ppm windows), every structure of enveda-np-examples, and every structure the hold-out rule of src/casmi_research/encoders/mist/mist_data.py could hold
out (crc32 rule of any hold-out library it appears in, ignoring the public-library exemption, so a superset of the MIST hold-outs).
Peaks: m/z and precursor minus the electron mass, intensity > 0, m/z <= precursor + 1, scaled to the base peak, the 100 most
intense kept, m/z ascending. Split by structure: val when crc32(key + '|ftval') % 64 == 0. prio: random rank of the structure.
"""
import base64, glob, gzip, json, os, sys, time, zlib
import numpy as np

E_MASS = 0.000548
CES = ('20', '40', '60')
TOP = 50
PAYLOAD = None


def push():
    import pandas as pd
    st = pd.read_parquet('src/casmi_research/isomers/atlas/assets/inputs/structures.parquet', columns=['key', 'tier'])
    keys = sorted(set(st.key[st.tier == 0]))
    for f in ('bench_np', 'bench_enveda'):
        keys += [m['mid'] for m in json.load(open(f'src/casmi_research/isomers/atlas/assets/inputs/{f}.json'))['molecules']]
    payload = dict(mist=open('src/casmi_research/encoders/mist/mist_data.py').read(), exclude=sorted(set(keys)))
    blob = base64.b64encode(gzip.compress(json.dumps(payload).encode())).decode()
    src = open(__file__).read().replace('PAYLOAD = None', f'PAYLOAD = {blob!r}', 1)
    kdir = 'runs/kernels/nb_ft_data'
    os.makedirs(kdir, exist_ok=True)
    open(os.path.join(kdir, 'run.py'), 'w', encoding='utf8').write(src)
    json.dump({'id': 'your-username/casmi26-ft-data-build', 'title': 'casmi26-ft-data-build', 'code_file': 'run.py', 'language': 'python',
               'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': [],
               'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'], 'kernel_sources': [], 'model_sources': []},
              open(os.path.join(kdir, 'kernel-metadata.json'), 'w'), indent=2)
    print(kdir, len(payload['exclude']), 'excluded keys')


def held_out(libs, key, mist):
    """Superset of mist_data.assign_groups(...) != 'train'."""
    if 'enveda-np-examples' in libs:
        return True
    return any(lib in libs and zlib.crc32(key.encode()) % mod == 0 for lib, mod in mist['HOLDOUT'])


def peaks(mz, it, prec):
    mz = np.asarray(mz, np.float64) - E_MASS
    it = np.asarray(it, np.float64)
    keep = (it > 0) & (mz <= prec + 1.0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return None
    it = it / it.max()
    if len(mz) > TOP:
        o = np.argpartition(it, -TOP)[-TOP:]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), it[o].astype(np.float32)


def write_npz(df, path):
    """spectra.parquet without pyarrow: ASCII byte-string columns, peaks flat with row offsets (off[i]:off[i + 1])."""
    off = np.concatenate([[0], np.cumsum(df.mz.map(len).to_numpy())]).astype(np.int64)
    np.savez_compressed(path, sid=df.sid.to_numpy(np.int32), key=df.key.to_numpy().astype('S'), smiles=df.smiles.to_numpy().astype('S'),
                        formula=df.formula.to_numpy().astype('S'), ce=df.ce.to_numpy(np.float32), prec=df.prec.to_numpy(np.float64),
                        split=df.split.to_numpy().astype('S'), prio=df.prio.to_numpy(np.int32), off=off,
                        mz=np.concatenate(df.mz.tolist()).astype(np.float32), it=np.concatenate(df.it.tolist()).astype(np.float32))


def build(out='/kaggle/working/ft_data'):
    import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
    t0 = time.time()
    p = json.loads(gzip.decompress(base64.b64decode(PAYLOAD)))
    mist = {}
    exec(compile(p['mist'], 'mist_data.py', 'exec'), mist)
    exclude = set(p['exclude'])
    path = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True))[0]
    pf = pq.ParquetFile(path)
    os.makedirs(out, exist_ok=True)
    libs_of = {}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=['ingest_lib', 'inchikey14']).to_pandas()
        for k, lib in set(zip(t.inchikey14, t.ingest_lib)):
            libs_of.setdefault(k, set()).add(lib)
    print(f'libraries of {len(libs_of)} structures, {time.time() - t0:.0f}s', flush=True)
    filt = ['ingest_lib', 'instrument_type', 'ionization_mode', 'adduct', 'collision_energy_orig', 'inchikey14']
    heavy = ['normalized_smiles', 'molecular_formula', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    rows, stats, merged_keys, single_keys = [], dict(rows_pos_mh_by_ce={}), set(), set()
    drop = dict(tier0_or_bench=0, held_out=0, no_peaks=0)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=filt).to_pandas()
        base = (t.ingest_lib == 'enveda-180') & (t.instrument_type == 'timsTOF') & (t.ionization_mode == 'positive') & (t.adduct == '[M+H]+')
        for ce, n in t.collision_energy_orig[base].value_counts().items():
            stats['rows_pos_mh_by_ce'][ce] = stats['rows_pos_mh_by_ce'].get(ce, 0) + int(n)
        merged_keys |= set(t.inchikey14[base & (t.collision_energy_orig == '20,40,60')])
        sel = base & t.collision_energy_orig.isin(CES)
        single_keys |= set(t.inchikey14[sel])
        idx = np.flatnonzero(sel.to_numpy())
        if not len(idx):
            continue
        h = pf.read_row_group(i, columns=heavy).to_pandas().iloc[idx]
        for j, (k, ce) in enumerate(zip(t.inchikey14.values[idx], t.collision_energy_orig.values[idx])):
            if k in exclude:
                drop['tier0_or_bench'] += 1; continue
            if held_out(libs_of[k], k, mist):
                drop['held_out'] += 1; continue
            r = h.iloc[j]
            prec = float(r.precursor_mz) - E_MASS
            pk = peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec)
            if pk is None:
                drop['no_peaks'] += 1; continue
            rows.append((k, r.normalized_smiles, r.molecular_formula, float(ce), prec, pk[0], pk[1]))
        print(f'row group {i + 1}/{pf.num_row_groups}: {len(rows)} spectra kept, {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows, columns=['key', 'smiles', 'formula', 'ce', 'prec', 'mz', 'it'])
    first = df.groupby('key').smiles.first()
    df['smiles'] = df.key.map(first)
    keys = np.array(sorted(df.key.unique()))
    prio = dict(zip(keys[np.random.default_rng(0).permutation(len(keys))], range(len(keys))))
    df['split'] = ['val' if zlib.crc32((k + '|ftval').encode()) % 64 == 0 else 'train' for k in df.key]
    df['prio'] = df.key.map(prio).astype(np.int32)
    df = df.sort_values(['prio', 'ce']).reset_index(drop=True)
    df.insert(0, 'sid', np.arange(len(df), dtype=np.int32))
    off = pa.array(np.concatenate([[0], np.cumsum(df.mz.map(len).to_numpy())]).astype(np.int32))
    lists = {c: pa.ListArray.from_arrays(off, pa.array(np.concatenate(df[c].tolist()).astype(np.float32))) for c in ('mz', 'it')}
    tab = pa.table({c: lists[c] if c in lists else pa.array(df[c].values) for c in df.columns})
    pq.write_table(tab, os.path.join(out, 'spectra.parquet'), compression='zstd')
    write_npz(df, os.path.join(out, 'spectra.npz'))
    n_pk = df.it.map(len).to_numpy()
    stats.update(drop, spectra=len(df), structures=int(df.key.nunique()), dag_units=int(df.groupby(['key', 'ce']).ngroups),
                 by_split_spectra=df.split.value_counts().to_dict(), by_split_structures=df.groupby('split').key.nunique().to_dict(),
                 by_ce_spectra={str(int(c)): int(n) for c, n in df.ce.value_counts().items()},
                 structures_with_merged_spectrum=len(merged_keys), merged_only_structures=len(merged_keys - single_keys),
                 peaks_per_spectrum=dict(mean=round(float(n_pk.mean()), 1), median=float(np.median(n_pk)), p10=float(np.percentile(n_pk, 10))),
                 excluded_keys_listed=len(exclude), seconds=round(time.time() - t0))
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
    readme = f"""# casmi26-ft-data

Training data for fine-tuning the ICEBERG intensity model (ms-pred IntenGNN) on timsTOF spectra. Built from the competition's
train.parquet by src/casmi_research/isomers/simulator_finetune/ft_data.py (Kaggle kernel your-username/casmi26-ft-data-build).

spectra.parquet, one row per measured spectrum, sorted by (prio, ce) (spectra.npz: the same, readable without pyarrow:
ASCII byte-string columns, peaks flat with row offsets off[i]:off[i + 1]):
- sid: row id; key: inchikey14; smiles: normalized_smiles (one per key); formula; ce: collision energy in eV (20, 40 or 60)
- prec: precursor m/z minus the electron mass ({E_MASS} Da; the hidden test's m/z are electron-mass corrected, enveda-180 rows are not)
- mz, it: peaks with m/z minus the electron mass, intensity > 0, m/z <= prec + 1, intensities scaled to the base peak, the {TOP}
  most intense kept, m/z ascending
- split: 'val' when crc32(key + '|ftval') % 64 == 0, else 'train' (by structure)
- prio: random rank of the structure (seed 0): a prefix of the prio order is a random subset of structures

Rows: ingest_lib enveda-180, instrument_type timsTOF, positive mode, adduct [M+H]+, collision_energy_orig exactly '20', '40' or '60'.
Merged '20,40,60' spectra are not used: ICEBERG predicts one energy at a time and our merged prediction is the sum of the
three max-scaled predictions, which is not how a stepped-energy acquisition sums ion currents; the same structures have
single-energy spectra ({stats['merged_only_structures']} of {stats['structures_with_merged_spectrum']} structures with a merged spectrum have none).
Excluded structures: the atlas benchmark tier (308 benchmark molecules and all pool structures in their 10 ppm windows,
{len(exclude)} keys), enveda-np-examples, and every structure the hold-out rule of src/casmi_research/encoders/mist/mist_data.py could hold out (crc32 rule
of any hold-out library the structure appears in, ignoring the public-library exemption: a superset of the MIST hold-outs).

stats.json:
```
{json.dumps(stats, indent=1)}
```
"""
    open(os.path.join(out, 'README.md'), 'w').write(readme)
    print(readme, flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['push']:
        push()
    elif sys.argv[1:2] == ['npz']:
        import pandas as pd
        write_npz(pd.read_parquet(sys.argv[2]), sys.argv[3])
    else:
        build()
