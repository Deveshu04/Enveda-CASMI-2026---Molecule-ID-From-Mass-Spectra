"""Provenance: original.

Training data for the mixed ICEBERG intensity fine-tune (ftm): the timsTOF part of casmi26-ft-data plus a natural-product replay part.

    python src/casmi_research/isomers/simulator_finetune/ftm_data.py push     # local: writes runs/kernels/nb_ftm_data/ (this file plus payload)
    python run.py                                               # Kaggle CPU kernel, competition and casmi26-ft-data attached

part 'env': every row of casmi26-ft-data (enveda-180 timsTOF [M+H]+, 20/40/60 eV, instrument token QTOF), its split kept, except
training rows of structures that are validation structures of the replay part (none of them is also an env validation structure).
part 'np': train.parquet rows of every library except enveda-180 and enveda-np-examples, positive, [M+H]+, structure in the training
library and in COCONUT (candidate-pool src == 3), instrument family timsTOF, Orbitrap/FT or TOF (ice_runner.instr_family 0-2; ion
traps, triple quadrupoles and unknown instruments left out), one collision energy. Instrument token and energy as ice_runner conditions
a query spectrum: 'Orbitrap' if instr_family == 1 else 'QTOF'; NCE units -> mean of the numbers in collision_energy_orig, else
mean(collision_energy_ev); bucket round(ce / 5) * 5, at least 5; kept when <= 150. |precursor_error_ppm| <= 20 (or missing), precursor
< 1450. At most 3 spectra per (structure, energy, token) unit (random, seed 0). Excluded as in casmi26-ft-data: the atlas benchmark
tier (benchmark molecules and every pool structure in their 10 ppm windows), enveda-np-examples, and the src/casmi_research/encoders/mist/mist_data.py hold-out
superset. Split by structure: val when crc32(key + '|ftval') % 16 == 0 (the env rule is % 64, a subset of it).
"""
import base64, glob, gzip, json, os, re, sys, time, zlib
import numpy as np

TOP, NP_VAL, CAP, CE_MAX, PPM, MZ_MAX = 50, 16, 3, 150.0, 20.0, 1450.0
PAYLOAD = None


def instr_family(s):
    """= ice_runner.instr_family."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 5
    t = str(s).lower()
    if 'timstof' in t: return 0
    if 'orbitrap' in t or 'qft' in t or 'ftms' in t or 'hybrid ft' in t or 'itft' in t or 'exactive' in t or 'ft-icr' in t or 'fticr' in t: return 1
    if 'tof' in t: return 2
    if 'trap' in t or 'qit' in t or 'lit' in t: return 3
    if 'qq' in t or 'quattro' in t or 'triple' in t: return 4
    return 5


def run_ce(units, orig, ev):
    """ice_runner.spectrum_ce + ce_bucket for a single-energy spectrum; NaN when it has none or several energies."""
    if units == 'NCE':
        v = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(orig))]
    else:
        v = [] if ev is None else list(ev)
    if len(v) != 1 or not np.isfinite(v[0]):
        return np.nan
    return max(5.0, float(np.round(v[0] / 5.0) * 5.0))


def push():
    import pandas as pd
    st = pd.read_parquet('src/casmi_research/isomers/atlas/assets/inputs/structures.parquet', columns=['key', 'tier'])
    keys = sorted(set(st.key[st.tier == 0]))
    for f in ('bench_np', 'bench_enveda'):
        keys += [m['mid'] for m in json.load(open(f'src/casmi_research/isomers/atlas/assets/inputs/{f}.json'))['molecules']]
    pm = pd.read_parquet('src/casmi_research/isomers/atlas/assets/pool/pool_meta.parquet', columns=['key', 'src'])
    payload = dict(mist=open('src/casmi_research/encoders/mist/mist_data.py').read(), exclude=sorted(set(keys)), coconut=sorted(pm.key[pm.src == 3]))
    blob = base64.b64encode(gzip.compress(json.dumps(payload).encode())).decode()
    src = open(__file__).read().replace('PAYLOAD = None', f'PAYLOAD = {blob!r}', 1)
    kdir = 'runs/kernels/nb_ftm_data'
    os.makedirs(kdir, exist_ok=True)
    open(os.path.join(kdir, 'run.py'), 'w', encoding='utf8').write(src)
    json.dump({'id': 'your-username/casmi26-ftm-data-build', 'title': 'casmi26-ftm-data-build', 'code_file': 'run.py', 'language': 'python',
               'kernel_type': 'script', 'is_private': True, 'enable_gpu': False, 'enable_internet': False, 'dataset_sources': ['your-username/casmi26-ft-data'],
               'competition_sources': ['enveda-CASMI26-molecule-id-mass-spectra'], 'kernel_sources': [], 'model_sources': []},
              open(os.path.join(kdir, 'kernel-metadata.json'), 'w'), indent=2)
    print(kdir, len(payload['exclude']), 'excluded keys', len(payload['coconut']), 'COCONUT training structures')


def held_out(libs, key, mist):
    """Superset of mist_data.assign_groups(...) != 'train' (as src/casmi_research/isomers/simulator_finetune/ft_data.py)."""
    if 'enveda-np-examples' in libs:
        return True
    return any(lib in libs and zlib.crc32(key.encode()) % mod == 0 for lib, mod in mist['HOLDOUT'])


def peaks(mz, it, prec):
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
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
    """As src/ft_data.write_npz, plus part, instr and lib."""
    off = np.concatenate([[0], np.cumsum(df.mz.map(len).to_numpy())]).astype(np.int64)
    S = lambda c: df[c].to_numpy().astype('S')
    np.savez_compressed(path, sid=df.sid.to_numpy(np.int32), key=S('key'), smiles=S('smiles'), formula=S('formula'), ce=df.ce.to_numpy(np.float32),
                        prec=df.prec.to_numpy(np.float64), split=S('split'), prio=df.prio.to_numpy(np.int32), part=S('part'), instr=S('instr'), lib=S('lib'),
                        off=off, mz=np.concatenate(df.mz.tolist()).astype(np.float32), it=np.concatenate(df.it.tolist()).astype(np.float32))


def build(out=os.environ.get('FTM_OUT', '/kaggle/working/ftm_data'), inp=os.environ.get('FTM_INPUT', '/kaggle/input')):
    import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
    t0 = time.time()
    p = json.loads(gzip.decompress(base64.b64decode(PAYLOAD)))
    mist = {}
    exec(compile(p['mist'], 'mist_data.py', 'exec'), mist)
    exclude, coconut = set(p['exclude']), set(p['coconut'])
    os.makedirs(out, exist_ok=True)
    z = np.load(sorted(glob.glob(f'{inp}/**/casmi26-ft-data/**/spectra.npz', recursive=True) + glob.glob(f'{inp}/**/spectra.npz', recursive=True), key=len)[0])
    env = pd.DataFrame({c: z[c] for c in ('ce', 'prec', 'prio')})
    for c in ('key', 'smiles', 'formula', 'split'):
        env[c] = [v.decode() for v in z[c]]
    o, mz, it = z['off'], z['mz'], z['it']
    env['mz'] = [mz[o[i]:o[i + 1]] for i in range(len(env))]
    env['it'] = [it[o[i]:o[i + 1]] for i in range(len(env))]
    env = env.assign(part='env', instr='QTOF', lib='enveda-180')
    print(f'env part: {len(env)} spectra, {env.key.nunique()} structures, {time.time() - t0:.0f}s', flush=True)
    path = sorted(glob.glob(f'{inp}/**/train.parquet', recursive=True))[0]
    pf = pq.ParquetFile(path)
    libs_of = {}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=['ingest_lib', 'inchikey14']).to_pandas()
        for k, lib in set(zip(t.inchikey14, t.ingest_lib)):
            libs_of.setdefault(k, set()).add(lib)
    filt = ['ingest_lib', 'instrument_type', 'ionization_mode', 'adduct', 'inchikey14', 'collision_energy_orig', 'collision_energy_orig_units',
            'collision_energy_ev', 'precursor_error_ppm', 'precursor_mz']
    heavy = ['normalized_smiles', 'molecular_formula', 'ms2_mzs', 'ms2_normalized_intensities']
    rows = []
    drop = dict(pos_mh_coconut=0, tier0_or_bench=0, held_out=0, instrument_family=0, energy=0, precursor=0, no_peaks=0)
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=filt).to_pandas()
        base = ~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']) & (t.ionization_mode == 'positive') & (t.adduct == '[M+H]+') & t.inchikey14.isin(coconut)
        idx = np.flatnonzero(base.to_numpy())
        drop['pos_mh_coconut'] += len(idx)
        if not len(idx):
            continue
        h = pf.read_row_group(i, columns=heavy).to_pandas().iloc[idx]
        for j, r in enumerate(t.iloc[idx].itertuples(index=False)):
            k = r.inchikey14
            if k in exclude:
                drop['tier0_or_bench'] += 1; continue
            if held_out(libs_of[k], k, mist):
                drop['held_out'] += 1; continue
            fam = instr_family(r.instrument_type)
            if fam > 2:
                drop['instrument_family'] += 1; continue
            ce = run_ce(r.collision_energy_orig_units, r.collision_energy_orig, r.collision_energy_ev)
            if not (ce <= CE_MAX):
                drop['energy'] += 1; continue
            prec = float(r.precursor_mz)
            if abs(r.precursor_error_ppm) > PPM or not prec < MZ_MAX:
                drop['precursor'] += 1; continue
            x = h.iloc[j]
            pk = peaks(x.ms2_mzs, x.ms2_normalized_intensities, prec)
            if pk is None:
                drop['no_peaks'] += 1; continue
            rows.append((k, x.normalized_smiles, x.molecular_formula, ce, prec, pk[0], pk[1], 'Orbitrap' if fam == 1 else 'QTOF', r.ingest_lib))
        print(f'row group {i + 1}/{pf.num_row_groups}: {len(rows)} replay spectra, {time.time() - t0:.0f}s', flush=True)
    rp = pd.DataFrame(rows, columns=['key', 'smiles', 'formula', 'ce', 'prec', 'mz', 'it', 'instr', 'lib'])
    n_before_cap = len(rp)
    rp = rp.sample(frac=1.0, random_state=0).groupby(['key', 'ce', 'instr'], sort=False).head(CAP).reset_index(drop=True)
    rp['smiles'] = rp.key.map(rp.groupby('key').smiles.first())
    rp['part'] = 'np'
    rp['split'] = ['val' if zlib.crc32((k + '|ftval').encode()) % NP_VAL == 0 else 'train' for k in rp.key]
    keys = np.array(sorted(rp.key.unique()))
    rp['prio'] = rp.key.map(dict(zip(keys[np.random.default_rng(1).permutation(len(keys))], range(len(keys))))).astype(np.int32)
    np_val = set(rp.key[rp.split == 'val'])
    env_drop = int(((env.split == 'train') & env.key.isin(np_val)).sum())
    env = env[~((env.split == 'train') & env.key.isin(np_val))]
    df = pd.concat([env, rp], ignore_index=True).sort_values(['part', 'prio', 'ce', 'instr'], kind='stable').reset_index(drop=True)
    df.insert(0, 'sid', np.arange(len(df), dtype=np.int32))
    df = df[['sid', 'key', 'smiles', 'formula', 'ce', 'prec', 'split', 'prio', 'part', 'instr', 'lib', 'mz', 'it']]
    off = pa.array(np.concatenate([[0], np.cumsum(df.mz.map(len).to_numpy())]).astype(np.int32))
    lists = {c: pa.ListArray.from_arrays(off, pa.array(np.concatenate(df[c].tolist()).astype(np.float32))) for c in ('mz', 'it')}
    pq.write_table(pa.table({c: lists[c] if c in lists else pa.array(df[c].values) for c in df.columns}), os.path.join(out, 'spectra.parquet'), compression='zstd')
    write_npz(df, os.path.join(out, 'spectra.npz'))
    g = lambda d: dict(spectra=len(d), structures=int(d.key.nunique()), dag_units=int(d.groupby(['key', 'ce', 'instr']).ngroups))
    stats = dict(drops_np=drop, np_before_unit_cap=n_before_cap, env_train_rows_dropped_for_np_val=env_drop, total=g(df))
    for part in ('env', 'np'):
        d = df[df.part == part]
        stats[part] = dict(g(d), by_split={s: g(d[d.split == s]) for s in ('train', 'val')},
                           by_instr={s: g(d[d.instr == s]) for s in sorted(d.instr.unique())}, by_lib=d.lib.value_counts().to_dict(),
                           by_ce=d.ce.value_counts().sort_index().astype(int).rename(lambda c: str(int(c))).to_dict(),
                           peaks_per_spectrum=round(float(d.it.map(len).mean()), 1))
    stats['val_structures_shared'] = len(set(df.key[(df.part == 'env') & (df.split == 'val')]) & np_val)
    stats['train_val_overlap'] = len(set(df.key[df.split == 'train']) & set(df.key[df.split == 'val']))
    stats['seconds'] = round(time.time() - t0)
    json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
    readme = f"""# casmi26-ft-mix-data

Training data for fine-tuning the ICEBERG intensity model (ms-pred IntenGNN) on timsTOF spectra while replaying natural-product
spectra of public libraries. Built from the competition's train.parquet and your-username/casmi26-ft-data by src/casmi_research/isomers/simulator_finetune/ftm_data.py
(Kaggle kernel your-username/casmi26-ftm-data-build).

spectra.npz (spectra.parquet: the same with pyarrow): the columns of casmi26-ft-data (sid, key = inchikey14, smiles, formula, ce,
prec, split, prio, mz, it; npz: ASCII byte strings, peaks flat with row offsets off[i]:off[i + 1]) plus
- part: 'env' (timsTOF) or 'np' (replay)
- instr: the ICEBERG instrument token the simulator gives such a spectrum at run time ('QTOF' or 'Orbitrap')
- lib: ingest_lib
Rows sorted by (part, prio, ce, instr); ce is the 5 eV bucket the simulator uses.

{__doc__}
Peaks of the np part: intensity > 0, m/z <= precursor + 1, scaled to the base peak, the {TOP} most intense, m/z ascending (m/z as
stored in train.parquet; the env part keeps casmi26-ft-data's electron-mass shift, below the 0.1 Da bins of the training target).
Multi-energy spectra are left out (ICEBERG predicts one energy; at run time ice_runner gives a stepped spectrum the mean energy),
which removes most GNPS rows: they carry no energy.
NP criterion: COCONUT membership (candidate-pool pool_meta.parquet src == 3: training-library structures that are also in the
pool's COCONUT part), {len(coconut)} structures; known natural products, rather than a model score of NP-likeness.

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
    else:
        build()
