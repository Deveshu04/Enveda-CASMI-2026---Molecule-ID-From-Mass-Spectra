"""Provenance: original.

Builds the inputs of the ICEBERG spectra job from files already in this project (light, local).

    python src/casmi_research/isomers/atlas/build_inputs.py <out_dir>

structures.parquet : candidate-pool structures in the order they are simulated. Tier 0 = every pool structure within
                     10 ppm of a benchmark molecule (so the benchmarks are complete first); tier 1 = pool structures
                     without a reference spectrum, most natural-product-like first.
bench_np.json      : enveda-np-examples molecules (timsTOF, natural products; their structures are in public libraries,
                     so the simulator has probably seen them).
bench_enveda.json  : enveda-180 molecules (timsTOF, structures in no public library, so unseen by the simulator).
Only [M+H]+ spectra at 20, 40, 60 eV or their merge are used: the acquisition scheme of the competition test set.
"""
import json, sys, zlib
import numpy as np, pandas as pd, pyarrow.parquet as pq

OUT = sys.argv[1]
B = 'src/casmi_research/isomers/atlas/assets/'
POOL = B + 'pool/'
PPM, GRID = 10.0, {(20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)}
N_ENVEDA, MAX_SPECTRA = 200, 6

pm = pd.read_parquet(POOL + 'pool_meta.parquet')
assert pm.pid.is_unique and pm.key.is_unique
by_mass = pm.sort_values('mass', kind='stable')
mass, pid_sorted = by_mass.mass.to_numpy(), by_mass.pid.to_numpy()
key2pid, pid2mass = dict(zip(pm.key, pm.pid)), dict(zip(pm.pid, pm.mass))


def crc(s):
    return zlib.crc32(s.encode())


def window(m):
    lo, hi = np.searchsorted(mass, [m * (1 - PPM * 1e-6), m * (1 + PPM * 1e-6)])
    return sorted(int(p) for p in pid_sorted[lo:hi])


def molecules(df):
    out = []
    for key, g in df.groupby('key', sort=True):
        g = g.iloc[np.argsort([crc(f'{key}:{i}') for i in g.index], kind='stable')[:MAX_SPECTRA]]
        truth = int(key2pid[key])
        out.append(dict(mid=key, truth_pid=truth, window=window(pid2mass[truth]),
                        spectra=[dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                                      prec=float(r.precursor_mz), adduct='[M+H]+', ce=list(r.ce)) for r in g.itertuples()]))
    return out


def usable(df):
    df = df[(df.adduct == '[M+H]+') & (df.ionization_mode == 'positive')].copy()
    df['ce'] = df.collision_energy_ev.map(lambda v: tuple(float(x) for x in v) if v is not None else ())
    return df[df.ce.isin(GRID)]


cols = ['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']
sp = usable(pd.read_parquet(B + 'np/raw_np_spectra.parquet', columns=cols))
sp['key'] = sp.inchikey14.map(dict(json.load(open(B + 'np/panel_source_aliases.json'))['mapping']))
sp = sp[sp.key.isin(key2pid)]
bench_np = molecules(sp)

ts = pd.read_parquet(POOL + 'train_structs.parquet', columns=['inchikey14', 'key', 'libmask'])
train = pq.ParquetFile('data/train.parquet')
lib_col = train.schema_arrow.names.index('ingest_lib')


def pure_enveda(g):
    s = train.metadata.row_group(g).column(lib_col).statistics
    return s is not None and s.min == s.max == 'enveda-180'


rg = next(g for g in range(train.metadata.num_row_groups) if pure_enveda(g))
en = usable(train.read_row_group(rg, columns=cols).to_pandas())
only = int(ts[ts.inchikey14.isin(set(en.inchikey14))].libmask.mode().iloc[0])
assert only & (only - 1) == 0, only          # one library bit: structures seen nowhere but enveda-180
ts = ts[ts.libmask == only]
en['key'] = en.inchikey14.map(dict(zip(ts.inchikey14, ts.key)))
en = en[en.key.isin(key2pid)]
keep = sorted(en.key.unique(), key=crc)[:N_ENVEDA]
bench_en = molecules(en[en.key.isin(keep)])

tier0 = list(dict.fromkeys(p for b in (bench_np, bench_en) for m in b for p in m['window']))
rest = pm[(pm.src != 1) & pm.mass.between(100, 1200) & ~pm.pid.isin(set(tier0))]
rest = rest.sort_values(['np_likeness', 'pid'], ascending=[False, True], na_position='last', kind='stable')
st = pd.concat([pm.set_index('pid').loc[tier0].reset_index().assign(tier=0), rest.assign(tier=1)], ignore_index=True)
st = st.assign(order=np.arange(len(st), dtype=np.int32))[['order', 'pid', 'key', 'smiles', 'formula', 'mass', 'n_heavy', 'src', 'tier']]
st = st.astype({'pid': np.int32, 'tier': np.int8})
st.to_parquet(f'{OUT}/structures.parquet', index=False)
for name, b, note in (('bench_np', bench_np, 'enveda-np-examples: natural products, structures in public libraries'),
                      ('bench_enveda', bench_en, f'enveda-180 row group {rg}: structures in no public library')):
    json.dump(dict(name=name, note=note, ppm=PPM, molecules=b), open(f'{OUT}/{name}.json', 'w'))
    print(name, len(b), 'molecules', sum(len(m['spectra']) for m in b), 'spectra, window median',
          int(np.median([len(m['window']) for m in b])), 'max', max(len(m['window']) for m in b))
print('structures', len(st), 'tier 0', int((st.tier == 0).sum()), 'tier 1', int((st.tier == 1).sum()), 'enveda-only libmask', only)
