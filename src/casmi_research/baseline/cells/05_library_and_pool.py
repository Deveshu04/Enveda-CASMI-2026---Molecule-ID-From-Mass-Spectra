# Provenance: original.
# %% [markdown]
# ## Training library
#
# Spectra are kept only for the ten adducts that occur in the test set and whose precursor error
# is consistent with the label. Held-out validation molecules (below) are removed from the library
# before consensus spectra are built, exactly as unseen test molecules are absent from `train`.
# %%
def load_train():
    pf = pq.ParquetFile(TRAIN)
    cols = ['inchikey14', 'normalized_smiles', 'molecular_formula', 'adduct', 'precursor_mz',
            'ingest_lib', 'precursor_error_ppm', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
    t = pf.read_row_groups([9, 10, 11, 17, 19, 20], columns=cols) if DEV else pf.read(columns=cols)
    mzc = t.column('ms2_mzs').combine_chunks()
    itc = t.column('ms2_normalized_intensities').combine_chunks()
    off = mzc.offsets.to_numpy().astype(np.int64)
    mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ce, nce = mean_energy(t.column('collision_energy_ev'))
    meta = t.drop_columns(['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']).to_pandas()
    meta['ce'], meta['nce'] = ce, nce
    del t, mzc, itc
    meta['ad'] = meta.adduct.map(A2I).fillna(-1).astype(np.int8)
    meta['nm'] = np.where(meta.ad >= 0, neutral_mass(meta.precursor_mz.values, meta.ad.clip(lower=0).values), np.nan)
    meta['prec'] = meta.precursor_mz.astype(np.float64)
    return meta, off, mz, it

meta, OFF, PMZ, PIT = load_train()
log(f'train rows {len(meta):,}, peaks {len(PMZ):,}, structures {meta.inchikey14.nunique():,}')
meta['ok'] = (meta.ad >= 0) & np.isfinite(meta.nm) & (meta.precursor_error_ppm.abs().fillna(0) < 20)

# %% [markdown]
# ## Candidate pool: train structures ∪ COCONUT
# %%
def build_pool():
    tr = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles', 'molecular_formula']]
    tr = tr.rename(columns={'normalized_smiles': 'smiles'})
    tr['mass'] = tr.molecular_formula.map(formula_mass)
    tr['inchi'] = ''
    co = pd.read_csv(find('COCONUT4MetFrag_april.csv'), usecols=['molecular_formula', 'inchi', 'inchikey'])
    co = co.dropna()
    co['inchikey14'] = co.inchikey.str[:14]
    co = co.drop_duplicates('inchikey14')
    co['mass'] = co.molecular_formula.map(formula_mass)
    co['smiles'] = ''
    tr['coco'] = tr.inchikey14.isin(set(co.inchikey14))
    co = co[~co.inchikey14.isin(set(tr.inchikey14))]
    co['coco'] = True
    pool = pd.concat([tr, co[tr.columns]], ignore_index=True)
    pool = pool[np.isfinite(pool.mass) & (pool.mass > 50)].sort_values('mass').reset_index(drop=True)
    return pool

POOL = build_pool()
POOL_MASS = POOL.mass.values
K2I = {k: i for i, k in enumerate(POOL.inchikey14.values)}
log(f'pool {len(POOL):,} structures ({POOL.coco.sum():,} in COCONUT)')

# %% [markdown]
# ## Held-out simulation of the test setting
#
# Test molecules fall into three classes: spectra in a public library, known structure without
# spectra, novel structure. We sample natural-product-like train structures and hide either the
# spectra of a single source library (the structure usually stays in the library through other
# sources → class 1) or every spectrum of the structure (class 2). The structure itself always
# stays in the candidate pool, where PubChem supplies decoys with the same (no spectra, not COCONUT)
# profile as a hidden structure.
# %%
import zlib
def in_val_fold(k): return zlib.crc32(k.encode()) % 40 == 0     # same rule as the network's training split

NP_LIBS = ['riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'masaryk']

def make_holdout(meta, n_val, p_all=0.45, seed=0):
    rng = np.random.default_rng(seed)
    m = meta[meta.ok & meta.ingest_lib.isin(NP_LIBS + ['enveda-np-examples'])]
    libs = m.groupby('inchikey14').ingest_lib.agg(lambda s: sorted(set(s)))
    np_keys = libs.index[libs.map(lambda l: 'enveda-np-examples' in l)]
    other = pd.Index([k for k in libs.index.difference(np_keys) if in_val_fold(k)])
    other = rng.choice(other, size=min(n_val, len(other)), replace=False)
    rows, mode = [], {}
    by_key = meta.groupby('inchikey14').indices
    for k in np_keys:
        idx = by_key[k]; sel = idx[(meta.ingest_lib.values[idx] == 'enveda-np-examples') & meta.ok.values[idx]]
        rows.append(sel); mode[k] = 'lib'
    for k in other:
        idx = by_key[k]
        if rng.random() < p_all:
            sel = idx; mode[k] = 'all'
        else:
            lib = rng.choice(libs[k])
            sel = idx[meta.ingest_lib.values[idx] == lib]; mode[k] = 'lib'
        rows.append(sel[meta.ok.values[sel]])
    hold = np.concatenate(rows)
    hold_mode = pd.Series(mode)
    return hold, hold_mode

n_val = 250 if DEV else 4000
HOLD_ROWS, HOLD_MODE = make_holdout(meta, n_val)
held = np.zeros(len(meta), bool); held[HOLD_ROWS] = True
VAL_KEYS = set(HOLD_MODE.index)
# rows of fully hidden structures leave the library even if they come from other sources
all_keys = set(HOLD_MODE.index[HOLD_MODE == 'all'])
hidden = meta.inchikey14.isin(all_keys).values
lib_mask = meta.ok.values & ~held & ~hidden
log(f'val molecules {len(VAL_KEYS):,} ({len(all_keys):,} fully hidden), query rows {held.sum():,}, library rows {lib_mask.sum():,}')

# %% [markdown]
# ## Consensus spectra per (structure, adduct)
# %%
class Units:
    """Consensus spectra for groups of rows, with neutral masses, addressable per adduct."""
    def __init__(self, keys, adducts, nm, rows_off, rows_order, src, MAXSPEC=24):
        self.key, self.ad, self.nm = keys, adducts, nm
        self.M, self.V, self.N = build_units(rows_off, rows_order, *src, MAXSPEC)
        self.by_ad = {}
        for a in np.unique(adducts):
            idx = np.where(adducts == a)[0]
            o = idx[np.argsort(nm[idx])]
            self.by_ad[a] = (o, nm[o])

def group_units(df_idx, keys, adducts):
    g = pd.DataFrame({'row': df_idx, 'k': keys, 'a': adducts})
    g['u'] = g.groupby(['k', 'a'], sort=False).ngroup()
    g = g.sort_values('u', kind='stable')
    cnt = np.bincount(g.u.values)
    uoff = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    first = g.drop_duplicates('u')
    return uoff, g.row.values.astype(np.int64), first.k.values, first.a.values.astype(np.int64)

PREC = meta.prec.values
ridx = np.where(lib_mask)[0]
uoff, order, ukeys, uad = group_units(ridx, meta.inchikey14.values[ridx], meta.ad.values[ridx])
unm = np.array([meta.nm.values[order[uoff[u]:uoff[u + 1]]].mean() for u in range(len(ukeys))])
LIB = Units(ukeys, uad, unm, uoff, order, (OFF, PMZ, PIT, PREC))
LIB_KEYS = set(ukeys)
VAL_KEEP = VAL_KEYS
log(f'library units {len(ukeys):,} over {len(LIB_KEYS):,} structures')

