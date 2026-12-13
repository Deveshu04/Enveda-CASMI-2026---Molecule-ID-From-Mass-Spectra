# Provenance: original.
# %% [markdown]
# ## Test molecules
# %%
def load_test():
    t = pq.read_table(TEST, columns=['molecule_id', 'adduct', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'])
    mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
    off = mzc.offsets.to_numpy().astype(np.int64)
    mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    df = t.select(['molecule_id', 'adduct', 'precursor_mz']).to_pandas()
    df['ce'], df['nce'] = mean_energy(t.column('collision_energy_ev'))
    df['ad'] = df.adduct.map(A2I).fillna(-1).astype(int)
    df['prec'] = df.precursor_mz.astype(np.float64)
    df['nm'] = np.where(df.ad >= 0, neutral_mass(df.prec.values, df.ad.clip(lower=0).values), np.nan)
    return df, (off, mz, it, df.prec.values)

TDF, TSRC = load_test()
tr_ = np.where(TDF.ad.values >= 0)[0]
TQ, TMOL = query_units(tr_, TDF.molecule_id.values[tr_], TDF.ad.values[tr_], TSRC, TDF.nm.values)
log(f'test: {TDF.molecule_id.nunique()} molecules, {len(TQ.key)} query units')
TLOGITS = None
if NETS:
    TLOGITS = molecule_outputs(tr_, TDF.molecule_id.values[tr_], TSRC, TDF.ce.values, TDF.nce.values, TDF.adduct.values)
TEST_OFFSET = 1.3          # mean precursor error of the timsTOF libraries (enveda-180, enveda-np-examples)
TEST_TAB = run_queries(TQ, TMOL, TEST_OFFSET, logits=TLOGITS, every=100)
TEST_TAB.to_parquet('test_table.parquet')

# %%
from rdkit.Chem.MolStandardize import rdMolStandardize
_TAUT = rdMolStandardize.TautomerEnumerator()

def metric_key(smi):
    """First InChIKey block of the tautomer-canonical structure, as used by the scorer."""
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try: return Chem.MolToInchiKey(_TAUT.Canonicalize(m))[:14]
    except Exception: return Chem.MolToInchiKey(m)[:14]

POP_LAM = 0.15

def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std() if len(x) > 1 and x.std() > 0 else np.zeros(len(x))

def ranked_lists(tab, score, n=60, scan=150):
    """mol -> (smiles, metric keys, scores) of the top-n distinct structures by ranker score plus a small
    PubChem-documentation prior (z-scored within the molecule's top `scan` candidates)."""
    tab = tab.assign(s=score).sort_values(['mol', 's'], ascending=[True, False])
    out = {}
    for m, g in tab.groupby('mol', sort=False):
        g = g.iloc[:scan]
        g = g.assign(s=zscore(g.s) + POP_LAM * zscore(g.doc_pop)).sort_values('s', ascending=False)
        smis, keys, sc = [], [], []
        for smi, v in zip(g.smi.values[:scan], g.s.values[:scan]):
            k = metric_key(smi)
            if k is None or k in keys: continue
            smis.append(smi); keys.append(k); sc.append(float(v))
            if len(smis) == n: break
        out[m] = (smis, keys, sc)
    return out

models = [fit(VAL, seed=s) for s in range(2)]
RANKED = ranked_lists(TEST_TAB, np.mean([m.predict(TEST_TAB[FEATURES]) for m in models], axis=0))
log(f'ranked lists for {len(RANKED)} molecules')
