# Provenance: original.
# %% [markdown]
# # CASMI 2026 — training bundle for off-Kaggle GPU sessions
#
# Everything the contrastive and forward-model trainers need, as `.npy` arrays (no RDKit, PubChem tier or parquet
# on the GPU machine):
# - `spec_*`: top-128 peak tokens (m/z, sqrt relative intensity) of every train spectrum, precursor m/z, adduct
#   index, mean collision energy and number of merged energies, instrument family, structure index, quality flag
# - `struct_*`: packed 8192-bit fingerprints (Morgan r2/r3, atom pair, torsion), element counts and exact masses of
#   the train structures, with the validation flag (`crc32(inchikey14) % 40 == 0` or `enveda-np-examples`)
# - `decoy_*`: the same for up to 24 PubChem structures within 10 ppm of each train structure and up to 100 within
#   5 ppm of each validation structure, sorted by mass
# - the current contrastive, forward and fingerprint checkpoints, for warm starts
# %%
import os, shutil, time, zlib
import pyarrow.parquet as pq
from pathlib import Path
from multiprocessing import Pool
from rdkit.Chem import Descriptors
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)
def in_val_fold(k): return zlib.crc32(k.encode()) % 40 == 0
TRAIN = sorted(glob.glob('/kaggle/input/**/train.parquet', recursive=True), key=len)[0]
OUT = Path('/kaggle/working/bundle'); OUT.mkdir(exist_ok=True)
N_PER, PPM, N_VAL = 24, 10, 100

# %%
t = pq.read_table(TRAIN, columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib',
                                  'instrument_type', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'])
mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
off = mzc.offsets.to_numpy().astype(np.int64)
mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
ce, nce = mean_energy(t.column('collision_energy_ev'))
meta = t.select(['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib', 'instrument_type']).to_pandas()
del t, mzc, itc
prec = meta.precursor_mz.values.astype(np.float64)
OM, OI = peaks_to_tokens(off, mz, it, prec)
del off, mz, it
vocab = meta.adduct.value_counts(); vocab = ['<unk>'] + list(vocab.index[vocab >= 2000])
instr = meta.instrument_type.map(instrument).values.astype(np.int8)
instr[meta.ingest_lib.str.startswith('enveda').values] = 0
log(f'{len(meta):,} spectra tokenised')

# %%
def mol_inputs(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    counts = np.zeros(len(ELEMS), np.float32)
    for a in m.GetAtoms():
        if a.GetSymbol() in ELEMS: counts[ELEMS.index(a.GetSymbol())] += 1
        counts[1] += a.GetTotalNumHs()
    return fingerprint(m), counts, Descriptors.ExactMolWt(m)

def featurise(smiles):
    """Packed fingerprints, element counts and masses; rows whose SMILES fail to parse are flagged."""
    n = len(smiles)
    fp = np.zeros((n, FP_BITS // 8), np.uint8); el = np.zeros((n, len(ELEMS)), np.float32); mass = np.zeros(n); ok = np.zeros(n, bool)
    with Pool(os.cpu_count()) as p:
        for i, r in enumerate(p.imap(mol_inputs, smiles, chunksize=2000)):
            if r is None: continue
            fp[i] = np.frombuffer(r[0], np.uint8); el[i] = r[1]; mass[i] = r[2]; ok[i] = True
    return fp, el, mass, ok

structs = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
SFP, SEL, SMASS, ok = featurise(structs.normalized_smiles.tolist())
structs, SFP, SEL, SMASS = structs[ok].reset_index(drop=True), SFP[ok], SEL[ok], SMASS[ok]
sidx = meta.inchikey14.map(pd.Series(np.arange(len(structs)), index=structs.inchikey14)).fillna(-1).astype(np.int32).values
np_keys = set(meta.inchikey14[meta.ingest_lib == 'enveda-np-examples'])
is_val = np.array([in_val_fold(k) or k in np_keys for k in structs.inchikey14])
for k, v in dict(fp=SFP, el=SEL, mass=SMASS, is_val=is_val, key=structs.inchikey14.values.astype('S14')).items():
    np.save(OUT / f'struct_{k}.npy', v)
log(f'structures {len(structs):,}, validation {is_val.sum():,}')

good = ((OI > 0).sum(1) >= 3) & (meta.precursor_error_ppm.abs().fillna(0).values < 20) & np.isfinite(prec) & (sidx >= 0)
lib = meta.ingest_lib.astype('category')
for k, v in dict(mz=OM, it=OI.astype(np.float16), prec=prec.astype(np.float32), ce=ce, nce=nce, instr=instr, sidx=sidx, good=good,
                 adduct=meta.adduct.map({a: i for i, a in enumerate(vocab)}).fillna(0).astype(np.int16).values,
                 lib=lib.cat.codes.values.astype(np.int8)).items():
    np.save(OUT / f'spec_{k}.npy', v)
np.save(OUT / 'names_vocab.npy', np.array(vocab, dtype=str)); np.save(OUT / 'names_lib.npy', np.array(lib.cat.categories, dtype=str))
del OM, OI
log(f'spectra saved, {good.sum():,} pass the quality filter')

# %%
tier = lambda n: sorted(glob.glob(f'/kaggle/input/**/pc_{n}.npy', recursive=True), key=len)[0]
PCM = np.load(tier('mass')); PCO, PCS = np.load(tier('off'), mmap_mode='r'), np.load(tier('smiles'), mmap_mode='r')
def window_sample(s, n, ppm, seed):
    """Up to n distinct tier rows within ppm of each structure in s."""
    lo, hi = np.searchsorted(PCM, SMASS[s] * (1 - ppm * 1e-6)), np.searchsorted(PCM, SMASS[s] * (1 + ppm * 1e-6))
    p = lo[:, None] + (np.random.default_rng(seed).random((len(s), n)) * (hi - lo)[:, None]).astype(np.int64)
    return np.unique(p[p < hi[:, None]]), hi - lo

pick, win = window_sample(np.flatnonzero(~is_val), N_PER, PPM, 0)
if len(pick) > 5_000_000: pick = np.sort(np.random.default_rng(1).choice(pick, 5_000_000, replace=False))
vpick, vwin = window_sample(np.flatnonzero(is_val), N_VAL, 5, 2)
pick = np.union1d(pick, vpick)
log(f'{len(pick):,} decoys; train windows empty {(win == 0).mean():.3f}, median {np.median(win):.0f}; validation 5 ppm windows median {np.median(vwin):.0f}')
DFP, DEL, DMASS, ok = featurise([bytes(PCS[PCO[i]:PCO[i + 1]]).decode() for i in pick])
for k, v in dict(fp=DFP[ok], el=DEL[ok], mass=PCM[pick[ok]], row=pick[ok]).items():
    np.save(OUT / f'decoy_{k}.npy', v)
log(f'decoys saved {ok.sum():,}; largest tier vs RDKit mass gap {np.abs(DMASS[ok] - PCM[pick[ok]]).max():.2e} Da')

for name in ('cssm3.pt', 'fwd.pt', 'fpnet.pt'):
    shutil.copy(sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True), key=len)[0], OUT / name)
for f in sorted(OUT.iterdir()): print(f'{f.name:22s} {f.stat().st_size / 1e9:6.2f} GB')
