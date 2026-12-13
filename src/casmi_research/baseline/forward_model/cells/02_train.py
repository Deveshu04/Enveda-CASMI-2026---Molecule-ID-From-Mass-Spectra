# Provenance: original.
# %% [markdown]
# # CASMI 2026 — forward spectrum model trained on the competition spectra
#
# Predicts a binned MS/MS spectrum (1 Da bins) from a candidate's fingerprint, element counts, adduct,
# collision energy and instrument family, in the bidirectional NEIMS form: a forward head over fragment m/z and
# a reverse head over neutral loss from the precursor, mixed by a learned gate. Trained on all train spectra with
# timsTOF (the test instrument) up-weighted. Validation structures (`crc32(inchikey14) % 40 == 0`,
# `enveda-np-examples`) are held out; the metric is the rank of the true structure among PubChem candidates within
# 5 ppm by cosine between predicted and observed spectra.
# %%
def in_val_fold(k): return zlib.crc32(k.encode()) % 40 == 0

pf = pq.ParquetFile(TRAIN)
cols = ['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib', 'instrument_type',
        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
t = pf.read(columns=cols)
mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
off = mzc.offsets.to_numpy().astype(np.int64)
mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
ce, nce = mean_energy(t.column('collision_energy_ev'))
meta = t.select(['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib', 'instrument_type']).to_pandas()
del t, mzc, itc
meta['instr'] = meta.instrument_type.map(instrument).astype(np.int64)
meta.loc[meta.ingest_lib.str.startswith('enveda'), 'instr'] = 0
vocab = meta.adduct.value_counts()
vocab = ['<unk>'] + list(vocab.index[vocab >= 2000])
ad = meta.adduct.map({a: i for i, a in enumerate(vocab)}).fillna(0).astype(np.int64).values
prec = meta.precursor_mz.values.astype(np.float64)
log(f'{len(meta):,} spectra; instruments', dict(meta.instr.value_counts()))

# %%
SPEC = bin_spectra(off, mz, it, prec, NBIN)
npk = (SPEC > 0).sum(1)
del off, mz, it
log('binned', SPEC.shape)

# %%
from rdkit.Chem import Descriptors

def mol_inputs(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    counts = np.zeros(len(ELEMS), np.float32)
    for a in m.GetAtoms():
        s = a.GetSymbol()
        if s in ELEMS: counts[ELEMS.index(s)] += 1
        counts[1] += a.GetTotalNumHs()
    return np.frombuffer(fingerprint(m), np.uint8), counts, Descriptors.ExactMolWt(m)

structs = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
with Pool(os.cpu_count()) as p:
    res = p.map(mol_inputs, structs.normalized_smiles.tolist(), chunksize=2000)
ok = np.array([r is not None for r in res])
structs = structs[ok].reset_index(drop=True)
SFP = np.stack([r[0] for r in res if r is not None]); SEL = np.stack([r[1] for r in res if r is not None])
SMASS = np.array([r[2] for r in res if r is not None])
sidx = meta.inchikey14.map(pd.Series(np.arange(len(structs)), index=structs.inchikey14)).fillna(-1).astype(np.int64).values
log(f'structures {len(structs):,}')

PCM, PCO, PCS = (np.load(glob.glob(f'/kaggle/input/**/pc_{n}.npy', recursive=True)[0], mmap_mode='r') for n in ('mass', 'off', 'smiles'))
dec_i = np.sort(np.random.default_rng(0).choice(len(PCM), 600_000, replace=False))
with Pool(os.cpu_count()) as p:
    dres = p.map(mol_inputs, [bytes(PCS[PCO[i]:PCO[i + 1]]).decode() for i in dec_i], chunksize=2000)
dok = np.array([r is not None for r in dres])
DFP = np.stack([r[0] for r in dres if r is not None]); DEL = np.stack([r[1] for r in dres if r is not None])
DMASS = np.asarray(PCM[dec_i[dok]], dtype=np.float64)
o = np.argsort(DMASS); DMASS, DFP, DEL = DMASS[o], DFP[o], DEL[o]
del dres
log(f'decoys {len(DMASS):,}')

# %%
np_keys = set(meta.inchikey14[meta.ingest_lib == 'enveda-np-examples'])
is_val_s = np.array([in_val_fold(k) or k in np_keys for k in structs.inchikey14])
good = (npk >= 3) & (meta.precursor_error_ppm.abs().fillna(0).values < 20) & np.isfinite(prec) & (sidx >= 0) & (nce > 0)
row_val = good & is_val_s[np.maximum(sidx, 0)]
row_tr = good & ~is_val_s[np.maximum(sidx, 0)]
w = np.where(meta.instr.values == 0, 3.0, 1.0)[row_tr]
tr_rows = np.where(row_tr)[0]
log(f'train spectra {len(tr_rows):,} (timsTOF {int((meta.instr.values[tr_rows] == 0).sum()):,}), validation spectra {row_val.sum():,}')

dev = 'cuda'
G = dict(spec=torch.from_numpy(SPEC).to(dev), prec=torch.from_numpy(prec.astype(np.float32)).to(dev),
         ad=torch.from_numpy(ad).to(dev), instr=torch.from_numpy(meta.instr.values).to(dev),
         ce=torch.from_numpy(np.stack([ce / 100, nce / 4], 1).astype(np.float32)).to(dev),
         sidx=torch.from_numpy(sidx).to(dev), sfp=torch.from_numpy(SFP).to(dev), sel=torch.from_numpy(SEL).to(dev))
BITMASK = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
def bits(packed): return ((packed.unsqueeze(-1) & BITMASK) > 0).flatten(1)[:, :FP_BITS].float()

# %%
net = FwdNet(len(vocab)).to(dev)
LR = 3e-4
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler()
tr_t = torch.from_numpy(tr_rows).to(dev); w_t = torch.from_numpy(w).float().to(dev)

@torch.no_grad()
def evaluate(n=3000, n_dec=150, timstof_only=True):
    """MRR of the true structure among PubChem decoys within 5 ppm, by predicted-vs-observed cosine."""
    net.eval()
    pool = np.where(row_val & ((meta.instr.values == 0) if timstof_only else True))[0]
    rows = np.random.default_rng(0).choice(pool, min(n, len(pool)), replace=False)
    rr = []
    for r in rows:
        s = sidx[r]
        a = min(np.searchsorted(DMASS, SMASS[s] * (1 - 5e-6)), len(DMASS) - 1)
        b = min(max(np.searchsorted(DMASS, SMASS[s] * (1 + 5e-6)), a + 1), len(DMASS))
        di = np.random.default_rng(int(r)).choice(np.arange(a, b), min(n_dec, b - a), replace=False)
        fp = torch.cat([bits(G['sfp'][s:s + 1]), bits(torch.from_numpy(DFP[di]).to(dev))])
        el = torch.cat([G['sel'][s:s + 1], torch.from_numpy(DEL[di]).to(dev)])
        k, r = len(fp), int(r)
        p = net(fp, el, G['prec'][r].repeat(k), G['ad'][r].repeat(k), G['instr'][r].repeat(k), G['ce'][r].repeat(k, 1))
        sc = torch.nan_to_num(F.cosine_similarity(p, G['spec'][r].float()[None, :], dim=1), nan=-1.0)
        rr.append(1.0 / (1 + (sc > sc[0]).sum().item()))
    net.train()
    return float(np.mean(rr))

step, t_start, best, BATCH = 0, time.time(), 0.0, 1024
stream = tr_t[torch.multinomial(w_t, 4_000_000, replacement=True)]; pos = 0
while time.time() - t_start < BUDGET:
    el_ = time.time() - t_start
    lr = LR * min(1.0, (step + 1) / 2000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el_ / BUDGET)))
    for g_ in opt.param_groups: g_['lr'] = lr
    if pos + BATCH > len(stream):
        stream = tr_t[torch.multinomial(w_t, 4_000_000, replacement=True)]; pos = 0
    rows = stream[pos:pos + BATCH]; pos += BATCH
    s = G['sidx'][rows]
    with torch.autocast('cuda', dtype=torch.float16):
        p = net(bits(G['sfp'][s]), G['sel'][s], G['prec'][rows], G['ad'][rows], G['instr'][rows], G['ce'][rows])
        loss = cosine_loss(p.float(), G['spec'][rows].float())
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        continue
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); step += 1
    if step % 2000 == 0:
        m_t = evaluate(); m_a = evaluate(timstof_only=False)
        log(f'step {step} loss {loss.item():.4f} | isomer MRR timsTOF {m_t:.4f} all {m_a:.4f}')
        if m_t > best:
            best = m_t
            torch.save({'model': net.state_dict(), 'vocab': vocab, 'step': step}, 'fwd.pt')
log('best timsTOF isomer MRR', best)
