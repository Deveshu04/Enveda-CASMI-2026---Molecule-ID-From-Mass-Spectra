# Provenance: original.
# %% [markdown]
# # CASMI 2026 — contrastive spectrum–structure model (training)
#
# Spectra and fingerprints are embedded in a shared space. Every batch is a run of structures that are
# adjacent in neutral mass, each paired with a PubChem decoy within 10 ppm, so the loss asks the model to pick
# the true structure among near-isobaric alternatives — the situation at test time. The spectrum tower is
# initialised from the fingerprint network. Each decoy is the hardest of K candidates under the current model.
# Validation structures (`crc32(inchikey14) % 40 == 0`, `enveda-np-examples`) are never trained on.
# %%
def in_val_fold(k): return zlib.crc32(k.encode()) % 40 == 0

pf = pq.ParquetFile(TRAIN)
cols = ['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib',
        'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
t = pf.read(columns=cols)
mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
off = mzc.offsets.to_numpy().astype(np.int64)
mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
ce, nce = mean_energy(t.column('collision_energy_ev'))
meta = t.select(['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ingest_lib']).to_pandas()
del t, mzc, itc
vocab = meta.adduct.value_counts()
vocab = ['<unk>'] + list(vocab.index[vocab >= 2000])
ad = meta.adduct.map({a: i for i, a in enumerate(vocab)}).fillna(0).astype(np.int64).values
prec = meta.precursor_mz.values.astype(np.float64)
OM, OI = peaks_to_tokens(off, mz, it, prec)
del off, mz, it
npk = (OI > 0).sum(1)
log(f'{len(meta):,} spectra tokenised')

# %%
from rdkit.Chem import Descriptors

def fp_mass(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    return np.frombuffer(fingerprint(m), np.uint8), Descriptors.ExactMolWt(m)

def fp_only(smi):
    m = Chem.MolFromSmiles(smi)
    return np.frombuffer(fingerprint(m), np.uint8) if m is not None else None

structs = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
with Pool(os.cpu_count()) as p:
    res = p.map(fp_mass, structs.normalized_smiles.tolist(), chunksize=2000)
ok = np.array([r is not None for r in res])
structs = structs[ok].reset_index(drop=True)
SFP = np.stack([r[0] for r in res if r is not None]); SMASS = np.array([r[1] for r in res if r is not None])
sidx = meta.inchikey14.map(pd.Series(np.arange(len(structs)), index=structs.inchikey14)).fillna(-1).astype(np.int64).values
log(f'structures {len(structs):,}')

PCM, PCO, PCS = (np.load(glob.glob(f'/kaggle/input/**/pc_{n}.npy', recursive=True)[0], mmap_mode='r') for n in ('mass', 'off', 'smiles'))
N_DEC = 1_500_000
dec_i = np.sort(np.random.default_rng(1).choice(len(PCM), N_DEC, replace=False))
dec_smi = [bytes(PCS[PCO[i]:PCO[i + 1]]).decode() for i in dec_i]
with Pool(os.cpu_count()) as p:
    dres = p.map(fp_only, dec_smi, chunksize=2000)
dok = np.array([r is not None for r in dres])
DFP = np.stack([r for r in dres if r is not None]); DMASS = np.asarray(PCM[dec_i[dok]], dtype=np.float64)
del dres, dec_smi
log(f'decoys {len(DMASS):,}')

# %%
np_keys = set(meta.inchikey14[meta.ingest_lib == 'enveda-np-examples'])
is_val_s = np.array([in_val_fold(k) or k in np_keys for k in structs.inchikey14])
good = (npk >= 3) & (meta.precursor_error_ppm.abs().fillna(0).values < 20) & np.isfinite(prec) & (sidx >= 0)
row_val = good & is_val_s[np.maximum(sidx, 0)]
row_tr = good & ~is_val_s[np.maximum(sidx, 0)]

tr_struct = np.unique(sidx[row_tr])
tr_struct = tr_struct[np.argsort(SMASS[tr_struct])]
rows_sorted = np.where(row_tr)[0]
rows_sorted = rows_sorted[np.argsort(sidx[rows_sorted], kind='stable')]
cnt = np.bincount(sidx[rows_sorted], minlength=len(structs)); roff = np.concatenate([[0], np.cumsum(cnt)])

# decoys within 10 ppm of every training structure (nearest neighbour if the window is empty)
dorder = np.argsort(DMASS); DMASS, DFP = DMASS[dorder], DFP[dorder]
lo = np.searchsorted(DMASS, SMASS * (1 - 1e-5)); hi = np.searchsorted(DMASS, SMASS * (1 + 1e-5))
lo = np.minimum(lo, len(DMASS) - 1); hi = np.minimum(np.maximum(hi, lo + 1), len(DMASS))
dev = 'cuda'
G = dict(om=torch.from_numpy(OM).to(dev), oi=torch.from_numpy(OI).half().to(dev),
         prec=torch.from_numpy(prec.astype(np.float32)).to(dev), ad=torch.from_numpy(ad).to(dev),
         ce=torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0).astype(np.float32)], 1)).to(dev),
         sfp=torch.from_numpy(SFP).to(dev), dfp=torch.from_numpy(DFP).to(dev))
del OM, OI, DFP
T = dict(order=torch.from_numpy(tr_struct).to(dev), rows=torch.from_numpy(rows_sorted).to(dev),
         roff=torch.from_numpy(roff).to(dev), cnt=torch.from_numpy(cnt).to(dev),
         lo=torch.from_numpy(lo).to(dev), hi=torch.from_numpy(hi).to(dev))
log(f'train structures {len(tr_struct):,}, validation spectra {row_val.sum():,}')

# %%
BITMASK = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
def bits(packed): return ((packed.unsqueeze(-1) & BITMASK) > 0).flatten(1)[:, :FP_BITS].float()

def spectra(rows, drop=0.0):
    oi = G['oi'][rows].float()
    if drop > 0: oi = oi * (torch.rand_like(oi) > drop)
    return G['om'][rows], oi, G['prec'][rows], G['ad'][rows], G['ce'][rows]

torch.manual_seed(1)
net = CSSM(len(vocab), drop=0.1).to(dev)
sd = torch.load(glob.glob('/kaggle/input/**/fpnet.pt', recursive=True)[0], map_location='cpu', weights_only=True)['model']
net.spec.load_state_dict({k: v for k, v in sd.items() if not k.startswith('head.')}, strict=False)
LR, HARD_K = 3e-4, 4
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.02)
scaler = torch.amp.GradScaler()

def train_batch(B=128):
    s0 = torch.randint(0, len(T['order']) - B, (1,)).item()
    st = T['order'][s0:s0 + B]
    r = T['rows'][T['roff'][st] + (torch.rand(B, device=dev) * T['cnt'][st]).long()]
    d = T['lo'][st, None] + (torch.rand(B, HARD_K, device=dev) * (T['hi'][st] - T['lo'][st])[:, None]).long()
    return st, r, d

@torch.no_grad()
def evaluate(n=3000, n_dec=150):
    """MRR of the true structure among PubChem decoys within 5 ppm, by embedding score and by fingerprint likelihood."""
    net.eval()
    rows = np.random.default_rng(0).choice(np.where(row_val)[0], n, replace=False)
    mrr, hit1, mrr_fp = [], [], []
    for i in range(0, n, 500):
        chunk = rows[i:i + 500]
        with torch.autocast('cuda', dtype=torch.float16):
            lg, zs = net(*spectra(torch.from_numpy(chunk).to(dev)))
        for j, r in enumerate(chunk):
            s = sidx[r]
            a = min(np.searchsorted(DMASS, SMASS[s] * (1 - 5e-6)), len(DMASS) - 1)
            b = min(max(np.searchsorted(DMASS, SMASS[s] * (1 + 5e-6)), a + 1), len(DMASS))
            di = np.random.default_rng(int(r)).choice(np.arange(a, b), min(n_dec, b - a), replace=False)
            Fc = bits(torch.cat([G['sfp'][s:s + 1], G['dfp'][torch.from_numpy(di).to(dev)]]))
            with torch.autocast('cuda', dtype=torch.float16):
                zm = net.embed_mol(Fc)
            sc = zm.float() @ zs[j].float()
            rank = (sc > sc[0]).sum().item()
            mrr.append(1.0 / (1 + rank)); hit1.append(float(rank == 0))
            l = lg[j].float() / 3
            ll = Fc @ F.logsigmoid(l) + (1 - Fc) @ F.logsigmoid(-l)
            mrr_fp.append(1.0 / (1 + (ll > ll[0]).sum().item()))
    net.train()
    return float(np.mean(mrr)), float(np.mean(hit1)), float(np.mean(mrr_fp))

step, t_start, best = 0, time.time(), 0.0
while True:
    el = time.time() - t_start
    if el > BUDGET: break
    lr = LR * min(1.0, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el / BUDGET)))
    for g_ in opt.param_groups: g_['lr'] = lr
    st, r, dk = train_batch()
    B = len(st)
    with torch.autocast('cuda', dtype=torch.float16):
        lg, zs = net(*spectra(r, drop=0.15))
        with torch.no_grad():                                    # hardest of K isobaric decoys per structure
            zk = net.embed_mol(bits(G['dfp'][dk.flatten()])).view(B, HARD_K, -1)
            same = (G['dfp'][dk] == G['sfp'][st][:, None]).all(-1)
            d = dk[torch.arange(B, device=dev), (zk @ zs.detach()[:, :, None]).squeeze(-1).float().masked_fill(same, -1e4).argmax(1)]
        dup = (G['sfp'][st] == G['dfp'][d]).all(1)               # a decoy identical to the truth is not a negative
        zm = net.embed_mol(torch.cat([bits(G['sfp'][st]), bits(G['dfp'][d])]))
        sim = (zs @ zm.T).float() * net.log_scale.exp().clamp(max=100)
        idx = torch.arange(B, device=dev)
        sim[idx, B + idx] = torch.where(dup, torch.full_like(sim[idx, B + idx], -1e4), sim[idx, B + idx])
        loss_c = F.cross_entropy(sim, idx) + F.cross_entropy(sim[:, :B].T, idx)
        loss_f = F.binary_cross_entropy_with_logits(lg.float(), bits(G['sfp'][st]))
        loss = loss_c + 5 * loss_f
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); step += 1
    if step % 1000 == 0:
        m, h, mf = evaluate()
        log(f'step {step} loss_c {loss_c.item():.3f} loss_fp {loss_f.item():.4f} | val MRR contrastive {m:.4f} hit@1 {h:.4f} | fp-likelihood MRR {mf:.4f}')
        if m > best:
            best = m
            torch.save({'model': net.state_dict(), 'vocab': vocab, 'step': step}, 'cssm3.pt')
log('best validation MRR', best)
