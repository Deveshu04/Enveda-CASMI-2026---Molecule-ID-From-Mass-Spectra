# Provenance: original.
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
log(f'{len(meta):,} spectra')

# %%
vocab = meta.adduct.value_counts()
vocab = ['<unk>'] + list(vocab.index[vocab >= 2000])
ad = meta.adduct.map({a: i for i, a in enumerate(vocab)}).fillna(0).astype(np.int64).values
prec = meta.precursor_mz.values.astype(np.float64)
OM, OI = peaks_to_tokens(off, mz, it, prec)
del off, mz, it
npk = (OI > 0).sum(1)

structs = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
def fp_of(smi):
    m = Chem.MolFromSmiles(smi)
    return np.frombuffer(fingerprint(m), np.uint8) if m is not None else np.zeros((FP_BITS + 7) // 8, np.uint8)
with Pool(os.cpu_count()) as p:
    FPB = np.stack(p.map(fp_of, structs.normalized_smiles.tolist(), chunksize=2000))
sidx = meta.inchikey14.map(pd.Series(np.arange(len(structs)), index=structs.inchikey14)).values
log(f'fingerprints for {len(structs):,} structures')

np_keys = set(meta.inchikey14[meta.ingest_lib == 'enveda-np-examples'])
is_val = meta.inchikey14.map(lambda k: in_val_fold(k) or k in np_keys).values
good = (npk >= 3) & (meta.precursor_error_ppm.abs().fillna(0).values < 20) & np.isfinite(prec)
tr_rows, va_rows = np.where(good & ~is_val)[0], np.where(good & is_val)[0]
va_rows = np.random.default_rng(0).choice(va_rows, min(20000, len(va_rows)), replace=False)
log(f'train spectra {len(tr_rows):,}, validation spectra {len(va_rows):,}')

LIB_W = {'enveda-np-examples': 30.0, 'riken': 2.0, 'gnps': 2.0, 'massbank': 1.5, 'mona': 1.5,
         'spectraverse': 1.5, 'msdial': 1.5, 'masaryk': 1.5, 'enveda-180': 0.6}
w = meta.ingest_lib.map(LIB_W).fillna(1.0).values[tr_rows]

# %%
dev = 'cuda'
G = dict(om=torch.from_numpy(OM).to(dev), oi=torch.from_numpy(OI).half().to(dev),
         prec=torch.from_numpy(prec.astype(np.float32)).to(dev), ad=torch.from_numpy(ad).to(dev),
         ce=torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0).astype(np.float32)], 1)).to(dev),
         sidx=torch.from_numpy(sidx).to(dev), fp=torch.from_numpy(FPB).to(dev))
del OM, OI

BITMASK = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
def batch(rows, drop=0.0):
    oi = G['oi'][rows].float()
    if drop > 0: oi = oi * (torch.rand_like(oi) > drop)
    fp = ((G['fp'][G['sidx'][rows]].unsqueeze(-1) & BITMASK) > 0).flatten(1)[:, :FP_BITS].float()
    return G['om'][rows], oi, G['prec'][rows], G['ad'][rows], G['ce'][rows], fp

net = FPNet(len(vocab), drop=0.2).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
scaler = torch.cuda.amp.GradScaler()
tr_t = torch.from_numpy(tr_rows).to(dev); w_t = torch.from_numpy(w).float().to(dev)

@torch.no_grad()
def evaluate():
    net.eval(); cs, ll = [], []
    for i in range(0, len(va_rows), 1024):
        rows = torch.from_numpy(va_rows[i:i + 1024]).to(dev)
        om, oi, pr, a, c, fp = batch(rows)
        with torch.autocast('cuda', dtype=torch.float16):
            lg = net(om, oi, pr, a, c).float()
        p = lg.sigmoid()
        cs.append(F.cosine_similarity(p, fp).cpu()); ll.append(F.binary_cross_entropy_with_logits(lg, fp).item())
    net.train()
    return torch.cat(cs).mean().item(), float(np.mean(ll))

step, t_start, best_cos = 0, time.time(), 0.0
stream = tr_t[torch.multinomial(w_t, 4_000_000, replacement=True)]
pos = 0
while True:
    el = time.time() - t_start
    if el > BUDGET: break
    lr = LR * min(1.0, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el / BUDGET)))
    for g in opt.param_groups: g['lr'] = lr
    if pos + BATCH > len(stream):
        stream = tr_t[torch.multinomial(w_t, 4_000_000, replacement=True)]; pos = 0
    rows = stream[pos:pos + BATCH]; pos += BATCH
    om, oi, pr, a, c, fp = batch(rows, drop=0.25)
    with torch.autocast('cuda', dtype=torch.float16):
        loss = F.binary_cross_entropy_with_logits(net(om, oi, pr, a, c).float(), fp)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); step += 1
    if step % 1000 == 0:
        cos, vl = evaluate()
        log(f'step {step} epoch {step*BATCH/len(tr_rows):.2f} loss {loss.item():.4f} val_bce {vl:.4f} val_cos {cos:.4f}')
        if cos > best_cos:
            best_cos = cos
            torch.save({'model': net.state_dict(), 'vocab': vocab, 'step': step}, 'fpnet.pt')
log('best validation cosine', best_cos)
