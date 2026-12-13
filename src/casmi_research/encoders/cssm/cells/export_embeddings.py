# Provenance: original.
# %%
@torch.no_grad()
def export_cssm(test_path, out_dir):
    out_dir.mkdir(exist_ok=True)
    t = pd.read_parquet(test_path)
    mzc = pa.array(t.ms2_mzs.tolist()); itc = pa.array(t.ms2_normalized_intensities.tolist())
    off = mzc.offsets.to_numpy().astype(np.int64)
    mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    prec = t.precursor_mz.values.astype(np.float64)
    ce, nce = mean_energy(pa.chunked_array([pa.array(t.collision_energy_ev.tolist())]))
    OM, OI = peaks_to_tokens(off, mz, it, prec)
    cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mols = t.molecule_id.astype(str).values
    uniq = pd.unique(mols)
    emb, towers = [], {}
    for k, p in enumerate(sorted(glob.glob('/kaggle/input/**/cssm*.pt', recursive=True))):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval().to(dev); net.load_state_dict(ck['model'])
        vocab = {a: i for i, a in enumerate(ck['vocab'])}
        ad = torch.tensor([vocab.get(a, 0) for a in t.adduct.values])
        em = []
        for i in range(0, len(t), 256):
            sl = slice(i, i + 256)
            _, e = net(torch.from_numpy(OM[sl]).to(dev), torch.from_numpy(OI[sl]).to(dev),
                       torch.from_numpy(prec[sl].astype(np.float32)).to(dev), ad[sl].to(dev), cef[sl].to(dev))
            em.append(e.float().cpu().numpy())
        em = np.concatenate(em)
        q = np.stack([em[mols == m].mean(0) for m in uniq])
        emb.append(q / np.linalg.norm(q, axis=1, keepdims=True))
        sd = {n: v.float().numpy() for n, v in ck['model'].items() if n.startswith('mol.')}
        towers.update({f'w0_{k}': sd['mol.0.weight'], f'b0_{k}': sd['mol.0.bias'], f'g_{k}': sd['mol.2.weight'],
                       f'b_{k}': sd['mol.2.bias'], f'w3_{k}': sd['mol.3.weight'], f'b3_{k}': sd['mol.3.bias']})
    np.savez(out_dir / 'query.npz', mols=np.array(uniq, dtype=str), emb=np.stack(emb, 1).astype(np.float32))      # (molecules, models, dim)
    np.savez(out_dir / 'towers.npz', n=len(emb), **towers)
    print(f'contrastive embeddings: {len(uniq)} molecules x {len(emb)} models -> {out_dir}')

if FULL_RUN:
    export_cssm(COMP / 'test.parquet', ROOT / 'cssm_pc')
    os.environ['CASMI_CSSM_DIR'] = str(ROOT / 'cssm_pc'); os.environ['CASMI_CSSM_MU'] = str(CSSM_MU)
