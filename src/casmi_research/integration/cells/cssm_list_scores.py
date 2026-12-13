# Provenance: original.
# %%
def cssm_scores(test_path, lists):
    """mol -> list of mean model cosines for that molecule's listed SMILES."""
    t = pd.read_parquet(test_path)
    import pyarrow as pa
    mzc = pa.array(t.ms2_mzs.tolist()); itc = pa.array(t.ms2_normalized_intensities.tolist())
    off = mzc.offsets.to_numpy().astype(np.int64)
    mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    it = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    prec = t.precursor_mz.values.astype(np.float64)
    ce, nce = mean_energy(pa.chunked_array([pa.array(t.collision_energy_ev.tolist())]))
    OM, OI = peaks_to_tokens(off, mz, it, prec)
    cef = torch.from_numpy(np.stack([ce / 100, nce / 4, (nce > 0)], 1).astype(np.float32))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    nets = []
    for p in sorted(glob.glob('/kaggle/input/**/cssm*.pt', recursive=True)):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval(); net.load_state_dict(ck['model'])
        nets.append((net.to(dev), {a: i for i, a in enumerate(ck['vocab'])}))
    mols = t.molecule_id.values
    out = {m: np.zeros(len(lists.get(m, []))) for m in pd.unique(mols)}
    with torch.no_grad():
        for net, vocab in nets:
            ad = torch.tensor([vocab.get(a, 0) for a in t.adduct.values])
            em = []
            for i in range(0, len(t), 256):
                sl = slice(i, i + 256)
                _, e = net(torch.from_numpy(OM[sl]).to(dev), torch.from_numpy(OI[sl]).to(dev),
                           torch.from_numpy(prec[sl].astype(np.float32)).to(dev), ad[sl].to(dev), cef[sl].to(dev))
                em.append(e.float().cpu().numpy())
            em = np.concatenate(em)
            for m in out:
                smis = lists.get(m, [])
                if not smis: continue
                q = em[mols == m].mean(0); q /= np.linalg.norm(q)
                fps = [fingerprint(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else bytes((FP_BITS + 7) // 8) for s in smis]
                F_ = np.unpackbits(np.frombuffer(b''.join(fps), np.uint8).reshape(len(smis), -1), axis=1)[:, :FP_BITS].astype(np.float32)
                zm = net.embed_mol(torch.from_numpy(F_).to(dev)).float().cpu().numpy()
                out[m] += (zm @ q) / len(nets)
    return out
