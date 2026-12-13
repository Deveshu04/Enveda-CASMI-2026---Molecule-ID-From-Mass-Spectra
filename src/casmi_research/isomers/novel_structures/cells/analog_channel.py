# Provenance: original.
# %%
ANALOG_PARENTS, ANALOG_KEEP, ANALOG_BUDGET = 40, 10, 2700
ANALOG_COUNT_W = 0.05          # weight of log(number of parents producing a structure)
ADDUCT_SHIFT = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013853,
                '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M-H]-': -1.007276, '[M-H2O-H]-': -19.017841,
                '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}


def _derive_job(job):
    mid, target, tol, parents = job
    out, count = {}, {}
    for smi in parents:
        keys = set()
        for s in derivatives(smi, target, tol):
            m = Chem.MolFromSmiles(s)
            if m is None: continue
            k = Chem.MolToInchiKey(m)[:14]
            if not k or k in keys: continue
            keys.add(k); count[k] = count.get(k, 0) + 1
            if k not in out: out[k] = (s, fingerprint(m))
    return mid, {k: (s, f, count[k]) for k, (s, f) in out.items()}


@torch.no_grad()
def analog_channel(test_path, out_dir):
    """Derivatives of the best mass-compatible library/COCONUT parents, scored by contrastive cosine plus
    ANALOG_COUNT_W * log(number of parents producing them); the top ANALOG_KEEP per molecule -> analogs.json."""
    import json, time
    from multiprocessing import Pool
    from pathlib import Path
    t0 = time.time()
    t = pd.read_parquet(test_path, columns=['molecule_id', 'precursor_mz', 'adduct'])
    t = t.assign(nm=t.precursor_mz - t.adduct.map(ADDUCT_SHIFT)).dropna(subset=['nm'])
    target = t.groupby(t.molecule_id.astype(str)).nm.median()
    P = Path(sorted(glob.glob('/kaggle/input/**/parent_fp.npy', recursive=True), key=len)[0]).parent
    pfp, meta = np.load(P / 'parent_fp.npy'), pd.read_parquet(P / 'parents.parquet')
    q = np.load(out_dir / 'query.npz'); mols = [str(m) for m in q['mols']]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bitmask = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
    bits = lambda b: ((torch.from_numpy(b).to(dev).unsqueeze(-1) & bitmask) > 0).flatten(1)[:, :FP_BITS].float()
    nets = []
    for p in sorted(glob.glob('/kaggle/input/**/cssm*.pt', recursive=True)):
        ck = torch.load(p, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval().to(dev); net.load_state_dict(ck['model']); nets.append(net)
    Q = torch.from_numpy(q['emb']).to(dev)                                    # (molecules, models, dim)
    S = torch.zeros(len(meta), len(mols), device=dev)
    for i in range(0, len(meta), 50000):
        F_ = bits(pfp[i:i + 50000])
        for k, net in enumerate(nets):
            S[i:i + 50000] += net.embed_mol(F_).float() @ Q[:, k].T / len(nets)
    S = S.cpu().numpy(); mass = meta.mass.values; smi = meta.smiles.values
    jobs = []
    for i, m in enumerate(mols):
        if m not in target.index: continue
        tm = float(target[m]); tol = max(0.003, 1e-5 * tm)
        idx = np.flatnonzero(delta_matches(tm - mass, tol))
        jobs.append((m, tm, tol, list(smi[idx[np.argsort(-S[idx, i])[:ANALOG_PARENTS]]])))
    res = {}
    with Pool(os.cpu_count()) as pool:
        for mid, out in pool.imap_unordered(_derive_job, jobs):
            res[mid] = out
            if time.time() - t0 > ANALOG_BUDGET: break
        pool.terminate()
    analogs = {}
    for m, out in res.items():
        if not out: continue
        keys = list(out)
        F_ = bits(np.frombuffer(b''.join(out[k][1] for k in keys), np.uint8).reshape(len(keys), -1))
        mi = mols.index(m)
        sc = sum((net.embed_mol(F_).float() @ Q[mi, k]).cpu().numpy() for k, net in enumerate(nets)) / len(nets)
        sc = sc + ANALOG_COUNT_W * np.log([out[k][2] for k in keys])
        top = np.argsort(-sc)[:ANALOG_KEEP]
        analogs[m] = [[out[keys[j]][0], keys[j], float(sc[j])] for j in top]
    json.dump(analogs, open(out_dir / 'analogs.json', 'w'))
    print(f'analogue channel: {len(analogs)} of {len(jobs)} molecules with derivatives, {time.time() - t0:.0f}s')

if FULL_RUN:
    try:
        analog_channel(COMP / 'test.parquet', ROOT / 'cssm_pc')
    except Exception as e:
        print('analogue channel skipped:', repr(e))
