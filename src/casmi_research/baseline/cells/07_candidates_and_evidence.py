# Provenance: original.
# %% [markdown]
# ## Candidates
#
# Structures within ±PPM of the molecule's neutral mass come from the train/COCONUT pool and from a
# PubChem tier (memory-mapped, 106M structures). PubChem rows sharing an InChIKey14 with a pool structure or
# with each other (stereoisomers) are dropped before the survivors are fingerprinted in worker processes.
# Every candidate is mapped to its tier row, which carries PubChem documentation counts (depositions,
# citations, patents, synonyms, vendors, LOTUS natural-product references).
# %%
PPM = 5.0
PC_MASS, PC_OFF, PC_SMI = (np.load(find(f'pc_{n}.npy'), mmap_mode='r') for n in ('mass', 'off', 'smiles'))
PC_IK = np.load(find('pc_ik14.npy'), mmap_mode='r')
DOC = {n: np.load(find(f'pc_{n}.npy')) for n in            # ~2 GB in RAM: random reads of a mounted file are slow
       ('lsid', 'lpmid', 'lpatent', 'lmesh', 'lsynonyms', 'n_depositors', 'n_vendors', 'lotus_refs', 'np')}
log(f'PubChem tier: {len(PC_MASS):,} structures')

def pubchem_window(M, ppm):
    lo, hi = np.searchsorted(PC_MASS, [M * (1 - ppm * 1e-6), M * (1 + ppm * 1e-6)])
    return np.arange(lo, hi)

def pmap(f, xs):
    return WORKERS.map(f, xs, chunksize=64) if WORKERS else [f(x) for x in xs]

FP_CACHE = {}
LIB_COUNT = pd.Series(LIB.key).value_counts().to_dict()

def get_fp(i):
    v = FP_CACHE.get(i)
    if v is None:
        s = POOL.smiles.values[i]
        r = fp_worker((0, s) if s else (1, POOL.inchi.values[i]))
        v = np.frombuffer(r[0], np.uint8) if r else np.zeros((FP_BITS + 7) // 8, np.uint8)
        FP_CACHE[i] = v
    return v

def unpack(rows):
    return np.unpackbits(np.stack(rows), axis=1)[:, :FP_BITS].astype(np.float32)

def tanimoto(A, B):
    inter = A @ B.T
    return inter / np.maximum(A.sum(1)[:, None] + B.sum(1)[None, :] - inter, 1)

# %% [markdown]
# ## Spectrum–structure model inference
#
# Per molecule the model's outputs are averaged over its spectra: fingerprint logits and the (renormalised)
# spectrum embedding. Candidates are embedded by the fingerprint tower and scored by cosine similarity.
# %%
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_models():
    paths = sorted(glob.glob('/kaggle/input/**/cssm*.pt', recursive=True) if ON_KAGGLE else glob.glob('cssm*.pt'))
    models = []
    for p in paths:
        ck = torch.load(p, map_location='cpu', weights_only=True)
        net = CSSM(len(ck['vocab']), **ck.get('config', {})).eval()
        net.load_state_dict(ck['model'])
        models.append((net.to(DEVICE), {a: i for i, a in enumerate(ck['vocab'])}))
        log('loaded', p, 'step', ck.get('step'))
    return models

NETS = load_models()
torch.set_num_threads(os.cpu_count())

@torch.no_grad()
def molecule_outputs(rows, mol_ids, src, ce, nce, adducts, bs=256):
    """mol -> [(fingerprint logits, spectrum embedding) per model], averaged over the molecule's spectra."""
    off, mz, it, prec = src
    a, b = off[rows], off[rows + 1]
    sub_off = np.concatenate([[0], np.cumsum(b - a)])
    idx = np.concatenate([np.arange(x, y) for x, y in zip(a, b)])
    OM, OI = peaks_to_tokens(sub_off, mz[idx], it[idx], prec[rows])
    cef = torch.from_numpy(np.stack([ce[rows] / 100, nce[rows] / 4, (nce[rows] > 0)], 1).astype(np.float32))
    pr = torch.from_numpy(prec[rows].astype(np.float32))
    out = {m: [] for m in pd.unique(mol_ids)}
    for net, vocab in NETS:
        ad = torch.tensor([vocab.get(x, 0) for x in adducts[rows]])
        lg, em = [], []
        for i in range(0, len(rows), bs):
            sl = slice(i, i + bs)
            args = (torch.from_numpy(OM[sl]), torch.from_numpy(OI[sl]), pr[sl], ad[sl], cef[sl])
            l, e = net(*[x.to(DEVICE) for x in args])
            lg.append(l.float().cpu().numpy()); em.append(e.float().cpu().numpy())
        lg, em = np.concatenate(lg), np.concatenate(em)
        for m in out:
            k = mol_ids == m
            e = em[k].mean(0)
            out[m].append((lg[k].mean(0), e / np.linalg.norm(e)))
    return out

@torch.no_grad()
def embed_candidates(net, F, bs=2048):
    return np.concatenate([net.embed_mol(torch.from_numpy(F[i:i + bs]).to(DEVICE)).float().cpu().numpy()
                           for i in range(0, len(F), bs)])

def fp_scores(F, logit):
    """Log-likelihood (raw and temperature 3), cosine and soft Tanimoto of candidate fingerprints."""
    lls = []
    for T in (1, 3):
        p = 1 / (1 + np.exp(-logit / T))
        lls.append(F @ np.log(p + 1e-6) + (1 - F) @ np.log(1 - p + 1e-6))
    p = 1 / (1 + np.exp(-logit))
    inter = F @ p
    cos = inter / (np.linalg.norm(F, axis=1) * np.linalg.norm(p) + 1e-9)
    tani = inter / (F.sum(1) + p.sum() - inter + 1e-9)
    return lls[0], lls[1], cos, tani

# %% [markdown]
# ## Evidence for one molecule
#
# All spectra of a molecule are merged per adduct into query consensus spectra. Each is compared with
# every library consensus of the same adduct within ±ANALOG_WIN Da of neutral mass:
# a hit at zero mass difference is a **direct match**, the best hits at any mass difference are the
# **analogs** whose structures are propagated onto the mass-matched candidates.
# %%
ANALOG_WIN, N_ANALOGS, TOP_PER_CHANNEL, MF_K = 150.0, 40, 150, 100

def spectral_search(Q, units):
    """Per-structure best similarity at any mass shift, and direct-match similarities."""
    best, direct = {}, {}
    for u in units:
        entry = LIB.by_ad.get(Q.ad[u])
        if entry is None: continue
        o, nm = entry
        lo, hi = np.searchsorted(nm, [Q.nm[u] - ANALOG_WIN, Q.nm[u] + ANALOG_WIN])
        cand = o[lo:hi]
        if len(cand) == 0: continue
        shifts = (Q.nm[u] - LIB.nm[cand]).astype(np.float32)
        sims = score_units(Q.M[u], Q.V[u], Q.N[u], LIB.M, LIB.V, LIB.N, cand, shifts, MZ_TOL)
        tol = Q.nm[u] * 15e-6 + 0.001
        top = np.argpartition(-sims, min(400, len(sims) - 1))[:400]
        for t in top:
            k = LIB.key[cand[t]]
            if sims[t] > best.get(k, (0, 0))[0]: best[k] = (float(sims[t]), float(shifts[t]))
        for t in np.where(np.abs(shifts) < tol)[0]:
            direct.setdefault(LIB.key[cand[t]], []).append(float(sims[t]))
    return best, direct

def candidates(M):
    ppm = PPM
    while True:
        lo, hi = np.searchsorted(POOL_MASS, [M * (1 - ppm * 1e-6), M * (1 + ppm * 1e-6)])
        pc = pubchem_window(M, ppm)
        if hi - lo + len(pc) >= 25 or ppm >= 40: break
        ppm *= 2
    pidx = np.arange(lo, hi)
    pc_keys = np.asarray(PC_IK[pc[0]:pc[-1] + 1]) if len(pc) else np.empty(0, 'S14')
    first = {}
    for j, k in enumerate(pc_keys): first.setdefault(k, j)
    pool_keys = POOL.inchikey14.values[pidx].astype('S14')
    pool_tier = np.array([pc[first[k]] if k in first else -1 for k in pool_keys], dtype=np.int64)
    taken = set(pool_keys)
    pc_keep = [pc[j] for k, j in first.items() if k not in taken]
    payload = [(0, POOL.smiles.values[i]) if POOL.smiles.values[i] else (1, POOL.inchi.values[i]) for i in pidx]
    payload += [(0, bytes(PC_SMI[PC_OFF[i]:PC_OFF[i + 1]]).decode()) for i in pc_keep]
    res = pmap(fp_worker, payload)
    rows = [j for j, r in enumerate(res) if r is not None]
    n_pool = len(pidx)
    pool_i = np.array([pidx[j] if j < n_pool else -1 for j in rows], dtype=int)
    tier = np.array([pool_tier[j] if j < n_pool else pc_keep[j - n_pool] for j in rows], dtype=np.int64)
    mass = np.array([POOL_MASS[pidx[j]] if j < n_pool else PC_MASS[pc_keep[j - n_pool]] for j in rows])
    return dict(pool_idx=pool_i, tier=tier, mass=mass, fps=[np.frombuffer(res[j][0], np.uint8) for j in rows],
                smi=[res[j][1] for j in rows])

def documentation(tier):
    """PubChem documentation counts of the candidates' tier rows (zero when a structure is not in the tier)."""
    ok = tier >= 0
    t = np.where(ok, tier, 0)
    f = {'in_pc': ok.astype(np.int8)}
    for n, a in DOC.items():
        v = a[t].astype(np.float32)
        if n in ('n_depositors', 'n_vendors', 'lotus_refs'): v = np.log1p(v)
        f['doc_' + n] = np.where(ok, v, 0.0)
    f['doc_pop'] = f['doc_lsid'] + f['doc_lpmid']
    return f

from contextlib import contextmanager
TIMES = {}

@contextmanager
def timed(name):
    t = time.time(); yield
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - t

def candidate_table(Q, units, mol_id, truth=None, logits=None, offset_ppm=0.0):
    M = float(np.median(Q.nm[units])) / (1 + offset_ppm * 1e-6)     # measured mass carries a systematic error
    with timed('candidates'): C = candidates(M)
    pi = C['pool_idx']; n = len(pi)
    if n == 0: return None
    keys = np.where(pi >= 0, POOL.inchikey14.values[np.maximum(pi, 0)], '')
    with timed('spectral search'): best, direct = spectral_search(Q, units)
    with timed('documentation'): doc = documentation(C['tier'])
    nq = len(units)
    f = {'d_max': np.array([max(direct.get(k, [0])) for k in keys]),
         'd_mean': np.array([sum(direct.get(k, [])) / nq for k in keys]),
         'n_lib': np.array([LIB_COUNT.get(k, 0) for k in keys]),
         'ppm': (C['mass'] - M) / M * 1e6,
         'coco': np.where(pi >= 0, POOL.coco.values[np.maximum(pi, 0)], False).astype(np.int8),
         'mass': np.full(n, M), 'n_cand': np.full(n, n), 'n_units': np.full(n, nq), **doc}
    Fc = unpack(C['fps'])
    if logits is not None and mol_id in logits:
        outs = logits[mol_id]
        f['nn_ll'], f['nn_ll3'], f['nn_cos'], f['nn_tani'] = fp_scores(Fc, np.mean([o[0] for o in outs], axis=0))
        with timed('embedding'): f['cs'] = np.mean([embed_candidates(net, Fc) @ o[1] for (net, _), o in zip(NETS, outs)], axis=0)
    analogs = sorted(best.items(), key=lambda x: -x[1][0])[:N_ANALOGS + 1]
    analogs = [(k, s, sh) for k, (s, sh) in analogs if k in K2I]
    if analogs:
        a_keys = np.array([k for k, _, _ in analogs])
        a_sim = np.array([s for _, s, _ in analogs]); a_shift = np.array([sh for _, _, sh in analogs])
        T = tanimoto(Fc, unpack([get_fp(K2I[k]) for k in a_keys]))
        self_hit = keys[:, None] == a_keys[None, :]
        T[self_hit] = 0                                  # a candidate never explains itself
        W = a_sim[None, :]
        for p in (2, 4):
            f[f'prop_max{p}'] = (W ** p * T).max(1)
            f[f'prop_avg{p}'] = (W ** p * T).sum(1) / (W ** p).sum()
        best_other = np.where(self_hit, -1, W).argmax(1)
        f['t_top1'] = T[np.arange(n), best_other]
        f['s_top1'] = a_sim[best_other]
        f['t_max10'] = T[:, :10].max(1)
        f['t_max_shift0'] = np.where(np.abs(a_shift[None, :]) < 0.05, T, 0).max(1)
    else:
        for c in ('prop_max2', 'prop_avg2', 'prop_max4', 'prop_avg4', 't_top1', 's_top1', 't_max10', 't_max_shift0'):
            f[c] = np.zeros(n)
    df = pd.DataFrame(f)
    for c in ('d_max', 'prop_max4', 'prop_avg4', 't_top1', 'nn_ll3', 'nn_cos', 'cs', 'doc_pop'):
        if c not in df: continue
        df[c + '_rel'] = df[c] - df[c].max()
        df[c + '_rk'] = df[c].rank(ascending=False, method='min')
    df['a_top'] = a_sim[0] if analogs else 0.0
    df['smi'] = C['smi']
    df['mol'] = mol_id
    df['y'] = (keys == truth).astype(np.int8) if truth is not None else 0
    # stage 1: keep the strongest candidates of every evidence channel, plus anything with library or COCONUT support
    top = np.zeros(n, bool)
    for c in ('cs', 'nn_ll3', 'prop_max4', 'prop_avg4', 't_top1', 'd_max', 'doc_pop'):
        if c in df: top[np.argsort(-df[c].values, kind='stable')[:TOP_PER_CHANNEL]] = True
    top |= (df.d_max.values > 0.2) | (df.coco.values == 1)
    df = df[top].reset_index(drop=True)
    # fragment explanation is costly, so only the best candidates by average channel rank get it
    chans = [c for c in ('cs', 'nn_ll3', 'prop_max4', 'd_max', 't_top1') if c in df]
    order = np.argsort(np.mean([df[c].rank(ascending=False).values for c in chans], axis=0))[:MF_K]
    mf = np.full(len(df), np.nan)
    with timed('fragments'):
        for i in order: mf[i] = fragment_score(df.smi.values[i], Q, units)
    df['mf'] = mf
    df['mf_rel'] = mf - np.nanmax(mf) if np.isfinite(mf).any() else np.nan
    df['mf_rk'] = df.mf.rank(ascending=False, method='min')
    return df

# %% [markdown]
# ## Query units
# %%
def query_units(rows, mol_ids, adducts, src, nm):
    uoff, order, ukeys, uad = group_units(rows, mol_ids, adducts)
    unm = np.array([nm[order[uoff[u]:uoff[u + 1]]].mean() for u in range(len(ukeys))])
    Q = Units(ukeys, uad, unm, uoff, order, src, MAXSPEC=16)
    by_mol = {}
    for u, k in enumerate(ukeys): by_mol.setdefault(k, []).append(u)
    return Q, by_mol

qr = HOLD_ROWS[meta.precursor_error_ppm.abs().fillna(0).values[HOLD_ROWS] < 10]
VQ, VMOL = query_units(qr, meta.inchikey14.values[qr], meta.ad.values[qr], (OFF, PMZ, PIT, PREC), meta.nm.values)
log(f'validation queries: {len(VMOL):,} molecules, {len(VQ.key):,} query units')

# %%
def run_queries(Q, by_mol, offset_ppm, truth_fn=lambda k: None, logits=None, every=200):
    out = []
    for i, (mol, units) in enumerate(by_mol.items()):
        df = candidate_table(Q, units, mol, truth_fn(mol), logits, offset_ppm)
        if df is not None: out.append(df)
        if i % every == 0: log(f'  {i}/{len(by_mol)}')
    log('time per stage: ' + ', '.join(f'{k} {v:.0f}s' for k, v in TIMES.items()))
    TIMES.clear()
    return pd.concat(out, ignore_index=True)

VLOGITS = None
if NETS:
    VLOGITS = molecule_outputs(qr, meta.inchikey14.values[qr], (OFF, PMZ, PIT, PREC), meta.ce.values, meta.nce.values, meta.adduct.values)
    log(f'network outputs for {len(VLOGITS):,} validation molecules')
err = meta.precursor_error_ppm.values[qr]
VAL_OFFSET = float(np.nanmean(err))
log(f'validation precursor error: mean {VAL_OFFSET:.2f} ppm, std {np.nanstd(err):.2f}, missing {np.isnan(err).mean():.2f}')
VAL = run_queries(VQ, VMOL, VAL_OFFSET, truth_fn=lambda k: k, logits=VLOGITS)
log(f'validation candidate rows {len(VAL):,}; truth kept after stage 1 for {VAL.groupby("mol").y.max().mean():.3f}; '
    f'median candidates kept {VAL.groupby("mol").size().median():.0f}')
