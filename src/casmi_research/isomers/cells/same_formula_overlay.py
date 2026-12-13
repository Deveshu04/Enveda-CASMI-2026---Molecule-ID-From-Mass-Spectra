# Provenance: original.
# %% [markdown]
# ## Same-formula overlay for unseen structures (ours)
#
# Our models score structures from their training library about 0.3–0.45 SD above unseen structures of the same
# formula (held-out molecules, `src/casmi_research/encoders/analysis/train_offset.py`), so they cannot rank the two kinds against each other. In lists
# without a strong library match (`library_max < OV_TAU`), training-library candidates keep their slots; within each
# formula group, the other candidates are re-sorted over their own slots by `-log(position) + OV_ALPHA · Δcs / σ`, with
# Δcs the contrastive score minus the group mean and σ the within-list SD of the scores pooled over all lists. With
# `OV_SEEN > 0` training-library candidates of a formula are also re-sorted over their own slots, by MIST scores alone:
# the offset does not apply when every structure compared was seen in training.
#
# With `OV_NET > 0` the test molecules also inform each other. Two molecules are linked when a pair of their spectra
# (same ionization mode) reaches a modified cosine of 0.7 over at least 6 matched peaks. Each molecule's likely
# structures are its list weighted by softmax(2 · fused score); a candidate's network score is its highest expected
# Morgan Tanimoto to a linked molecule's structure. The weights are refined once with the network term, which then
# enters the fused score as `OV_NET · Δnet / σ_net`. Any
# failure keeps the submitted file.
# %%
OV_ALPHA, OV_TAU, OV_NET = 0.5, 0.9, 0.0
OV_MIST = 0.0
OV_SEEN = 0.0
OV_MS = globals().get('OV_MS', {})


def _peaks(mz, it, prec, npeak=60):
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    keep = mz < prec - 1.5
    mz, it = mz[keep], it[keep]
    top = np.argsort(-it)[:npeak]
    mz, it = mz[top], np.sqrt(it[top])
    o = np.argsort(mz)
    return mz[o], (it / max(np.linalg.norm(it), 1e-12))[o]


@njit
def _mod_cos(mz1, it1, p1, mz2, it2, p2, tol):
    d = p1 - p2
    n1, n2 = len(mz1), len(mz2)
    sc = np.empty(n1 * n2); ii = np.empty(n1 * n2, np.int64); jj = np.empty(n1 * n2, np.int64)
    k = 0
    for i in range(n1):
        for j in range(n2):
            dm = mz1[i] - mz2[j]
            if abs(dm) <= tol or abs(dm - d) <= tol:
                sc[k] = it1[i] * it2[j]; ii[k] = i; jj[k] = j; k += 1
    u1 = np.zeros(n1, np.bool_); u2 = np.zeros(n2, np.bool_)
    s, m = 0.0, 0
    for o in np.argsort(-sc[:k]):
        if not u1[ii[o]] and not u2[jj[o]]:
            u1[ii[o]] = True; u2[jj[o]] = True; s += sc[o]; m += 1
    return s, m


@njit(parallel=True)
def _all_pairs(off, MZ, IT, P, tol):
    n = len(off) - 1
    S = np.zeros((n, n)); M = np.zeros((n, n), np.int64)
    for a in prange(n):
        for b in range(a + 1, n):
            s, m = _mod_cos(MZ[off[a]:off[a + 1]], IT[off[a]:off[a + 1]], P[a], MZ[off[b]:off[b + 1]], IT[off[b]:off[b + 1]], P[b], tol)
            S[a, b] = S[b, a] = s; M[a, b] = M[b, a] = m
    return S, M


def test_links(test, cos_min=0.7, matched_min=6, tol=0.01):
    """molecule -> linked molecules, from every pair of spectra of different molecules in the same ionization mode."""
    links = {}
    for _, g in test.groupby('ionization_mode'):
        sp = [_peaks(a, b, p) for a, b, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
        off = np.cumsum([0] + [len(m) for m, _ in sp])
        S, M = _all_pairs(off, np.concatenate([m for m, _ in sp]), np.concatenate([i for _, i in sp]), g.precursor_mz.values.astype(np.float64), tol)
        mol = g.molecule_id.values
        for a, b in zip(*np.nonzero((S >= cos_min) & (M >= matched_min))):
            if mol[a] != mol[b]:
                links.setdefault(mol[a], set()).add(mol[b])
    return {m: sorted(v) for m, v in links.items()}


def _z(v):
    s = v.std()
    return (v - v.mean()) / s if s > 0 else np.zeros_like(v)


def network_scores(lists, fused, links, beta, rounds=1, temp=2.0):
    """molecule -> per-candidate network score: highest expected Tanimoto to a linked molecule's structure."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = set(links) | {j for v in links.values() for j in v}
    fps = {}
    for m in mols:
        ms = [Chem.MolFromSmiles(s) for s in lists[m]]
        fps[m] = [gen.GetFingerprint(x) if x is not None else DataStructs.ExplicitBitVect(2048) for x in ms]
    sims = {(m, j): np.array([DataStructs.BulkTanimotoSimilarity(f, fps[j]) for f in fps[m]]) for m in links for j in links[m]}
    logit = {m: temp * fused[m] for m in mols}
    for _ in range(rounds + 1):
        p = {m: np.exp(v - v.max()) / np.exp(v - v.max()).sum() for m, v in logit.items()}
        net = {m: np.max([sims[m, j] @ p[j] for j in links[m]], 0) for m in links}
        logit = {m: temp * (fused[m] + beta * _z(net[m])) if m in net else temp * fused[m] for m in mols}
    return net


try:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
    train_ik = set(pd.read_parquet(COMP / 'train.parquet', columns=['inchikey14']).inchikey14.astype(str))
    every = {m: s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}
    held = set(globals().get('APEX_HITS', ()))
    lists = {m: v for m, v in every.items() if lib_max.get(m, 1.0) < OV_TAU and m not in held}
    CS = cssm_scores(str(COMP / 'test.parquet'), every if OV_NET else lists)
    sigma = float(np.sqrt(np.mean([np.var(CS[m]) for m in lists if len(lists[m]) > 1])))
    ms_var = [np.nanvar(OV_MS[m]) for m in lists if m in OV_MS and np.isfinite(OV_MS[m]).sum() > 1]
    sigma_ms = float(np.sqrt(np.mean(ms_var))) if ms_var else 1.0
    NET, sigma_net, n_linked = {}, 1.0, 0
    if OV_NET:
        fused0 = {m: -np.log1p(np.arange(len(v))) + OV_ALPHA * (CS[m] - CS[m].mean()) / sigma for m, v in every.items()}
        links = test_links(pd.read_parquet(COMP / 'test.parquet'))
        NET = network_scores(every, fused0, links, beta=OV_NET)
        n_linked = sum(m in NET for m in lists)
        if n_linked:
            sigma_net = float(np.sqrt(np.mean([np.var(NET[m]) for m in lists if m in NET])))

    def key_formula(s):
        m = Chem.MolFromSmiles(s)
        return (None, None) if m is None else (Chem.MolToInchiKey(m)[:14], CalcMolFormula(m))

    new, n_groups = [], 0
    for m, text in zip(sub.molecule_id, sub.smiles):
        smis = text.split(';')
        if m not in lists:
            new.append(text); continue
        info = [key_formula(s) for s in smis]
        groups = {}
        for i, (k, f) in enumerate(info):
            if f is not None:
                groups.setdefault((f, k in train_ik), []).append(i)
        out = list(smis)
        for (_, seen), slots in groups.items():
            if len(slots) < 2 or (seen and not OV_SEEN): continue
            fused = -np.log1p(np.array(slots))
            if not seen:
                cs = np.array([CS[m][i] for i in slots])
                fused = fused + OV_ALPHA * (cs - cs.mean()) / sigma
            weight = OV_SEEN if seen else OV_MIST
            if weight and m in OV_MS and np.isfinite(OV_MS[m][slots]).all():
                fused = fused + weight * (OV_MS[m][slots] - OV_MS[m][slots].mean()) / sigma_ms
            if m in NET and not seen:
                net = NET[m][slots]
                fused = fused + OV_NET * (net - net.mean()) / max(sigma_net, 1e-9)
            order = [slots[j] for j in np.argsort(-fused, kind='stable')]
            for slot, src in zip(slots, order):
                out[slot] = smis[src]
            n_groups += order != slots
        new.append(';'.join(out))
    sub.assign(smiles=new).to_csv(ROOT / 'submission_overlay.csv', index=False)
    well_formed(ROOT / 'submission_overlay.csv')
    shutil.copyfile(ROOT / 'submission_overlay.csv', ROOT / 'submission.csv')
    SUBMITTED = f'{SUBMITTED} + overlay {OV_ALPHA}' + (f' + network {OV_NET}' if OV_NET else '')
    print(f'overlay (alpha {OV_ALPHA}, network {OV_NET}, lib_max < {OV_TAU}, sigma {sigma:.4f}): {len(held)} lists held by external-library matches, {len(lists)} lists eligible, '
          f'{n_linked} of them linked, {n_groups} groups re-ordered, {sum(a != b for a, b in zip(new, sub.smiles))} lists changed, '
          f'{sum(a.split(";")[0] != b.split(";")[0] for a, b in zip(new, sub.smiles))} top-1 changes')
except Exception as e:
    print('overlay skipped, submitted file kept:', repr(e))
