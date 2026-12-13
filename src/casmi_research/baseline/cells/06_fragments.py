# Provenance: original.
# %% [markdown]
# ## Fragment explanation
#
# Every 1- and 2-bond cleavage of a candidate yields a fragment mass. A fragment ion may carry −2…+3
# hydrogens and the adduct's charge carrier. The score is the share of observed intensity that some fragment
# explains, with 2-bond fragments weighted lower: a candidate needing fewer cleavages is more parsimonious.
# %%
MF_TOL, MF_TWO_BOND_W = 0.005, 0.6

def mol_graph(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() > 120: return None
    am = np.array([ELEM.get(a.GetSymbol(), np.nan) + a.GetTotalNumHs() * H for a in m.GetAtoms()])
    if np.isnan(am).any(): return None
    b = np.array([(x.GetBeginAtomIdx(), x.GetEndAtomIdx()) for x in m.GetBonds()], dtype=np.int32).reshape(-1, 2)
    return am, b[:, 0].copy(), b[:, 1].copy()

@njit
def _components(n, adj_off, adj, bond_of, cut1, cut2, comp):
    comp[:] = -1
    k = 0
    stack = np.empty(n, np.int32)
    for s in range(n):
        if comp[s] >= 0: continue
        comp[s] = k; top = 0; stack[0] = s; top = 1
        while top > 0:
            top -= 1; u = stack[top]
            for e in range(adj_off[u], adj_off[u + 1]):
                if bond_of[e] == cut1 or bond_of[e] == cut2: continue
                v = adj[e]
                if comp[v] < 0:
                    comp[v] = k; stack[top] = v; top += 1
        k += 1
    return k

@njit
def fragment_masses(am, bi, bj):
    """Masses of all fragments from 1- and 2-bond cleavages, with the number of cleavages."""
    n, nb = len(am), len(bi)
    deg = np.zeros(n + 1, np.int32)
    for e in range(nb):
        deg[bi[e] + 1] += 1; deg[bj[e] + 1] += 1
    adj_off = np.cumsum(deg).astype(np.int32)
    fill = adj_off[:-1].copy()
    adj = np.empty(2 * nb, np.int32); bond_of = np.empty(2 * nb, np.int32)
    for e in range(nb):
        adj[fill[bi[e]]] = bj[e]; bond_of[fill[bi[e]]] = e; fill[bi[e]] += 1
        adj[fill[bj[e]]] = bi[e]; bond_of[fill[bj[e]]] = e; fill[bj[e]] += 1
    cap = 3 * (nb + nb * (nb - 1) // 2) + 1
    mass = np.empty(cap, np.float64); ncl = np.empty(cap, np.int8); c = 0
    comp = np.empty(n, np.int32); sums = np.empty(n, np.float64)
    for b1 in range(nb):
        for b2 in range(b1, nb):
            k = _components(n, adj_off, adj, bond_of, b1, b2 if b2 > b1 else -1, comp)
            if k < 2: continue
            sums[:k] = 0.0
            for a in range(n): sums[comp[a]] += am[a]
            for q in range(k):
                mass[c] = sums[q]; ncl[c] = 1 if b2 == b1 else 2; c += 1
    return mass[:c], ncl[:c]

@njit
def explained(frag, ncl, peaks, inten, carrier, tol, w2):
    """Weighted share of the peaks' intensity explained by any fragment ion."""
    ions = np.empty(len(frag) * 6); wt = np.empty(len(frag) * 6); c = 0
    for i in range(len(frag)):
        w = 1.0 if ncl[i] == 1 else w2
        for s in range(-2, 4):
            ions[c] = frag[i] + s * 1.00782503207 + carrier; wt[c] = w; c += 1
    o = np.argsort(ions); ions, wt = ions[o], wt[o]
    tot, hit = 0.0, 0.0
    for p in range(len(peaks)):
        tot += inten[p]
        j = np.searchsorted(ions, peaks[p] - tol)
        best = 0.0
        while j < len(ions) and ions[j] <= peaks[p] + tol:
            if wt[j] > best: best = wt[j]
            j += 1
        hit += best * inten[p]
    return hit / tot if tot > 0 else 0.0

def fragment_score(smi, Q, units):
    """Mean explained-intensity share over the molecule's query spectra (NaN if the structure cannot be parsed)."""
    g = mol_graph(smi)
    if g is None: return np.nan
    frag, ncl = fragment_masses(*g)
    vals = []
    for u in units:
        n = Q.N[u]
        mzs, v = Q.M[u][:n].astype(np.float64), Q.V[u][:n].astype(np.float64)
        keep = mzs < Q.nm[u] + DELTA[Q.ad[u]] - 1.0            # the precursor itself is always "explained"
        if keep.sum() == 0: continue
        vals.append(explained(frag, ncl, mzs[keep], v[keep] ** 2, DELTA[Q.ad[u]], MF_TOL, MF_TWO_BOND_W))
    return float(np.mean(vals)) if vals else np.nan
