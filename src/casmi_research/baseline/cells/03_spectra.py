# Provenance: original.
# %%
def fp_worker(payload):
    """(kind, text) -> (packed fingerprint, SMILES); kind 0 = SMILES, 1 = InChI."""
    kind, text = payload
    m = Chem.MolFromSmiles(text) if kind == 0 else Chem.MolFromInchi(text)
    if m is None: return None
    return fingerprint(m), text if kind == 0 else Chem.MolToSmiles(m)

# forked before numba starts its thread pool
WORKERS = __import__('multiprocessing').get_context('fork').Pool(os.cpu_count()) if hasattr(os, 'fork') else None

TRAIN, TEST, SAMPLE = find('train.parquet'), find('test.parquet'), find('sample_submission.csv')
DEV = os.environ.get('CASMI_DEV') == '1'          # local smoke test on a small slice

# %% [markdown]
# ## Adducts and neutral masses
# %%
H, E = 1.00782503207, 0.00054857990
PROTON = H - E
H2O = 2 * H + 15.9949146196
ADDUCT_DELTA = {                       # ion m/z = (M + delta) for z = 1
    '[M+H]+': PROTON, '[M+NH4]+': 14.0030740048 + 4 * H - E, '[M+Na]+': 22.9897692809 - E,
    '[M+K]+': 38.96370668 - E, '[M-H2O+H]+': PROTON - H2O, '[M-2H2O+H]+': PROTON - 2 * H2O,
    '[M-H]-': -PROTON, '[M-H2O-H]-': -PROTON - H2O,
    '[M+CH2O2-H]-': 12.0 + 2 * H + 2 * 15.9949146196 - PROTON, '[M+Cl]-': 34.96885268 + E,
}
ADDUCTS = list(ADDUCT_DELTA)
A2I = {a: i for i, a in enumerate(ADDUCTS)}
DELTA = np.array([ADDUCT_DELTA[a] for a in ADDUCTS])

def neutral_mass(mz, adduct_idx):
    return mz - DELTA[adduct_idx]

ELEM = dict(C=12.0, H=H, N=14.0030740048, O=15.9949146196, P=30.97376163, S=31.972071, F=18.99840322,
            Cl=34.96885268, Br=78.9183371, I=126.904473, Na=22.9897692809, K=38.96370668,
            Si=27.9769265325, B=11.0093054, Se=79.9165213, As=74.9215965, Fe=55.9349375,
            Mg=23.985041697, Ca=39.96259098, Zn=63.9291422, Cu=62.9295975, Sn=119.9022016,
            Hg=201.970643, Pt=194.964791, Li=7.01600344, Al=26.98153853, Mn=54.9380451,
            Co=58.9331950, Ni=57.9353429, Ti=47.9479463, Ge=73.9211778, Sb=120.903812,
            Te=129.906222, Au=196.966569, Ag=106.905093, Ba=137.905247, Bi=208.980399, Pb=207.976652)
_ELEM_RE = re.compile(r'([A-Z][a-z]?)(\d*)')

def formula_mass(f):
    tot = 0.0
    for el, n in _ELEM_RE.findall(f):
        m = ELEM.get(el)
        if m is None: return np.nan
        tot += m * (int(n) if n else 1)
    return tot

# %% [markdown]
# ## Spectrum kernels
#
# A spectrum is cleaned (peaks above precursor+1.5 removed, 0.5 % floor, top 100), square-root
# transformed and L2-normalised. Several spectra of one (structure, adduct) are merged into a
# consensus by averaging peaks that fall within 0.01 Da.
# %%
TOPN, MZ_TOL, FLOOR = 100, 0.02, 0.005

@njit
def merge_spectra(rows, off, mz, it, prec, maxspec):
    k = min(len(rows), maxspec)
    tot = 0
    for r in range(k):
        tot += off[rows[r] + 1] - off[rows[r]]
    pm = np.empty(tot, np.float64); pi = np.empty(tot, np.float64); n = 0
    used = 0
    for r in range(k):
        row = rows[r]; a, b = off[row], off[row + 1]
        mx = 0.0
        for p in range(a, b):
            if mz[p] <= prec[row] + 1.5 and it[p] > mx: mx = it[p]
        if mx <= 0: continue
        used += 1
        for p in range(a, b):
            if mz[p] <= prec[row] + 1.5 and it[p] >= FLOOR * mx:
                pm[n] = mz[p]; pi[n] = it[p] / mx; n += 1
    om = np.zeros(TOPN, np.float32); ov = np.zeros(TOPN, np.float32)
    if n == 0: return om, ov, 0
    o = np.argsort(pm[:n])
    gm = np.empty(n); gi = np.empty(n); g = 0
    start = pm[o[0]]; sm = 0.0; si = 0.0
    for t in range(n):
        p = o[t]
        if pm[p] - start > 0.01:
            gm[g] = sm / si; gi[g] = si / used; g += 1
            start = pm[p]; sm = 0.0; si = 0.0
        sm += pm[p] * pi[p]; si += pi[p]
    gm[g] = sm / si; gi[g] = si / used; g += 1
    keep = np.argsort(-gi[:g])[:TOPN]
    keep = np.sort(keep)
    m = len(keep)
    nrm = 0.0
    for t in range(m):
        om[t] = gm[keep[t]]; ov[t] = np.sqrt(gi[keep[t]]); nrm += ov[t] ** 2
    nrm = np.sqrt(nrm)
    for t in range(m): ov[t] /= nrm
    return om, ov, m

@njit(parallel=True)
def build_units(unit_off, order, off, mz, it, prec, maxspec):
    U = len(unit_off) - 1
    UM = np.zeros((U, TOPN), np.float32); UV = np.zeros((U, TOPN), np.float32)
    UN = np.zeros(U, np.int32)
    for u in prange(U):
        om, ov, m = merge_spectra(order[unit_off[u]:unit_off[u + 1]], off, mz, it, prec, maxspec)
        UM[u] = om; UV[u] = ov; UN[u] = m
    return UM, UV, UN

@njit
def mod_cosine(qm, qv, nq, lm, lv, nl, shift, tol):
    cap = nq * 6
    pi = np.empty(cap, np.int32); pj = np.empty(cap, np.int32); pp = np.empty(cap, np.float32)
    np_ = 0
    do_shift = abs(shift) > 2 * tol
    for i in range(nq):
        for s in range(2):
            if s == 1 and not do_shift: continue
            t = qm[i] - (shift if s == 1 else 0.0)
            j = np.searchsorted(lm[:nl], t - tol)
            while j < nl and lm[j] <= t + tol:
                if np_ < cap:
                    pi[np_] = i; pj[np_] = j; pp[np_] = qv[i] * lv[j]; np_ += 1
                j += 1
    if np_ == 0: return 0.0
    order = np.argsort(-pp[:np_])
    uq = np.zeros(nq, np.bool_); ul = np.zeros(nl, np.bool_)
    score = 0.0
    for o in order:
        i, j = pi[o], pj[o]
        if not uq[i] and not ul[j]:
            uq[i] = True; ul[j] = True; score += pp[o]
    return score

@njit(parallel=True)
def score_units(qm, qv, nq, LM, LV, LN, cand, shifts, tol):
    out = np.zeros(len(cand), np.float32)
    for k in prange(len(cand)):
        c = cand[k]
        out[k] = mod_cosine(qm, qv, nq, LM[c], LV[c], LN[c], shifts[k], tol)
    return out
