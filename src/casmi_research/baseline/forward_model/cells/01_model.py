# Provenance: original.
# %% [markdown]
# ## Forward spectrum model
#
# Fingerprint, element counts, adduct, collision energy and instrument family -> binned sqrt spectrum (1 Da bins)
# in the bidirectional NEIMS form: a fragment head, a neutral-loss head aligned on the precursor, and a gate.
# %%
NBIN, NLOSS = 1200, 800
INSTR = ['timstof', 'orbitrap', 'qtof', 'other']

def instrument(s):
    s = str(s).lower()
    if 'timstof' in s or 'tims' in s: return 0
    if any(t in s for t in ('orbitrap', 'ftms', 'q exactive', 'exactive', 'itft', 'hcd')): return 1
    if 'tof' in s: return 2
    return 3

@njit(parallel=True)
def bin_spectra(off, mz, it, prec, nbin):
    """sqrt-intensity spectra on 1 Da bins (peaks above the precursor dropped), max-normalised; uint8-quantised."""
    N = len(prec)
    out = np.zeros((N, nbin), np.uint8)
    for r in prange(N):
        a, b = off[r], off[r + 1]
        acc = np.zeros(nbin, np.float32)
        for p in range(a, b):
            if mz[p] > prec[r] + 0.5: continue
            j = int(mz[p] + 0.5)
            if 0 <= j < nbin: acc[j] += it[p]
        mx = 0.0
        for j in range(nbin):
            acc[j] = np.sqrt(acc[j])
            if acc[j] > mx: mx = acc[j]
        if mx > 0:
            for j in range(nbin): out[r, j] = int(255.0 * acc[j] / mx + 0.5)
    return out

ELEMS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'Si', 'B', 'Se', 'Na', 'K']

class FwdNet(nn.Module):
    """Fingerprint + conditions -> 1 Da binned sqrt spectrum (bidirectional: fragment head, neutral-loss head, gate)."""
    def __init__(self, n_adduct, hid=2048, drop=0.2):
        super().__init__()
        self.ad = nn.Embedding(n_adduct, 64); self.ins = nn.Embedding(len(INSTR), 16)
        self.body = nn.Sequential(nn.Linear(FP_BITS + len(ELEMS) + 64 + 16 + 3, hid), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(hid, hid), nn.GELU())
        self.fwd = nn.Linear(hid, NBIN); self.rev = nn.Linear(hid, NLOSS); self.gate = nn.Linear(hid, NBIN)

    def forward(self, fp, el, prec, adduct, instr, ce):
        x = torch.cat([fp, torch.log1p(el), self.ad(adduct), self.ins(instr), ce, (prec / 1000).unsqueeze(-1)], -1)
        h = self.body(x)
        with torch.autocast('cuda', enabled=False):                   # heads and scatter in fp32: fp16 overflows here
            h = h.float()
            f = F.softplus(self.fwd(h)); r = F.softplus(self.rev(h)); g = torch.sigmoid(self.gate(h))
        # neutral loss l lands on fragment bin round(prec) - l
            pb = torch.round(prec).long().clamp(max=NBIN - 1)
            j = pb[:, None] - torch.arange(NLOSS, device=prec.device)[None, :]
            rv = torch.zeros_like(f).scatter_add_(1, j.clamp(min=0), r * (j >= 0))
            return g * f + (1 - g) * rv

def cosine_loss(p, y):
    return 1 - F.cosine_similarity(p, y, dim=1).mean()
