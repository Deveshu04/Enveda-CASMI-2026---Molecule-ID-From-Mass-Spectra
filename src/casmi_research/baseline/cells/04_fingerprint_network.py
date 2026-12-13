# Provenance: original.
# %% [markdown]
# ## Spectrum → fingerprint network
#
# A transformer over peaks (m/z and neutral-loss sinusoidal features plus intensity) with one global
# token carrying precursor m/z, adduct and collision energy. It predicts the molecule's fingerprint.
# %%
import math
import torch, torch.nn as nn, torch.nn.functional as F

NPEAK = 128

@njit(parallel=True)
def peaks_to_tokens(off, mz, it, prec):
    N = len(prec)
    OM = np.zeros((N, NPEAK), np.float32); OI = np.zeros((N, NPEAK), np.float32)
    for r in prange(N):
        a, b = off[r], off[r + 1]
        mx = 0.0
        for p in range(a, b):
            if mz[p] <= prec[r] + 1.5 and it[p] > mx: mx = it[p]
        if mx <= 0: continue
        sel = np.empty(b - a, np.int64); n = 0
        for p in range(a, b):
            if mz[p] <= prec[r] + 1.5 and it[p] >= 0.001 * mx:
                sel[n] = p; n += 1
        sel = sel[:n]
        if n > NPEAK:
            sel = sel[np.argsort(-it[sel])[:NPEAK]]
            sel = np.sort(sel)
            n = NPEAK
        for t in range(n):
            OM[r, t] = mz[sel[t]]; OI[r, t] = np.sqrt(it[sel[t]] / mx)
    return OM, OI

def mean_energy(col):
    """Mean collision energy (eV) and number of merged energies per spectrum from a list column."""
    col = col.combine_chunks()
    lens = np.diff(col.offsets.to_numpy())
    vals = col.values.to_numpy(zero_copy_only=False)
    parent = np.repeat(np.arange(len(lens)), lens)
    s = np.bincount(parent, weights=np.nan_to_num(vals), minlength=len(lens))
    ce = np.where(lens > 0, s / np.maximum(lens, 1), 0.0)
    return ce.astype(np.float32), lens.astype(np.float32)

class SinEmb(nn.Module):
    def __init__(self, dim=128, lo=-2.0, hi=3.3):
        super().__init__()
        wav = torch.pow(10.0, torch.linspace(lo, hi, dim // 2))
        self.register_buffer('inv', 2 * math.pi / wav)
    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([a.sin(), a.cos()], -1)

class FPNet(nn.Module):
    def __init__(self, n_adduct, d=384, layers=6, heads=6, drop=0.1):
        super().__init__()
        self.mz, self.nl, self.pr = SinEmb(), SinEmb(), SinEmb()
        self.peak = nn.Linear(2 * 128 + 1, d)
        self.glob = nn.Linear(128 + 3, d)
        self.adduct = nn.Embedding(n_adduct, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, 'gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Dropout(drop), nn.Linear(1024, FP_BITS))

    def forward(self, mz, it, prec, adduct, ce, feat=False):
        pad = it <= 0
        loss = (prec[:, None] - mz).clamp(min=0)
        x = self.peak(torch.cat([self.mz(mz), self.nl(loss), it.unsqueeze(-1)], -1))
        g = self.glob(torch.cat([self.pr(prec), ce], -1)) + self.adduct(adduct)
        x = torch.cat([g.unsqueeze(1), x], 1)
        pad = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
        x = self.norm(self.enc(x, src_key_padding_mask=pad))
        keep = (~pad[:, 1:]).unsqueeze(-1).to(x.dtype)
        pooled = (x[:, 1:] * keep).sum(1) / keep.sum(1).clamp(min=1)
        h = torch.cat([x[:, 0], pooled], -1)
        return h if feat else self.head(h)


class CSSM(nn.Module):
    """Spectrum tower and fingerprint tower in a shared space; the spectrum tower also predicts the fingerprint."""
    def __init__(self, n_adduct, dim=512, d=384, mol_hidden=1024, **kw):
        super().__init__()
        self.spec = FPNet(n_adduct, d=d, **kw)
        self.proj = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Linear(1024, dim))
        self.mol = nn.Sequential(nn.Linear(FP_BITS, mol_hidden), nn.GELU(), nn.LayerNorm(mol_hidden), nn.Linear(mol_hidden, dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, mz, it, prec, adduct, ce):
        h = self.spec(mz, it, prec, adduct, ce, feat=True)
        return self.spec.head(h), F.normalize(self.proj(h), dim=-1)

    def embed_mol(self, fp):
        return F.normalize(self.mol(fp), dim=-1)
