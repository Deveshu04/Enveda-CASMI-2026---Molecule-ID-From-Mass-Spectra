"""Provenance: original.

Models and bundle loading shared by the standalone trainers.

The model classes mirror src/casmi_research/baseline/cells/04_fingerprint_network.py and src/casmi_research/baseline/forward_model/cells/01_model.py parameter for parameter, so checkpoints load in
the Kaggle notebooks with `CSSM(len(ck['vocab']), **ck['config'])` / `FwdNet(len(ck['vocab']), **ck['config'])`.
"""
import math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

FP_BITS, NBIN, NLOSS = 4 * 2048, 1200, 800
INSTR = ['timstof', 'orbitrap', 'qtof', 'other']
ELEMS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'Si', 'B', 'Se', 'Na', 'K']
T0 = time.time()
def log(*a): print(f'[{time.time() - T0:7.0f}s]', *a, flush=True)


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


class FwdNet(nn.Module):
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
        with torch.autocast(h.device.type, enabled=False):
            h = h.float()
            f = F.softplus(self.fwd(h)); r = F.softplus(self.rev(h)); g = torch.sigmoid(self.gate(h))
            pb = torch.round(prec.float()).long().clamp(max=NBIN - 1)
            j = pb[:, None] - torch.arange(NLOSS, device=prec.device)[None, :]
            rv = torch.zeros_like(f).scatter_add_(1, j.clamp(min=0), r * (j >= 0))
            return g * f + (1 - g) * rv


class Bundle:
    """The arrays written by src/casmi_research/encoders/standalone/cells/bundle_build.py, with the per-structure and per-spectrum splits. Arrays named in `host`
    stay in host memory (numpy, in self.host) instead of the device; those in `skip` are not loaded."""
    def __init__(self, path, dev, host=(), skip=()):
        p = Path(path)
        ld = lambda n: np.load(p / f'{n}.npy')
        self.vocab = [str(v) for v in ld('names_vocab')]; self.libs = [str(v) for v in ld('names_lib')]
        self.smass, self.is_val, self.sel = ld('struct_mass'), ld('struct_is_val'), ld('struct_el')
        self.skey = ld('struct_key')
        self.dmass, self.del_ = ld('decoy_mass'), ld('decoy_el')
        self.sidx, self.good, self.instr, self.lib = ld('spec_sidx').astype(np.int64), ld('spec_good'), ld('spec_instr').astype(np.int64), ld('spec_lib')
        self.prec = ld('spec_prec'); self.ce, self.nce = ld('spec_ce'), ld('spec_nce')
        v = self.is_val[np.maximum(self.sidx, 0)]
        self.row_tr, self.row_val = self.good & ~v, self.good & v
        self.np_lib = self.libs.index('enveda-np-examples') if 'enveda-np-examples' in self.libs else -1
        t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(dev)
        src = dict(om=lambda: ld('spec_mz'), oi=lambda: ld('spec_it'), prec=lambda: self.prec, ad=lambda: ld('spec_adduct').astype(np.int64),
                   instr=lambda: self.instr, ce=lambda: self.ce, nce=lambda: self.nce, sfp=lambda: ld('struct_fp'), dfp=lambda: ld('decoy_fp'),
                   sel=lambda: self.sel, dl=lambda: self.del_)
        self.host = {k: src[k]() for k in host}
        self.G = {k: t(f()) for k, f in src.items() if k not in host and k not in skip}
        self.dev = dev
        self.bitmask = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
        log(f'bundle: {len(self.prec):,} spectra ({self.row_tr.sum():,} train, {self.row_val.sum():,} validation), '
            f'{len(self.smass):,} structures, {len(self.dmass):,} decoys')

    def bits(self, packed):
        return ((packed.unsqueeze(-1) & self.bitmask) > 0).flatten(1)[:, :FP_BITS].float()

    def window(self, s, ppm):
        """Decoy index range within ppm of the structures s (numpy)."""
        m = self.smass[s]
        return np.searchsorted(self.dmass, m * (1 - ppm * 1e-6)), np.searchsorted(self.dmass, m * (1 + ppm * 1e-6))


def amp_dtype(dev):
    """bf16 where the GPU computes it natively (compute capability 8+), else fp16 with loss scaling."""
    return torch.float16 if dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16


class EMA:
    def __init__(self, net, decay):
        self.decay, self.params = decay, [p.detach().clone() for p in net.parameters()]
    @torch.no_grad()
    def update(self, net):
        torch._foreach_lerp_(self.params, [p.detach() for p in net.parameters()], 1 - self.decay)
    @torch.no_grad()
    def swap(self, net):
        for a, p in zip(self.params, net.parameters()):
            tmp = p.detach().clone(); p.copy_(a); a.copy_(tmp)


def cosine_lr(base, step, elapsed, budget, warmup):
    return base * min(1.0, (step + 1) / warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(elapsed / budget, 1.0))))
