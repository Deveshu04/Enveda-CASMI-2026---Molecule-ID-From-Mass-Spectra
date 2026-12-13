"""Provenance: original.

Forward spectrum model (fingerprint + conditions -> 1 Da binned sqrt spectrum) trained on a bundle from
src/casmi_research/encoders/standalone/cells/bundle_build.py. Targets are binned from the top-128 peak tokens on the GPU. Training spectra are sampled with
timsTOF (the test instrument) up-weighted 3x. Validation ranks the true structure among its PubChem decoys within
5 ppm by cosine between predicted and observed spectra (timsTOF validation spectra, and all).

    python train_fwd.py --data bundle --budget 8 --hid 4096
"""
import argparse
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', default='.'); ap.add_argument('--name', default='fwd_l')
ap.add_argument('--budget', type=float, default=8.0, help='hours, evaluation included')
ap.add_argument('--hid', type=int, default=4096); ap.add_argument('--drop', type=float, default=0.2)
ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--warmup', type=int, default=2000)
ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--eval-every', type=int, default=4000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--compare', help='checkpoint evaluated once before training, as the reference')
A = ap.parse_args()
torch.manual_seed(A.seed)
torch.backends.cuda.matmul.allow_tf32 = True
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
D = Bundle(A.data, dev); G = D.G
AMP = amp_dtype(dev)
G['sidx'] = torch.from_numpy(D.sidx).to(dev)


def binned(rows):
    """sqrt of summed relative intensity per 1 Da bin (peaks above precursor + 0.5 dropped), max-normalised."""
    mz, it, prec = G['om'][rows], G['oi'][rows].float() ** 2, G['prec'][rows]
    j = (mz + 0.5).long().clamp(0, NBIN - 1)
    keep = (it > 0) & (mz <= prec[:, None] + 0.5) & (mz + 0.5 < NBIN)
    out = torch.zeros(len(rows), NBIN, device=dev).scatter_add_(1, j, it * keep).sqrt()
    return out / out.amax(1, keepdim=True).clamp(min=1e-9)


def conditions(rows):
    return G['prec'][rows], G['ad'][rows], G['instr'][rows], torch.stack([G['ce'][rows] / 100, G['nce'][rows] / 4], 1)


tr = np.flatnonzero(D.row_tr & (D.nce > 0))
w = torch.from_numpy(np.where(D.instr[tr] == 0, 3.0, 1.0)).float().to(dev); tr_t = torch.from_numpy(tr).to(dev)
val = np.flatnonzero(D.row_val & (D.nce > 0))
rng = np.random.default_rng(0)
ev_sets = {'timstof': rng.choice(val[D.instr[val] == 0], min(3000, (D.instr[val] == 0).sum()), replace=False),
           'all': rng.choice(val, min(3000, len(val)), replace=False)}
dfp_np, sfp_np = G['dfp'].cpu().numpy(), G['sfp'].cpu().numpy()
ev_c = {}
for s in np.unique(np.concatenate([D.sidx[v] for v in ev_sets.values()])):
    a, b = D.window(np.array([s]), 5); c = np.arange(a[0], b[0])
    if len(c) > 200: c = np.sort(np.random.default_rng(int(s)).choice(c, 200, replace=False))
    ev_c[s] = torch.from_numpy(c[~(dfp_np[c] == sfp_np[s]).all(1)]).to(dev)
del dfp_np, sfp_np
log(f'train spectra {len(tr):,} (timsTOF {(D.instr[tr] == 0).sum():,}); validation candidates median {np.median([len(c) for c in ev_c.values()]):.0f}')


@torch.no_grad()
def evaluate():
    net.eval(); out = {}
    for name, rows in ev_sets.items():
        rr = []
        for r in rows:
            s = int(D.sidx[r]); c = ev_c[s]; k = len(c) + 1
            fp = torch.cat([D.bits(G['sfp'][s:s + 1]), D.bits(G['dfp'][c])]); el = torch.cat([G['sel'][s:s + 1], G['dl'][c]])
            rt = torch.full((k,), int(r), device=dev)
            with torch.autocast(dev, dtype=AMP):
                p = net(fp, el, *conditions(rt))
            sc = torch.nan_to_num(F.cosine_similarity(p.float(), binned(rt[:1]), dim=1), nan=-1.0)
            rr.append(1.0 / (1 + (sc[1:] > sc[0]).sum().item()))
        out[f'isomer_mrr_{name}'] = float(np.mean(rr))
    net.train()
    return out


if A.compare:
    ref = torch.load(A.compare, map_location='cpu', weights_only=True)
    net = FwdNet(len(ref['vocab']), **ref.get('config', {})).to(dev); net.load_state_dict(ref['model'])
    log(f'reference {A.compare}', evaluate())
    del ref, net

config = dict(hid=A.hid)
net = FwdNet(len(D.vocab), drop=A.drop, **config).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=0.01)
scaler = torch.amp.GradScaler(enabled=AMP == torch.float16)
ema = EMA(net, A.ema)
log(f'{A.name}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, config {config}, amp {AMP}')

step, best, BUDGET, t_start = 0, -1.0, A.budget * 3600, time.time()
stream, pos = tr_t[torch.multinomial(w, 4_000_000, replacement=True)], 0
while time.time() - t_start < BUDGET:
    for g_ in opt.param_groups: g_['lr'] = cosine_lr(A.lr, step, time.time() - t_start, BUDGET, A.warmup)
    if pos + A.batch > len(stream): stream, pos = tr_t[torch.multinomial(w, 4_000_000, replacement=True)], 0
    rows = stream[pos:pos + A.batch]; pos += A.batch
    s = G['sidx'][rows]
    with torch.autocast(dev, dtype=AMP):
        p = net(D.bits(G['sfp'][s]), G['sel'][s], *conditions(rows))
        loss = 1 - F.cosine_similarity(p.float(), binned(rows), dim=1).mean()
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss): continue
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); ema.update(net); step += 1
    if step % A.eval_every == 0:
        ema.swap(net); m = evaluate()
        if m['isomer_mrr_timstof'] > best:
            best = m['isomer_mrr_timstof']
            torch.save({'model': net.state_dict(), 'vocab': D.vocab, 'step': step, 'config': config, 'val': m}, Path(A.out) / f'{A.name}.pt')
        ema.swap(net)
        log(f'step {step} loss {loss.item():.4f} lr {opt.param_groups[0]["lr"]:.2e} |', ' '.join(f'{k} {v:.4f}' for k, v in m.items()))
log('best timsTOF isomer MRR', best)
