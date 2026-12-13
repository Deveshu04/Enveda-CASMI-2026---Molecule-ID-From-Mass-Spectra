"""Provenance: original.

Contrastive spectrum–structure model trained on a bundle from src/casmi_research/encoders/standalone/cells/bundle_build.py.

Every batch is a run of training structures adjacent in exact mass; each structure is also paired with the hardest
H of K PubChem decoys within 10 ppm under the current model, and the spectrum tower predicts the fingerprint as an
auxiliary task; with --merge, part of the anchors read the union of two spectra of the same structure and adduct
(top peaks by intensity). Validation ranks the true structure among its PubChem decoys within 5 ppm, per spectrum over
all validation spectra and per molecule (mean spectrum embedding) over the enveda natural-product panel molecules.
The EMA weights are evaluated; the best by --select is saved, and --patience stops a run that no longer improves.

Out-of-fold models (--folds, --fold k; folds format docs/03-contrastive-encoders.md): the structures of fold k, and with --nn-drop
the training structures within Tanimoto 0.8 of a fold-k structure, are left out, and decoys identical to a left-out
structure are never used as negatives. --inner-val selects the checkpoint on the inner clusters of the training folds.
At the end the best checkpoint scores every spectrum of fold k against its decoys within 5 ppm (<name>_oof.npz).
--decoys-host keeps the decoy fingerprints in host memory and assembles batches in a loader thread (no shared memory).
The run stops --margin-min before JOB_DEADLINE (unix seconds) and saves on SIGTERM.

    python train_cssm.py --data bundle --budget 12
    python train_cssm.py --data bundle --init bundle/cssm3.pt --name cssm4 --budget 11
    python train_cssm.py --data bundle --folds folds --fold 0 --inner-val --decoys-host --name oof_f0 --steps 40000 \\
        --d 384 --layers 6 --heads 6 --mol-hidden 1024 --batch 384
"""
import argparse, json, os, queue, signal, sys, threading
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--out', default='.'); ap.add_argument('--name', default='cssm_l')
ap.add_argument('--budget', type=float, default=12.0, help='hours, evaluation included')
ap.add_argument('--steps', type=int, default=0, help='cosine schedule length in steps (0: the time budget)')
ap.add_argument('--patience', type=int, default=0, help='evaluations without improvement before stopping (0: off)')
ap.add_argument('--select', choices=['spec', 'panel', 'mix'], default='mix', help='checkpoint metric: spectrum MRR, panel molecule MRR or their mean')
ap.add_argument('--merge', type=float, default=0.0, help='share of anchors read as a merged pair of spectra')
ap.add_argument('--d', type=int, default=512); ap.add_argument('--layers', type=int, default=8); ap.add_argument('--heads', type=int, default=8)
ap.add_argument('--mol-hidden', type=int, default=2048); ap.add_argument('--dim', type=int, default=512)
ap.add_argument('--init', help='checkpoint to continue from; its architecture replaces --d/--layers/--heads/--mol-hidden/--dim')
ap.add_argument('--resume', help='a *_last.pt of an interrupted run')
ap.add_argument('--compare', help='checkpoint evaluated once before training, as the reference')
ap.add_argument('--batch', type=int, default=256); ap.add_argument('--hard-k', type=int, default=16); ap.add_argument('--hard-h', type=int, default=2)
ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--warmup', type=int, default=2000)
ap.add_argument('--dropout', type=float, default=0.1); ap.add_argument('--peak-drop', type=float, default=0.15)
ap.add_argument('--wd', type=float, default=0.02)
ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--eval-every', type=int, default=2000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--np-weight', type=float, default=1.0, help='sampling weight of structures with spectra outside enveda-180')
ap.add_argument('--folds', help='casmi26-folds folder (folds.npz) or the .npz itself')
ap.add_argument('--fold', type=int, default=-1, help='the fold left out (needs --folds)')
ap.add_argument('--inner-val', action='store_true', help='validate on the inner clusters of the training folds (else the bundle validation structures outside the fold)')
ap.add_argument('--nn-drop', choices=['none', 'train', 'ext', 'both'], default='train', help='near-neighbour bits of the folds file that also leave a structure out')
ap.add_argument('--decoys-host', action='store_true', help='decoy fingerprints in host memory, batches from a loader thread')
ap.add_argument('--margin-min', type=float, default=15.0, help='minutes kept free before JOB_DEADLINE for the final evaluation and the OOF table')
ap.add_argument('--log-every', type=int, default=500)
ap.add_argument('--oof-limit', type=int, default=0, help='tests: OOF table of the first N structures of the fold only')
A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
STOP = []
signal.signal(signal.SIGTERM, lambda *_: STOP.append('SIGTERM'))
DEADLINE = float(os.environ.get('JOB_DEADLINE', 'inf'))
HOST = A.decoys_host
D = Bundle(A.data, dev, host=('dfp',) if HOST else (), skip=('sel', 'dl', 'instr') if HOST else ()); G = D.G
AMP = amp_dtype(dev)
assert (A.fold >= 0) == bool(A.folds), '--fold and --folds go together'


def dfp_rows(idx):
    """Packed decoy fingerprints of the decoy indices idx (numpy int64) on the device."""
    if HOST:
        return torch.from_numpy(np.take(D.host['dfp'], idx, axis=0)).to(dev)
    return G['dfp'][torch.from_numpy(idx).to(dev)]


def fp_hash(rows):
    """64-bit hash of packed fingerprint rows (torch uint8 [n, 1024]) on their device."""
    c = torch.from_numpy(np.random.default_rng(12345).integers(1, 2 ** 62, rows.shape[1] // 8)).to(rows.device)
    return (rows.contiguous().view(torch.int64) * c).sum(1)


def all_hashes(n, get, chunk=262144):
    return torch.cat([fp_hash(get(np.arange(i, min(i + chunk, n)))).to(dev) for i in range(0, n, chunk)])


BAN, FOLDINFO, held = None, {}, None
if A.folds:
    fz = np.load(A.folds if A.folds.endswith('.npz') else os.path.join(A.folds, 'folds.npz'))
    tr_ = np.flatnonzero(fz['train'])
    at = dict(zip(fz['inchikey14'][tr_].tolist(), tr_.tolist()))
    p = np.array([at.get(k, -1) for k in D.skey.tolist()])
    assert (p >= 0).all(), f'{(p < 0).sum()} bundle structures missing from the folds file'
    fold, inner = fz['fold'][p].astype(np.int64), fz['inner'][p]
    drop = np.zeros(len(p), bool)
    if A.nn_drop in ('train', 'both'): drop |= (fz['nn_drop'][p] >> A.fold) & 1 == 1
    if A.nn_drop in ('ext', 'both'): drop |= (fz['nn_drop_ext'][p] >> A.fold) & 1 == 1
    held = fold == A.fold
    val = ~held & ~drop & (inner if A.inner_val else D.is_val)
    trn = ~held & ~drop & ~val
    D.is_val = val
    v = np.maximum(D.sidx, 0)
    D.row_tr, D.row_val = D.good & trn[v], D.good & val[v]
    SH = all_hashes(len(D.smass), lambda i: G['sfp'][torch.from_numpy(i).to(dev)])
    DH = all_hashes(len(D.dmass), (lambda i: torch.from_numpy(np.ascontiguousarray(D.host['dfp'][i[0]:i[-1] + 1]))) if HOST else
                    (lambda i: G['dfp'][i[0]:i[-1] + 1]))
    BAN = torch.isin(DH, SH[torch.from_numpy(np.flatnonzero(~trn)).to(dev)])
    FOLDINFO = dict(fold=A.fold, structures_train=int(trn.sum()), structures_val=int(val.sum()), structures_fold=int(held.sum()),
                    structures_nn_dropped=int((drop & ~held).sum()), spectra_train=int(D.row_tr.sum()), spectra_val=int(D.row_val.sum()),
                    decoys_banned=int(BAN.sum()))
    log('folds', FOLDINFO)

tr_struct = np.unique(D.sidx[D.row_tr]); tr_struct = tr_struct[np.argsort(D.smass[tr_struct])]
rows_sorted = np.flatnonzero(D.row_tr); rows_sorted = rows_sorted[np.argsort(D.sidx[rows_sorted], kind='stable')]
cnt = np.bincount(D.sidx[rows_sorted], minlength=len(D.smass)); roff = np.concatenate([[0], np.cumsum(cnt)])
lo, hi = D.window(np.arange(len(D.smass)), 10)
lo = np.minimum(lo, len(D.dmass) - 1); hi = np.minimum(np.maximum(hi, lo + 1), len(D.dmass))
T = {k: torch.from_numpy(v).to(dev) for k, v in dict(order=tr_struct, rows=rows_sorted, roff=roff, cnt=cnt, lo=lo, hi=hi).items()}
log(f'training structures {len(tr_struct):,}, decoys per 10 ppm window median {np.median(hi - lo):.0f}')
public = np.zeros(len(D.smass), bool)
public[D.sidx[(D.lib != D.libs.index('enveda-180')) & (D.sidx >= 0)]] = True
W = torch.from_numpy(np.where(public[tr_struct], A.np_weight, 1.0)).float().to(dev)
log(f'structures with public-library spectra {public[tr_struct].mean():.3f} of training, sampling weight {A.np_weight}')

# validation: fixed spectra and candidate lists (truth + up to 200 decoys within 5 ppm, fingerprint duplicates removed)
rng = np.random.default_rng(0)
val_rows = np.flatnonzero(D.row_val)
np_rows = val_rows[D.lib[val_rows] == D.np_lib]
ev_rows = np.union1d(rng.choice(val_rows, min(4000, len(val_rows)), replace=False), np_rows)
sfp_np = G['sfp'].cpu().numpy()
dfp_np = D.host['dfp'] if HOST else G['dfp'].cpu().numpy()
ev_s = D.sidx[ev_rows]
ev_c = {}
for s in np.unique(ev_s):
    a, b = D.window(np.array([s]), 5); c = np.arange(a[0], b[0])
    if len(c) > 200: c = np.sort(np.random.default_rng(int(s)).choice(c, 200, replace=False))
    ev_c[s] = c[~(dfp_np[c] == sfp_np[s]).all(1)]
del sfp_np, dfp_np
uniq_d = np.unique(np.concatenate(list(ev_c.values()))); dpos = {d: i for i, d in enumerate(uniq_d)}
uniq_s = np.unique(ev_s); spos = {s: i for i, s in enumerate(uniq_s)}
ev_ci = {s: torch.tensor([dpos[d] for d in c], dtype=torch.long, device=dev) for s, c in ev_c.items()}
log(f'validation: {len(ev_rows):,} spectra ({len(np_rows):,} panel spectra, {len(np.unique(D.sidx[np_rows]))} panel molecules), '
    f'median candidates {np.median([len(c) for c in ev_c.values()]):.0f}')


def spectra(rows, drop=0.0):
    oi = G['oi'][rows].float()
    if drop > 0: oi = oi * (torch.rand_like(oi) > drop)
    ce = torch.stack([G['ce'][rows] / 100, G['nce'][rows] / 4, (G['nce'][rows] > 0).float()], 1)
    return G['om'][rows], oi, G['prec'][rows], G['ad'][rows], ce


def merged(r, r2, use, drop):
    """Spectra of rows r; where `use`, the strongest peaks of r and r2 together (same structure and adduct)."""
    om, oi, prec, ad, ce = spectra(r, drop)
    om2, oi2, _, _, ce2 = spectra(r2, drop)
    top = torch.cat([oi, oi2], 1).topk(oi.shape[1], 1).indices
    m_om, m_oi = torch.cat([om.float(), om2.float()], 1).gather(1, top), torch.cat([oi, oi2], 1).gather(1, top)
    u = use[:, None]
    return torch.where(u, m_om, om.float()), torch.where(u, m_oi, oi), prec, ad, torch.where(u, (ce + ce2) / 2, ce)


@torch.no_grad()
def embed_mols(packed, chunk=8192):
    return torch.cat([net.embed_mol(D.bits(packed[i:i + chunk])).float() for i in range(0, len(packed), chunk)])


@torch.no_grad()
def embed_decoys(idx, chunk=8192):
    return torch.cat([net.embed_mol(D.bits(dfp_rows(idx[i:i + chunk]))).float() for i in range(0, len(idx), chunk)])


@torch.no_grad()
def embed_spectra(rows, chunk=1024):
    return torch.cat([net(*spectra(torch.from_numpy(rows[i:i + chunk]).to(dev)))[1].float() for i in range(0, len(rows), chunk)])


@torch.no_grad()
def evaluate():
    net.eval()
    with torch.autocast(dev, dtype=AMP):
        zs = embed_spectra(ev_rows)
        zd = embed_decoys(uniq_d)
        zt = embed_mols(G['sfp'][torch.from_numpy(uniq_s).to(dev)])
    def rr(q, s):
        t = zt[spos[s]] @ q
        return 1.0 / (1 + (zd[ev_ci[s]] @ q > t).sum().item())
    spec_rr = np.array([rr(zs[i], s) for i, s in enumerate(ev_s)])
    is_np = np.isin(ev_rows, np_rows)
    mol_rr = [rr(F.normalize(zs[torch.from_numpy(np.flatnonzero(is_np & (ev_s == s))).to(dev)].mean(0), dim=0), s)
              for s in np.unique(ev_s[is_np])]
    net.train()
    return dict(spec_mrr=float(spec_rr.mean()), spec_top1=float((spec_rr == 1).mean()), panel_mol_mrr=float(np.mean(mol_rr)) if mol_rr else 0.0)


def score(m):
    return {'spec': m['spec_mrr'], 'panel': m['panel_mol_mrr'], 'mix': (m['spec_mrr'] + m['panel_mol_mrr']) / 2}[A.select]


@torch.no_grad()
def oof_table(chunk=1024):
    """Every good spectrum of the left-out fold: reciprocal rank of its structure among all decoys within 5 ppm (identical
    fingerprints removed), per spectrum and per structure (mean spectrum embedding)."""
    net.eval()
    rows = np.flatnonzero(D.good & held[np.maximum(D.sidx, 0)])
    rows = rows[np.argsort(D.sidx[rows], kind='stable')]
    if A.oof_limit:
        rows = rows[np.isin(D.sidx[rows], np.unique(D.sidx[rows])[:A.oof_limit])]
    structs, first, nspec = np.unique(D.sidx[rows], return_index=True, return_counts=True)
    order = np.argsort(D.smass[structs], kind='stable')
    a_all, b_all = D.window(structs, 5)
    spec_rr, spec_cos, spec_n = np.zeros(len(rows), np.float32), np.zeros(len(rows), np.float32), np.zeros(len(rows), np.int32)
    mol_rr, mol_n = np.zeros(len(structs), np.float32), np.zeros(len(structs), np.int32)
    for c0 in range(0, len(order), chunk):
        oc = order[c0:c0 + chunk]
        lo_c, hi_c = int(a_all[oc].min()), int(b_all[oc].max())
        with torch.autocast(dev, dtype=AMP):
            zd = embed_decoys(np.arange(lo_c, hi_c)) if hi_c > lo_c else torch.zeros(0, config["dim"], device=dev)
            zt = embed_mols(G['sfp'][torch.from_numpy(structs[oc]).to(dev)])
            rsel = np.concatenate([np.arange(first[i], first[i] + nspec[i]) for i in oc])
            zs = embed_spectra(rows[rsel])
        hd, ht = DH[lo_c:hi_c], SH[torch.from_numpy(structs[oc]).to(dev)]
        pos = 0
        for j, i in enumerate(oc):
            a, b = int(a_all[i]) - lo_c, int(b_all[i]) - lo_c
            keep = hd[a:b] != ht[j]
            q = zs[pos:pos + nspec[i]]
            t = q @ zt[j]
            n_better = ((q @ zd[a:b][keep].T) > t[:, None]).sum(1) if b > a else torch.zeros_like(t)
            ri = rsel[pos:pos + nspec[i]]
            spec_rr[ri], spec_cos[ri], spec_n[ri] = (1.0 / (1 + n_better)).cpu().numpy(), t.cpu().numpy(), int(keep.sum())
            m = F.normalize(q.mean(0), dim=0)
            mol_rr[i] = 1.0 / (1 + ((zd[a:b][keep] @ m) > (zt[j] @ m)).sum().item()) if b > a else 1.0
            mol_n[i] = int(keep.sum())
            pos += nspec[i]
    lib = D.lib[rows]
    summ = {}
    for name in ['all'] + list(D.libs):
        sel = np.ones(len(rows), bool) if name == 'all' else lib == D.libs.index(name)
        if sel.any():
            ms = np.isin(np.arange(len(structs)), np.unique(np.searchsorted(structs, D.sidx[rows[sel]])))
            summ[name] = dict(spectra=int(sel.sum()), spec_mrr=float(spec_rr[sel].mean()), spec_top1=float((spec_rr[sel] == 1).mean()),
                              structures=int(ms.sum()), mol_mrr=float(mol_rr[ms].mean()), mol_top1=float((mol_rr[ms] == 1).mean()))
    np.savez(Path(A.out) / f'{A.name}_oof.npz', row=rows, sidx=D.sidx[rows], lib=lib, rr=spec_rr, cos=spec_cos, n_cand=spec_n,
             mol_sidx=structs, mol_key=D.skey[structs], mol_rr=mol_rr, mol_nspec=nspec.astype(np.int32), mol_n_cand=mol_n,
             libs=np.array(D.libs, dtype=str), fold=A.fold)
    net.train()
    return summ


if A.compare:
    ref = torch.load(A.compare, map_location='cpu', weights_only=True)
    net = CSSM(len(ref['vocab']), **ref.get('config', {})).to(dev); net.load_state_dict(ref['model'])
    log(f'reference {A.compare}', {k: round(float(v), 4) for k, v in evaluate().items()})
    del ref, net

config = dict(d=A.d, layers=A.layers, heads=A.heads, mol_hidden=A.mol_hidden, dim=A.dim)
src = torch.load(A.resume or A.init, map_location='cpu', weights_only=True) if (A.resume or A.init) else None
if src is not None:
    config = src.get('config', dict(d=384, layers=6, heads=6, mol_hidden=1024, dim=512))
    assert list(src['vocab']) == D.vocab, 'adduct vocabulary differs from the bundle'
net = CSSM(len(D.vocab), drop=A.dropout, **config).to(dev)
if src is not None: net.load_state_dict(src['model'])
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd)
scaler = torch.amp.GradScaler(enabled=AMP == torch.float16)
ema = EMA(net, A.ema)
step, elapsed0, best, stale = 0, 0.0, -1.0, 0
if A.resume:
    opt.load_state_dict(src['opt']); ema.params = [p.to(dev) for p in src['ema']]
    step, elapsed0, best, stale = src['step'], src['elapsed'], src['best'], src.get('stale', 0)
del src
log(f'{A.name}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, config {config}, amp {AMP}')
history = []
if step == 0:
    m0 = evaluate(); history.append(dict(step=0, **m0))
    log('start', {k: round(float(v), 4) for k, v in m0.items()})

B, K, H = A.batch, A.hard_k, A.hard_h
BUDGET = A.budget * 3600
t_start = time.time() - elapsed0
if DEADLINE < float('inf'):
    BUDGET = min(BUDGET, DEADLINE - A.margin_min * 60 - t_start)
    log(f'JOB_DEADLINE in {(DEADLINE - time.time()) / 3600:.2f} h: time budget {BUDGET / 3600:.2f} h')
idx = torch.arange(B, device=dev)


def loader(q, seed):
    """Batches (structures, rows, decoy indices, their packed fingerprints, second rows) assembled on the host."""
    g = np.random.default_rng(seed)
    wn = W.cpu().numpy()
    while not STOP:
        if A.np_weight == 1:
            st = tr_struct[g.integers(0, len(tr_struct) - B):][:B]
        else:
            s0 = int(g.integers(0, len(tr_struct) - 2 * B)); w = wn[s0:s0 + 2 * B]
            st = tr_struct[s0 + np.sort(g.choice(2 * B, B, replace=False, p=w / w.sum()))]
        r = rows_sorted[roff[st] + (g.random(B) * cnt[st]).astype(np.int64)]
        dk = lo[st, None] + (g.random((B, K)) * (hi[st] - lo[st])[:, None]).astype(np.int64)
        r2 = rows_sorted[roff[st] + (g.random(B) * cnt[st]).astype(np.int64)]
        q.put((st, r, dk, np.take(D.host['dfp'], dk.ravel(), axis=0), r2))


if HOST:
    LQ = queue.Queue(maxsize=6)
    for i in range(2):
        threading.Thread(target=loader, args=(LQ, A.seed * 100 + step + i), daemon=True).start()
t_log, s_log = time.time(), step
while time.time() - t_start < BUDGET and (not A.steps or step < A.steps) and (not A.patience or stale < A.patience) and not STOP:
    prog = max((time.time() - t_start) / BUDGET, step / A.steps if A.steps else 0.0)
    for g_ in opt.param_groups: g_['lr'] = cosine_lr(A.lr, step, prog, 1.0, A.warmup)
    if HOST:
        st, r, dk, fk, r2 = (torch.from_numpy(x).to(dev) for x in LQ.get())
        fk = fk.view(B, K, -1)
    else:
        if A.np_weight == 1:
            st = T['order'][torch.randint(0, len(T['order']) - B, (1,)).item():][:B]
        else:                                                        # B of a 2B mass window, weighted
            s0 = torch.randint(0, len(T['order']) - 2 * B, (1,)).item()
            st = T['order'][s0 + torch.multinomial(W[s0:s0 + 2 * B], B).sort().values]
        r = T['rows'][T['roff'][st] + (torch.rand(B, device=dev) * T['cnt'][st]).long()]
        dk = T['lo'][st, None] + (torch.rand(B, K, device=dev) * (T['hi'][st] - T['lo'][st])[:, None]).long()
        fk = G['dfp'][dk]
        if A.merge > 0:
            r2 = T['rows'][T['roff'][st] + (torch.rand(B, device=dev) * T['cnt'][st]).long()]
    if A.merge > 0:
        use = (torch.rand(B, device=dev) < A.merge) & (r2 != r) & (G['ad'][r2] == G['ad'][r])
        inp = merged(r, r2, use, A.peak_drop)
    else:
        inp = spectra(r, drop=A.peak_drop)
    with torch.autocast(dev, dtype=AMP):
        lg, zs = net(*inp)
        with torch.no_grad():
            zk = net.embed_mol(D.bits(fk.flatten(0, 1))).view(B, K, -1)
            same = (fk == G['sfp'][st][:, None]).all(-1)
            if BAN is not None: same = same | BAN[dk]
            hard = (zk.float() @ zs.detach().float()[:, :, None]).squeeze(-1).masked_fill(same, -1e4).topk(H, 1).indices
            fd = fk.gather(1, hard[:, :, None].expand(-1, -1, fk.shape[-1]))
            dup = same.gather(1, hard)
        zm = net.embed_mol(torch.cat([D.bits(G['sfp'][st]), D.bits(fd.flatten(0, 1))]))
        sim = (zs @ zm.T).float() * net.log_scale.exp().clamp(max=100)
        own = B + idx[:, None] * H + torch.arange(H, device=dev)[None, :]
        sim[idx[:, None], own] = sim[idx[:, None], own].masked_fill(dup, -1e4)
        loss_c = F.cross_entropy(sim, idx) + F.cross_entropy(sim[:, :B].T, idx)
        loss_f = F.binary_cross_entropy_with_logits(lg.float(), D.bits(G['sfp'][st]))
        loss = loss_c + 5 * loss_f
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss): continue
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); ema.update(net); step += 1
    if step % A.log_every == 0:
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else 0
        log(f'step {step} {(step - s_log) / (time.time() - t_log):.2f} steps/s, peak GPU {mem:.2f} GiB allocated'
            + (f', loader queue {LQ.qsize()}' if HOST else ''))
        t_log, s_log = time.time(), step
    if step % A.eval_every == 0:
        ck = {'vocab': D.vocab, 'step': step, 'config': config, **({'fold': A.fold} if A.folds else {})}
        ema.swap(net); m = evaluate(); history.append(dict(step=step, **m))
        if score(m) > best + 1e-4:
            best, stale = score(m), 0
            torch.save({**ck, 'model': net.state_dict(), 'val': m}, Path(A.out) / f'{A.name}.pt')
        else:
            stale += 1
        ema.swap(net)
        log(f'step {step} loss_c {loss_c.item():.3f} loss_fp {loss_f.item():.4f} lr {opt.param_groups[0]["lr"]:.2e} |',
            ' '.join(f'{k} {v:.4f}' for k, v in m.items()))
        torch.save({**ck, 'model': net.state_dict(), 'ema': ema.params, 'opt': opt.state_dict(),
                    'elapsed': time.time() - t_start, 'best': best, 'stale': stale}, Path(A.out) / f'{A.name}_last.pt')
hours = (time.time() - t_start) / 3600
STOP.append('loop end')
log(f'stopped at step {step} after {hours:.2f} h ({STOP[0]}); best {A.select} {best:.4f}')
ck = {'vocab': D.vocab, 'step': step, 'config': config, **({'fold': A.fold} if A.folds else {})}
if step % A.eval_every and STOP[0] != 'SIGTERM':
    ema.swap(net); m = evaluate(); history.append(dict(step=step, **m))
    if score(m) > best + 1e-4:
        best = score(m)
        torch.save({**ck, 'model': net.state_dict(), 'val': m}, Path(A.out) / f'{A.name}.pt')
    ema.swap(net)
    log(f'final step {step} |', ' '.join(f'{k} {v:.4f}' for k, v in m.items()))
summary = dict(name=A.name, args=vars(A), config=config, folds=FOLDINFO, steps=step, hours=round(hours, 3), stop=STOP[0], best=best,
               history=history, peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev == 'cuda' else 0,
               peak_gpu_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 3) if dev == 'cuda' else 0)
have = (Path(A.out) / f'{A.name}.pt').exists()
if A.folds and have and STOP[0] != 'SIGTERM':
    bestck = torch.load(Path(A.out) / f'{A.name}.pt', map_location=dev, weights_only=True)
    net.load_state_dict(bestck['model'])
    t0 = time.time()
    summary['oof'] = oof_table()
    summary['oof_minutes'] = round((time.time() - t0) / 60, 2)
    log('oof', json.dumps(summary['oof']))
    (Path(A.out) / f'{A.name}_last.pt').unlink(missing_ok=True)
json.dump(summary, open(Path(A.out) / f'{A.name}.json', 'w'), indent=1)
sys.exit(0 if have else 1)
