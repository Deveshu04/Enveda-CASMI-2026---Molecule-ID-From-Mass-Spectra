"""Provenance: original.

MIST's fingerprint encoder (Goldman et al. 2023; the architecture FRIGID conditions on) retrained on the competition's training spectra:
python mist_train.py <config.json>. The loss is MIST's: cosine to the fingerprint plus a weighted cosine at each coarser refinement level.
A training item is a molecule with one adduct and up to four of its spectra, merged as at inference. Hold-out structures are scored
per group by the Tanimoto of the thresholded fingerprint to the truth, with the released encoders as the reference.
With `final` every structure trains and the given `threshold` is saved, with `np_share` of the batches from the natural-product examples.
With `decoys` in the config, InfoNCE on the same cosine also pushes the truth above that many structures of its formula (training structures
and PubChem decoys from mist_decoys.py), and the mean reciprocal rank of hold-out structures among those decoys chooses the checkpoint.
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg
from mist_data import merge, collate

T0 = time.time()
cfg = json.load(open(sys.argv[1]))
fg.bootstrap()
import torch
import torch.nn.functional as F
from mist.models import SpectraEncoderGrowing

D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
mols = pd.read_parquet(f'{D}/mols.parquet')
if cfg.get('final'):                   # every structure trains, the natural-product examples at their own share
    mols['group'] = np.where(mols.group == 'np', 'np_train', 'train')
load = lambda name: np.load(f'{D}/{name}.npy')
fp_all, root_all, spec_start, peak_form, peak_int, spec_order = (load(n) for n in ('fp', 'root', 'spec_start', 'peak_form', 'peak_int', 'spec_order'))
group_start, group_mol, group_ion = (load(n) for n in ('group_start', 'group_mol', 'group_ion'))
print(f'data {time.time() - T0:.0f}s: {len(mols)} molecules, {len(group_mol)} groups, {len(peak_int)} peaks', flush=True)
THRESHOLDS = (0.1, 0.15, 0.187, 0.25, 0.3, 0.4, 0.5)
POSITIVE = {0, 1, 2, 3, 4}
NP_LIKE = ('np', 'riken', 'msdial', 'spectraverse')


def item(g, rng, peaks):
    s, n = group_start[g], group_start[g + 1] - group_start[g]
    ids = spec_order[s:s + n]
    if rng is not None and n > 1:
        ids = rng.choice(ids, rng.integers(1, min(n, 4) + 1), replace=False)
    forms, ints = merge([peak_form[spec_start[i]:spec_start[i + 1]] for i in ids], [peak_int[spec_start[i]:spec_start[i + 1]] for i in ids], peaks, rng)
    return forms, ints, group_ion[g], root_all[group_mol[g]]


in_train = mols.group.isin(['train', 'np_train']).values[group_mol]
enveda = mols.enveda_only.values[group_mol]
train_groups = np.flatnonzero(in_train)
np_train = (mols.group == 'np_train').values[group_mol][train_groups]
np_share = cfg.get('np_share', 0.0) if np_train.any() else 0.0
other = ~np_train & ~enveda[train_groups]
p = np.where(np_train, np_share / max(np_train.sum(), 1), np.where(enveda[train_groups], cfg['enveda_share'] / max((enveda & in_train).sum(), 1), (1 - cfg['enveda_share'] - np_share) / max(other.sum(), 1)))
CUM = np.cumsum(p / p.sum())
print(f'training groups {len(train_groups)}, of them enveda only {(enveda & in_train).sum()}', flush=True)


def decoy_pools():
    """formula -> packed fingerprints of training structures and PubChem decoys with that formula."""
    X = os.path.dirname(fg.found('mist_decoys/decoy_fp.npy')[0])
    fps, start = np.load(f'{X}/decoy_fp.npy'), np.load(f'{X}/decoy_start.npy')
    pools = {f: [fps[a:b]] for f, a, b in zip(json.load(open(f'{X}/decoy_forms.json')), start[:-1], start[1:]) if b > a}
    for f, idx in pd.Series(np.flatnonzero((mols.group == 'train').values)).groupby(mols.formula.values[(mols.group == 'train').values]):
        pools.setdefault(f, []).append(fp_all[idx.values])
    return {f: np.concatenate(v) for f, v in pools.items()}


FORMULA = mols.formula.to_numpy(dtype=object)
POOLS = decoy_pools() if cfg.get('decoys') else None
if POOLS:
    print(f'decoys for {len(POOLS)} formulas, median {np.median([len(v) for v in POOLS.values()]):.0f}, {time.time() - T0:.0f}s', flush=True)


class Batches(torch.utils.data.IterableDataset):
    def __iter__(self):
        rng = np.random.default_rng(cfg['seed'] * 1000 + torch.utils.data.get_worker_info().id)
        while True:
            g = train_groups[np.minimum(np.searchsorted(CUM, rng.random(cfg['batch'])), len(CUM) - 1)]
            batch = collate([item(x, rng, cfg['peaks']) for x in g])
            batch['y'] = torch.from_numpy(np.unpackbits(fp_all[group_mol[g]], axis=1).astype(np.float32))
            if POOLS:
                d, keep = np.zeros((len(g), cfg['decoys'], fp_all.shape[1]), np.uint8), np.zeros((len(g), cfg['decoys']), bool)
                for j, m in enumerate(group_mol[g]):
                    pool = POOLS.get(FORMULA[m])
                    if pool is not None:
                        d[j] = pool[rng.integers(len(pool), size=cfg['decoys'])]
                        keep[j] = (d[j] != fp_all[m]).any(1)
                batch['decoys'], batch['keep'] = torch.from_numpy(d), torch.from_numpy(keep)
            yield batch


def holdout_sets():
    """group -> (first positive and first negative adduct group of each hold-out molecule, in the slot order)."""
    sets = {}
    for name, sub in pd.DataFrame({'g': np.arange(len(group_mol)), 'm': group_mol, 'i': group_ion, 'group': mols.group.values[group_mol]}).groupby('group'):
        if name == 'train':
            continue
        pos = sub[sub.i.isin(POSITIVE)].groupby('m').g.first().values
        neg = sub[~sub.i.isin(POSITIVE)].groupby('m').g.last().values
        sets[name] = dict(pos=pos, neg=neg)
    return sets


HOLD = holdout_sets()


def predict(model, dev, gs, peaks, bs=128):
    probs = []
    for i in range(0, len(gs), bs):
        b = collate([item(x, None, peaks) for x in gs[i:i + bs]])
        probs.append(model({k: v.to(dev) for k, v in b.items()})[0].float().cpu().numpy())
    return np.concatenate(probs)


@torch.no_grad()
def decoy_mrr(model, dev, peaks):
    """{group: mean reciprocal rank of the truth among the decoys of its formula}, positive spectra."""
    model.eval()
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    out = {}
    for name, sets in HOLD.items():
        gs, rr = sets['pos'], []
        if not len(gs):
            continue
        for g, p in zip(gs, unit(predict(model, dev, gs, peaks))):
            truth = fp_all[group_mol[g]]
            pool = POOLS.get(FORMULA[group_mol[g]])
            pool = pool[(pool != truth).any(1)] if pool is not None else truth[None]
            rr.append(1 / (1 + int((unit(np.unpackbits(pool, axis=1).astype(np.float32)) @ p > unit(np.unpackbits(truth).astype(np.float32)) @ p).sum())))
        out[name] = float(np.mean(rr))
    model.train()
    return out


@torch.no_grad()
def evaluate(model, dev, peaks, signs=('pos', 'neg')):
    """{group/sign: mean Tanimoto per threshold}"""
    model.eval()
    out = {}
    for name, sets in HOLD.items():
        for sign in signs:
            gs = sets[sign]
            if not len(gs):
                continue
            probs = predict(model, dev, gs, peaks)
            truth = np.unpackbits(fp_all[group_mol[gs]], axis=1).astype(bool)
            row = []
            for t in THRESHOLDS:
                pred = probs >= t
                row.append(float(((pred & truth).sum(1) / np.maximum((pred | truth).sum(1), 1)).mean()))
            out[f'{name}/{sign}'] = row
    model.train()
    return out


def summary(res):
    """Best threshold over the natural-product-like groups, the score there, and a compact per-group line."""
    keys = [f'{g}/pos' for g in NP_LIKE if f'{g}/pos' in res]
    mean = np.mean([res[k] for k in keys], 0)
    j = int(mean.argmax())
    line = ' '.join(f'{k} {v[j]:.3f}' for k, v in sorted(res.items()))
    return float(mean[j]), THRESHOLDS[j], line


def report(model, dev, peaks):
    """(score that chooses the checkpoint, threshold, line)"""
    if cfg.get('final'):
        return time.time(), cfg['threshold'], 'final run on every structure, nothing held out'
    score, thr, line = summary(evaluate(model, dev, peaks))
    if POOLS:
        mrr = decoy_mrr(model, dev, peaks)
        line = f"tanimoto {score:.4f} | {line} | decoy mrr " + ' '.join(f'{k} {v:.3f}' for k, v in sorted(mrr.items()))
        score = float(np.mean(list(mrr.values())))
    return score, thr, line


def build(hidden, magma, layers, dropout):
    return SpectraEncoderGrowing(hidden_size=hidden, magma_modulo=magma, peak_attn_layers=layers, num_heads=8, spectra_dropout=dropout, output_size=4096, form_embedder='pos-cos',
                                 set_pooling='cls', refine_layers=4, pairwise_featurization=True, embed_instrument=False, inten_transform='float', inten_prob=0.0, remove_prob=0.0,
                                 cls_type='ms1', spec_features='peakformula', mol_features='fingerprint', top_layers=1, max_peaks=None)


dev = 'cuda'
if cfg.get('baseline'):
    for e in ('msg', 'canopus'):
        enc = fg.load_encoder(fg.found(f'mist_{e}.pt')[0], dev)
        for peaks in (10, 30):
            print(f'baseline {e} peaks {peaks}:', summary(evaluate(enc, dev, peaks, ('pos',))), flush=True)
        del enc
if cfg.get('init'):
    released = fg.load_encoder(fg.found(f"mist_{cfg['init']}.pt")[0], 'cpu')
    sd = released.state_dict()
    layers = 1 + max(int(k.split('peak_attn_layers.')[1].split('.')[0]) for k in sd if 'peak_attn_layers.' in k)
    model = build(sd['spectra_encoder.1.0.weight'].shape[1], sd['spectra_encoder.1.0.weight'].shape[0], layers, cfg['dropout'])
    model.load_state_dict(sd)
else:
    layers = cfg['layers']
    model = build(cfg['hidden'], 512, layers, cfg['dropout'])
model = model.to(dev).train()
print(f"model {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M parameters, hidden {model.spectra_encoder[0].hidden_size}, layers {layers}", flush=True)

opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=cfg['lr'], weight_decay=cfg.get('wd', 1e-6))
scaler = torch.amp.GradScaler('cuda', enabled=cfg['amp'])
loader = torch.utils.data.DataLoader(Batches(), batch_size=None, num_workers=cfg['workers'], pin_memory=True, prefetch_factor=4, persistent_workers=True)
best, step, seen, t_log, losses = -1.0, 0, 0, time.time(), []
cos = lambda a, b: (1 - F.cosine_similarity(a, b, dim=-1)).mean()
BITS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev)


def nce(pred, y, decoys, keep):
    """InfoNCE of the cosine: the truth against the decoys of its formula."""
    d = ((decoys[..., None] & BITS) > 0).float().flatten(2)
    p = F.normalize(pred, dim=-1)
    neg = (d @ p[..., None])[..., 0] / d.sum(-1).clamp(min=1).sqrt()
    logits = torch.cat([(p * F.normalize(y, dim=-1)).sum(-1, keepdim=True), neg.masked_fill(~keep, -10.0)], 1) / cfg['tau']
    return F.cross_entropy(logits, torch.zeros(len(p), dtype=torch.long, device=dev))


budget, t_train, t_eval = cfg['budget'], time.time(), time.time()
for batch in loader:
    elapsed = time.time() - T0
    if elapsed > budget:
        break
    lr = cfg['lr'] * min(1.0, (step + 1) / cfg['warmup']) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(elapsed / budget, 1.0))))
    for g in opt.param_groups:
        g['lr'] = lr
    batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
    y, decoys, keep = batch.pop('y'), batch.pop('decoys', None), batch.pop('keep', None)
    with torch.autocast('cuda', dtype=torch.float16, enabled=cfg['amp']):
        pred, aux = model(batch)
    pred = pred.float()
    loss = cos(pred, y)
    for q in aux['int_preds']:
        f = y.shape[-1] // q.shape[-1]
        loss = loss + cfg['aux'] * cos(q.float(), F.max_pool1d(y[:, None], f, f)[:, 0])
    if decoys is not None:
        loss = loss + cfg['nce'] * nce(pred, y, decoys, keep)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    scaler.step(opt)
    scaler.update()
    step += 1; seen += len(y); losses.append(float(loss))
    if step % cfg['log_every'] == 0:
        print(f'{elapsed:.0f}s step {step} loss {np.mean(losses):.4f} lr {lr:.2e} {seen / (time.time() - t_train):.0f} items/s, {seen / max(len(train_groups), 1):.2f} passes', flush=True)
        losses = []
    if time.time() - t_eval > cfg['eval_secs'] or step == 200:
        t_eval = time.time()
        score, thr, line = report(model, dev, cfg['peaks'])
        print(f'EVAL {elapsed:.0f}s step {step} score {score:.4f} threshold {thr} | {line}', flush=True)
        state = dict(state_dict=model.state_dict(), cfg=cfg, step=step, score=score, threshold=thr)
        if score > best:
            best = score
            torch.save(state, f"{fg.WORK}/mist_{cfg['name']}.pt")
        torch.save(state, f"/tmp/mist_{cfg['name']}_last.pt")
score, thr, line = report(model, dev, cfg['peaks'])
print(f'FINAL step {step} score {score:.4f} threshold {thr} | {line}; best {best:.4f}', flush=True)
if score > best:
    torch.save(dict(state_dict=model.state_dict(), cfg=cfg, step=step, score=score, threshold=thr), f"{fg.WORK}/mist_{cfg['name']}.pt")
print('done', flush=True)
os._exit(0)
