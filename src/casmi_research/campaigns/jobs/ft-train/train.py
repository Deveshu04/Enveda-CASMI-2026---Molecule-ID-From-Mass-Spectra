#!/usr/bin/env python
# Provenance: original.
"""ft-train: fine-tunes the ICEBERG intensity model (IntenGNN) from the stock checkpoint on timsTOF spectra, the generator fixed.

    python train.py --pkg {PKG} --site {SITE} --data {INPUTS}/casmi26-ft-data --dags {ROOT}/runs/ft-prep/dags --out <dir> [options]

Each training spectrum is paired with the stock generator's DAG of its structure at its collision energy (ft-prep). Loss as
in ms-pred (IntenGNN._common_step): 1 - cosine between the binned prediction and the binned sqrt target (ftlib.target), plus,
with --contr-k K > 0, the contrastive term of ms-pred's inten_contr stage: the entropy losses of the true structure and K
decoys against the true spectrum, a soft top-1 probability of the true one (softmax of -loss / tau), relu(-log(p + 0.5)),
weighted by --contr-w. Decoys: other training structures with the same formula, their DAGs at the same energy.
Adam, linear warm-up, gradient values clipped at 5 (as ms-pred). An epoch is --epoch-samples training spectra. Validation
before training and after every epoch: cosine loss on all validation spectra, and for the first --rank-n of them the rank of
the true structure among it and up to --rank-k fixed same-formula training structures (by entropy loss to the measured
spectrum: top-1, MRR). Selection metric: val cosine + contr-w * val contrastive. A better one writes <out>/pkg: a copy of the
stock package with ckpt/inten.pt replaced (hyper_parameters + state_dict, strict-loadable by ice_runner.load_model). No
improvement: learning rate halved; --patience epochs in a row: stop. Also stops at JOB_DEADLINE - margin or after --minutes.
"""
import argparse, copy, json, os, random, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ftlib


class Set:
    """Spectra with their DAG unit; k decoy units per item (random, or fixed per item when fixed=True)."""

    def __init__(self, dags, spec, pool, k=0, fixed=False):
        self.dags, self.spec, self.k, self.fixed = dags, spec, k, fixed
        self.u = np.array([dags.index[(key, float(c))] for key, c in zip(spec.key, spec.ce)], np.int64)
        self.pool = [pool.get((f, float(c)), ()) for f, c in zip(spec.formula, spec.ce)] if k else None

    def __len__(self):
        return len(self.u)

    def __getitem__(self, i):
        r = self.spec.iloc[i]
        dec = []
        if self.k:
            cand = [j for j in self.pool[i] if j != self.u[i]]
            rng = random.Random(i) if self.fixed else random
            dec = [self.dags.unit(j) for j in rng.sample(cand, min(self.k, len(cand)))]
        return self.dags.unit(self.u[i]), ftlib.target(r.mz, r.it), dec


def collate(items):
    units, grp, first = [], [], []
    for i, (u, _, dec) in enumerate(items):
        first.append(len(units))
        units += [u] + dec
        grp += [i] * (1 + len(dec))
    b = ftlib.collate(units, [t for _, t, _ in items])
    import torch
    b['first'], b['grp'] = torch.tensor(first), torch.tensor(grp)
    return b


def losses(model, b, dev, tau):
    """-> per-spectrum cosine loss [B], contrastive loss [B] (0 without decoys), rank of the true unit [B] (1 without decoys)."""
    import torch
    pred = ftlib.inten_forward(model, b, dev)
    targ, first, grp = b['targ'], b['first'], b['grp']
    cos = model.cos_loss(pred[first], targ)['loss']
    B, N = len(first), len(grp)
    if N == B:
        z = torch.zeros_like(cos)
        return cos, z, z + 1
    ent = model.entropy_loss(pred, targ[grp])['loss']
    pos = torch.arange(N, device=dev) - first[grp]
    pad = torch.full((B, int(pos.max()) + 1), float('inf'), device=dev)
    pad[grp, pos] = ent
    p_true = torch.softmax(-pad / tau, dim=1)[:, 0]
    has = torch.isfinite(pad[:, 1:]).any(1)
    contr = torch.relu(-torch.log(p_true + 0.5)) * has
    rank = 1 + (pad[:, 1:] < pad[:, :1]).sum(1) + 0.5 * (pad[:, 1:] == pad[:, :1]).sum(1)
    return cos, contr, rank.float()


def evaluate(model, vl, rl, dev, tau):
    import torch
    model.eval()
    out = {}
    with torch.no_grad():
        for name, loader in (('val', vl), ('rank', rl)):
            c, k, r = [], [], []
            for b in loader:
                b = ftlib.to_device(b, dev)
                x = losses(model, b, dev, tau)
                c.append(x[0]); k.append(x[1]); r.append(x[2])
            if c:
                c, k, r = torch.cat(c), torch.cat(k), torch.cat(r)
                out[name] = dict(cos=float(c.mean()), contr=float(k.mean()), top1=float((r <= 1).float().mean()), mrr=float((1 / r).mean()), n=len(c))
    model.train()
    return out


def write_pkg(pkg, out, model, hp, source, stock_wheels=''):
    """<out>/pkg in the form of the stock package (casmi26-iceberg.zip): the session's RDKit wheel in wheels/ replaced by the
    stock cp312 one as *.whl.ice when --stock-wheels holds it, so the upload installs on Kaggle as the stock package does."""
    import glob, torch
    dst = os.path.join(out, 'pkg')
    if not os.path.isdir(dst):
        shutil.copytree(pkg, dst + '.tmp', dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        cp312 = sorted(glob.glob(os.path.join(stock_wheels, 'rdkit-*-cp312-cp312-*.whl*'))) if stock_wheels else []
        if cp312:
            wd = os.path.join(dst + '.tmp', 'wheels')
            for f in os.listdir(wd):
                if f.startswith('rdkit-'):
                    os.remove(os.path.join(wd, f))
            shutil.copy(cp312[0], os.path.join(wd, os.path.basename(cp312[0]).removesuffix('.ice') + '.ice'))
        os.replace(dst + '.tmp', dst)
    sd = copy.deepcopy(model).cpu().state_dict()
    tmp = os.path.join(dst, 'ckpt', f'inten.pt.tmp{os.getpid()}')
    torch.save({'hyper_parameters': hp, 'state_dict': sd, 'source': source}, tmp)
    os.replace(tmp, os.path.join(dst, 'ckpt', 'inten.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True); ap.add_argument('--site', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--dags', required=True); ap.add_argument('--out', default=os.environ.get('JOB_OUT', 'out'))
    ap.add_argument('--init', default='', help='inten.pt to start from (default: the stock one in --pkg)')
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--wd', type=float, default=1e-7); ap.add_argument('--clip', type=float, default=5.0)
    ap.add_argument('--contr-k', type=int, default=0); ap.add_argument('--contr-w', type=float, default=1.0); ap.add_argument('--tau', type=float, default=0.05)
    ap.add_argument('--rank-n', type=int, default=1500); ap.add_argument('--rank-k', type=int, default=7)
    ap.add_argument('--epoch-samples', type=int, default=100000); ap.add_argument('--max-epochs', type=int, default=200)
    ap.add_argument('--patience', type=int, default=3); ap.add_argument('--min-delta', type=float, default=1e-4)
    ap.add_argument('--max-train', type=int, default=0); ap.add_argument('--max-val', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=0); ap.add_argument('--margin', type=float, default=600)
    ap.add_argument('--workers', type=int, default=-1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stock-wheels', default='', help='folder with the stock RDKit cp312 wheel: {BUNDLE}/rdkit')
    a = ap.parse_args()
    t_start = time.time()
    deadline = float(os.environ.get('JOB_DEADLINE', 'inf'))
    if a.minutes:
        deadline = min(deadline, t_start + a.minutes * 60)
    deadline -= a.margin
    os.makedirs(a.out, exist_ok=True)
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda' and os.environ.get('JOB_GPU_MEM_GIB') and os.environ.get('JOB_GPU_TOTAL_GIB'):
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ['JOB_GPU_MEM_GIB']) / float(os.environ['JOB_GPU_TOTAL_GIB'])))
    R, log, jm = ftlib.setup(a.pkg, a.site, dev)
    del jm
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed); random.seed(a.seed)
    from ms_pred.iceberg import inten_model
    ck = torch.load(a.init or os.path.join(a.pkg, 'ckpt', 'inten.pt'), map_location='cpu', weights_only=True)
    stock = torch.load(os.path.join(a.pkg, 'ckpt', 'inten.pt'), map_location='cpu', weights_only=True)
    hp = stock['hyper_parameters']
    model = inten_model.IntenGNN(**hp)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.to(dev).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=a.wd)
    dags = ftlib.Dags(a.dags)
    spec = ftlib.read_spectra(a.data, peaks=True)[['key', 'formula', 'ce', 'split', 'prio', 'mz', 'it']]
    spec = spec[[(k, float(c)) in dags.index for k, c in zip(spec.key, spec.ce)]]
    tr, va = spec[spec.split == 'train'], spec[spec.split == 'val']
    if a.max_train:
        tr = tr.iloc[:a.max_train]
    if a.max_val:
        va = va.iloc[:a.max_val]
    tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
    pool = {}
    for (f, c), g in tr.drop_duplicates(['key', 'ce']).groupby(['formula', 'ce']):
        pool[(f, float(c))] = [dags.index[(k, float(c))] for k in g.key]
    trs, vas, ras = Set(dags, tr, pool, a.contr_k), Set(dags, va, pool), Set(dags, va.iloc[:a.rank_n].reset_index(drop=True), pool, a.rank_k, fixed=True)
    W = a.workers if a.workers >= 0 else max(2, min(16, int(os.environ.get('JOB_CORES', os.cpu_count())) - 2))
    mk = lambda ds, bs, shuffle: torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=W, collate_fn=collate,
                                                             pin_memory=dev == 'cuda', persistent_workers=W > 0, drop_last=shuffle,
                                                             generator=torch.Generator().manual_seed(a.seed) if shuffle else None)
    tl, vl, rl = mk(trs, a.bs, True), mk(vas, a.bs, False), mk(ras, max(1, a.bs // 4), False)
    epoch_samples = a.epoch_samples or len(trs)
    metrics = open(os.path.join(a.out, 'metrics.jsonl'), 'a')

    def record(**kw):
        kw.update(t=round(time.time(), 1), minutes=round((time.time() - t_start) / 60, 2))
        metrics.write(json.dumps(kw) + '\n'); metrics.flush()
        print(json.dumps(kw), flush=True)

    score = lambda e: e['val']['cos'] + (a.contr_w * e['rank']['contr'] if a.contr_k and 'rank' in e else 0.0)
    record(event='start', dags=len(dags), train=len(trs), val=len(vas), rank=len(ras), train_structures=int(tr.key.nunique()),
           val_structures=int(va.key.nunique()), train_with_decoys=float(np.mean([len(p) > 1 for p in trs.pool])) if a.contr_k else None,
           device=torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu', loader_workers=W, args=vars(a))
    t0 = time.time()
    e0 = evaluate(model, vl, rl, dev, a.tau)
    val_seconds = time.time() - t0
    record(event='val', epoch=0, score=round(score(e0), 5), **e0, seconds=round(val_seconds, 1))
    st = dict(stock=score(e0), best=score(e0), best_epoch=0, bad=0, step=0, seen=0, epoch=0, lr=a.lr, t_ep=time.time(), l_ep=0.0, c_ep=0.0, n_ep=0, skipped=0)

    def validate():
        st['epoch'] += 1
        rate = st['n_ep'] / max(time.time() - st['t_ep'], 1e-9)
        t1 = time.time()
        e = evaluate(model, vl, rl, dev, a.tau)
        v = score(e)
        improved = v < st['best'] - a.min_delta
        record(event='val', epoch=st['epoch'], step=st['step'], samples=st['seen'], score=round(v, 5), **e,
               train_cos=round(st['l_ep'] / max(st['n_ep'], 1), 5), train_contr=round(st['c_ep'] / max(st['n_ep'], 1), 5), lr=st['lr'],
               train_per_s=round(rate, 1), val_seconds=round(time.time() - t1, 1),
               gpu_max_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == 'cuda' else 0, improved=bool(improved))
        if improved:
            st.update(best=v, best_epoch=st['epoch'], bad=0)
            write_pkg(a.pkg, a.out, model, hp, f"{stock.get('source', 'stock')}; fine-tuned on casmi26-ft-data (timsTOF [M+H]+), "
                                               f"epoch {st['epoch']}, step {st['step']}, val score {v:.5f} (stock {st['stock']:.5f})", a.stock_wheels)
        else:
            st['bad'] += 1; st['lr'] *= 0.5
        st.update(t_ep=time.time(), l_ep=0.0, c_ep=0.0, n_ep=0)
        if st['bad'] >= a.patience:
            return 'early stop'
        if st['epoch'] >= a.max_epochs:
            return 'max epochs'
        return None

    stop = None
    while stop is None:
        for b in tl:
            if time.time() > deadline:
                stop = 'deadline'
                break
            try:
                b = ftlib.to_device(b, dev)
                cos, contr, _ = losses(model, b, dev, a.tau)
                loss = cos.mean() + a.contr_w * contr.mean()
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError('loss not finite')
                loss.backward()
            except (torch.cuda.OutOfMemoryError, FloatingPointError) as e:
                st['skipped'] += 1
                print(f"step {st['step']}: batch skipped ({type(e).__name__}); {st['skipped']} so far", flush=True)
                del b
                opt.zero_grad(set_to_none=True)
                if dev == 'cuda':
                    torch.cuda.empty_cache()
                if st['skipped'] > 200:
                    stop = 'too many skipped batches'
                    break
                continue
            torch.nn.utils.clip_grad_value_(params, a.clip)
            for g in opt.param_groups:
                g['lr'] = st['lr'] * min(1.0, (st['step'] + 1) / a.warmup)
            opt.step()
            n = len(cos)
            st['step'] += 1; st['seen'] += n; st['n_ep'] += n
            st['l_ep'] += float(cos.detach().sum()); st['c_ep'] += float(contr.detach().sum())
            if st['step'] % 200 == 0:
                print(f"step {st['step']} samples {st['seen']} train_cos {st['l_ep'] / st['n_ep']:.5f} contr {st['c_ep'] / st['n_ep']:.5f} "
                      f"{st['n_ep'] / (time.time() - st['t_ep']):.1f}/s gpu {torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else 0:.2f} GiB", flush=True)
            if st['seen'] >= (st['epoch'] + 1) * epoch_samples:
                stop = validate()
                if stop:
                    break
    if stop == 'deadline' and st['n_ep'] and time.time() + 2 * val_seconds + 60 < deadline + a.margin:
        validate()
    res = dict(event='end', stop=stop, epochs=st['epoch'], steps=st['step'], samples=st['seen'], skipped_batches=st['skipped'], stock_score=round(st['stock'], 5),
               best_score=round(st['best'], 5), best_epoch=st['best_epoch'], pkg=os.path.join(a.out, 'pkg') if st['best_epoch'] else None)
    record(**res)
    json.dump(res, open(os.path.join(a.out, 'train_summary.json'), 'w'), indent=1)
    sys.exit(0 if st['best_epoch'] else 1)


if __name__ == '__main__':
    main()
