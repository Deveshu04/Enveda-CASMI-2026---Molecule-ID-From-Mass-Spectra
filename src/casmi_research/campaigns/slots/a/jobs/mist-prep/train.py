"""Provenance: original.

MIST-NP: fine-tune a released augmented MIST encoder (msg-aug or canopus-aug) on stock-GLACIER spectra of our NP pool.

    python train.py --init msg --variant clean|tims --mistaug {INPUTS}/casmi26-mist-aug --prep {ROOT}/runs/mist-prep
        --replay data/compact/msg --out {OUT} --minutes 600 [--real-batch 96 --tims-weight 3] [--max-steps N]
        [--np-batch 192 --replay-batch 64 --lr 4e-5 --nce 0.5 --tau 0.1 --decoys 32]

Every step: `np_batch` rows of the prep's NP training cache (simulated, pcisomer clusters held out) and `replay_batch` rows of
the released recipe's own real training cache (msg_compact or canopus_compact train), their spectrum augmentation
(peak dropout, intensity jitter), their fingerprint loss (cosine + 0.1 soft Tanimoto + 0.4 iterative) on all rows, plus
`nce` x InfoNCE against same-formula decoys on the NP rows. Variant clean reads no train.parquet spectrum; variant tims
adds `real_batch` rows of train.parquet real spectra (prep's real/train: every evaluation cluster held out), timsTOF
spectra drawn `tims_weight` times as often, which also get the InfoNCE term. AdamW, warmup then cosine
to 10% over the time budget, EMA of the weights. Every `eval_minutes` the EMA model is scored on the NP inner validation
cache (mean reciprocal rank among same-formula decoys, Tanimoto) and on the replay validation cache (Tanimoto); the
checkpoint kept (`<out>/<name>.ckpt`, release format) is the best NP decoy MRR among evaluations whose replay Tanimoto is
within `guard` of the released encoder's; step 0 (the released weights) is the first candidate, so the file exists from
the first evaluation. Stops at --minutes, --max-steps, JOB_DEADLINE - 8 min or SIGTERM. Batches are drawn in the main
process from RAM: no DataLoader worker, nothing in /dev/shm.
"""
import argparse, copy, json, math, os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mistnp as mn

ap = argparse.ArgumentParser()
ap.add_argument('--init', choices=['msg', 'canopus'], required=True)
ap.add_argument('--mistaug', required=True)
ap.add_argument('--prep', required=True)
ap.add_argument('--replay', required=True, help='compact folder prefix inside --mistaug, e.g. data/compact/msg')
ap.add_argument('--out', required=True)
ap.add_argument('--name', default=None)
ap.add_argument('--variant', choices=['clean', 'tims'], required=True, help='clean: pool simulations + replay; tims: also train.parquet real spectra')
ap.add_argument('--real-batch', type=int, default=0, help='real train.parquet rows per step (tims variant)')
ap.add_argument('--tims-weight', type=float, default=3.0, help='sampling weight of timsTOF real spectra against 1 for the others')
ap.add_argument('--minutes', type=float, default=600)
ap.add_argument('--max-steps', type=int, default=0)
ap.add_argument('--np-batch', type=int, default=192)
ap.add_argument('--replay-batch', type=int, default=64)
ap.add_argument('--lr', type=float, default=4e-5)
ap.add_argument('--wd', type=float, default=1e-6)
ap.add_argument('--warmup', type=int, default=500)
ap.add_argument('--ema', type=float, default=0.999)
ap.add_argument('--nce', type=float, default=0.5)
ap.add_argument('--tau', type=float, default=0.1)
ap.add_argument('--decoys', type=int, default=32)
ap.add_argument('--eval-minutes', type=float, default=30)
ap.add_argument('--eval-rows', type=int, default=3000)
ap.add_argument('--guard', type=float, default=0.02)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--amp', choices=['auto', 'bf16', 'fp16', 'fp32'], default='auto')
A = ap.parse_args()
name = A.name or f'mist_np_{A.variant}'
assert (A.variant == 'tims') == (A.real_batch > 0), 'the tims variant and only it reads real spectra'
os.makedirs(A.out, exist_ok=True)
os.environ.setdefault('CASMI_INPUT', os.path.dirname(os.path.abspath(A.mistaug)))
import torch
import mist_aug as ma
ma.INPUT = os.path.dirname(os.path.abspath(A.mistaug))
ma.setup()
from mist.metrics import fingerprint_loss
from mist.data.augmentation import augment_peak_batch

T0 = time.time()
deadline = min(T0 + A.minutes * 60, float(os.environ.get('JOB_DEADLINE', 1e12)) - 8 * 60)
STOP = []
signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = A.amp if A.amp != 'auto' else ('bf16' if dev == 'cuda' and torch.cuda.is_bf16_supported() else 'fp16' if dev == 'cuda' else 'fp32')
dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[amp]
torch.manual_seed(A.seed)
rng = np.random.default_rng(A.seed)

model = ma.load(A.init, dev).train()
cfg_model = torch.load(ma.checkpoint(A.init), map_location='cpu', weights_only=True)['config']['model']
ema = copy.deepcopy(model).eval()
for p in ema.parameters():
    p.requires_grad_(False)
NP = mn.load_compact(os.path.join(A.prep, 'np', 'train'), extra=('formula_id',))
NPV = mn.load_compact(os.path.join(A.prep, 'np', 'val'), extra=('formula_id',))
RP = mn.load_compact(os.path.join(A.mistaug, A.replay, 'train'))
RPV = mn.load_compact(os.path.join(A.mistaug, A.replay, 'val'))
DEC = mn.Decoys(os.path.join(A.prep, 'decoys'))
REAL = mn.load_compact(os.path.join(A.prep, 'real', 'train'), extra=('formula_id', 'tims')) if A.real_batch else None
if REAL is not None:
    w = np.where(REAL['tims'], A.tims_weight, 1.0)
    REAL_CUM = np.cumsum(w / w.sum())
val_np = rng.choice(len(NPV['lengths']), min(A.eval_rows, len(NPV['lengths'])), replace=False)
val_rp = rng.choice(len(RPV['lengths']), min(2048, len(RPV['lengths'])), replace=False)
mn.say(f'{name}: device {dev} amp {amp}; real rows {0 if REAL is None else len(REAL["lengths"])} (tims {0 if REAL is None else int(REAL["tims"].sum())}); NP train {len(NP["lengths"])} val {len(NPV["lengths"])}; replay {len(RP["lengths"])} val {len(RPV["lengths"])}; '
       f'decoy formulas {len(DEC.forms)}; budget {(deadline - T0) / 60:.0f} min')

opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=A.wd)
scaler = torch.amp.GradScaler('cuda', enabled=amp == 'fp16')
metrics_path, status_path = os.path.join(A.out, 'metrics.jsonl'), os.path.join(A.out, 'status.json')
best = dict(score=-1.0, step=-1)
released = {}


def evaluate(step):
    t = time.time()
    P = mn.predict(ema, NPV, val_np, dev)
    mrr, n = mn.decoy_mrr(P, NPV['fingerprints'][val_np], NPV['formula_id'][val_np], DEC)
    tan_np = mn.tanimoto_cal(P, np.unpackbits(NPV['fingerprints'][val_np], axis=1, count=4096, bitorder='little'))[0]
    Q = mn.predict(ema, RPV, val_rp, dev)
    tan_rp = mn.tanimoto_cal(Q, np.unpackbits(RPV['fingerprints'][val_rp], axis=1, count=4096, bitorder='little'))[0]
    row = dict(step=step, minutes=round((time.time() - T0) / 60, 1), np_val_decoy_mrr=round(mrr, 5), np_val_rows=n, np_val_tanimoto=round(tan_np, 5),
               replay_val_tanimoto=round(tan_rp, 5), eval_s=round(time.time() - t, 1),
               peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == 'cuda' else 0.0)
    if step == 0:
        released.update(row)
    ok = row['replay_val_tanimoto'] >= released['replay_val_tanimoto'] - A.guard
    row['guard_ok'] = ok
    if ok and mrr > best['score']:
        best.update(score=mrr, step=step, row=row)
        mn.save_release(os.path.join(A.out, name + '.ckpt'), ema.state_dict(), cfg_model, step,
                        dict(init=A.init, variant=A.variant, real_batch=A.real_batch, tims_weight=A.tims_weight, released_sha256=ma.RELEASED[A.init][1], selected_on='np inner validation decoy MRR', **{k: v for k, v in row.items()}))
    with open(metrics_path, 'a') as f:
        f.write(json.dumps(row) + '\n')
    json.dump(dict(name=name, args=vars(A), released=released, best=best, last=row, amp=amp), open(status_path, 'w'), indent=1, default=str)
    mn.say('EVAL', json.dumps(row), 'best step', best['step'])


evaluate(0)
step, t_eval, losses = 0, time.time(), []
planned = max(deadline - time.time(), 60.0)
t_start = time.time()
while not STOP and time.time() < deadline and (not A.max_steps or step < A.max_steps):
    frac = min((time.time() - t_start) / planned, 1.0)
    lr = A.lr * min(1.0, (step + 1) / A.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g['lr'] = lr
    i_np = rng.integers(len(NP['lengths']), size=A.np_batch)
    i_rp = rng.integers(len(RP['lengths']), size=A.replay_batch)
    b_np, y_np = mn.batch(NP, i_np, dev)
    fid, own = NP['formula_id'][i_np], NP['fingerprints'][i_np]
    if REAL is not None:
        i_re = np.minimum(np.searchsorted(REAL_CUM, rng.random(A.real_batch)), len(REAL_CUM) - 1)
        b_re, y_re = mn.batch(REAL, i_re, dev)
        b_np, y_np = mn.merge_batches(b_np, b_re), torch.cat([y_np, y_re])
        fid, own = np.concatenate([fid, REAL['formula_id'][i_re]]), np.concatenate([own, REAL['fingerprints'][i_re]])
    b_rp, y_rp = mn.batch(RP, i_rp, dev)
    b = augment_peak_batch(mn.merge_batches(b_np, b_rp), spectrum_probability=0.5, peak_drop_probability=0.1, intensity_jitter_std=0.2)
    y = torch.cat([y_np, y_rp])
    d, keep = DEC.sample(fid, A.decoys, rng, own=own)
    d, keep = mn.unpack_t(d, dev), torch.from_numpy(keep).to(dev)
    try:
        with torch.autocast('cuda', dtype=dtype, enabled=dtype is not None):
            pred, aux = model(b)
        pred = pred.float()
        loss, parts = fingerprint_loss(pred, y, [q.float() for q in aux['intermediate_predictions']], cosine_weight=1.0, tanimoto_weight=0.1, iterative_weight=0.4)
        nce = mn.nce_loss(pred[:len(y_np)], y_np, d, keep, A.tau) if A.nce else pred.new_zeros(())
        total = loss.float() + A.nce * nce
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
    except torch.cuda.OutOfMemoryError:
        pred = aux = loss = nce = total = b = b_np = b_rp = b_re = y = y_np = y_rp = y_re = d = keep = None
        opt.zero_grad(set_to_none=True)
        scaler = torch.amp.GradScaler('cuda', enabled=amp == 'fp16')
        torch.cuda.empty_cache()
        if A.np_batch <= 24:
            raise
        A.np_batch, A.replay_batch, A.real_batch = A.np_batch // 2, max(8, A.replay_batch // 2), A.real_batch and max(8, A.real_batch // 2)
        print(f'step {step}: CUDA out of memory, batches now np {A.np_batch} replay {A.replay_batch} real {A.real_batch}', flush=True)
        continue
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(A.ema).add_(pm.detach(), alpha=1 - A.ema)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    step += 1
    losses.append((float(loss), float(nce)))
    if step % 100 == 0:
        l = np.mean(losses, 0)
        mn.say(f'step {step} loss {l[0]:.4f} nce {l[1]:.4f} lr {lr:.2e} {step / (time.time() - t_start):.2f} steps/s'
               + (f' peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if dev == 'cuda' else ''))
        losses = []
    if time.time() - t_eval > A.eval_minutes * 60:
        evaluate(step)
        t_eval = time.time()
if not STOP and time.time() < deadline + 6 * 60:
    evaluate(step)
mn.say('done', 'steps', step, 'best', json.dumps(best.get('row', {})), 'stopped by', 'SIGTERM' if STOP else 'budget')
