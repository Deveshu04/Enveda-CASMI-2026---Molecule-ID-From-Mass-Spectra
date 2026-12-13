"""Provenance: original.

Fine-tune the FRIGID decoder on natural products: python dlm_finetune.py <config.json>. The released decoder learned from datamol-io/safe-gpt, so this
starts from its averaged weights and continues the same loss (masked reconstruction under the fingerprint and formula, plus the formula term) on
the structures of dlm_corpus.py. Each input line is a SMILES; lines that SAFE cannot encode are dropped. Checkpoints keep the released layout without
the optimizer, so frigid_gen and dlm.sampler.Sampler load them as they load the original."""
import itertools, json, math, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import frigid_gen as fg


def to_safe(smiles):
    from dlm.utils.utils_chem import smiles_to_safe
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        return smiles_to_safe(smiles)
    except Exception:
        return None


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    fg.bootstrap()
    import torch
    from dlm.sampler import Sampler
    from dlm.utils.utils_data import Collator
    cache = f"{fg.WORK}/{cfg['name']}_safe.txt"
    if os.path.exists(cache):
        safe = open(cache).read().split('\n')[:-1]
    else:
        lines = [s for path in cfg['corpus'] for s in open(path).read().split('\n') if s]
        with get_context('fork').Pool(cfg.get('safe_workers', 8)) as pool:
            safe = [s for s in pool.imap(to_safe, lines[:cfg.get('limit')], chunksize=256) if s]
        open(cache, 'w').write('\n'.join(safe) + '\n')
    safe = safe[:cfg.get('limit')]
    print(f'{len(safe):,} structures in SAFE, {time.time() - T0:.0f}s', flush=True)
    dev = 'cuda'
    base = torch.load(fg.found('DLM.ckpt')[0], map_location='cpu', weights_only=False)
    keep = {k: v for k, v in base.items() if k not in ('optimizer_states', 'lr_schedulers', 'state_dict', 'ema')}
    del base
    model = Sampler(fg.found('DLM.ckpt')[0]).model
    model.train()
    config = model.config
    print('training settings', {k: config.training.get(k) for k in ('global_mean_loss', 'formula_loss_weight', 'ema')}, 'released lr', config.optim.get('lr'), 'fingerprint flip', model.fingerprint_flip_prob, flush=True)
    params = list(model.backbone.parameters())
    for m in (model.formula_conditioner if model.use_formula_conditioning else None, model.fingerprint_conditioner if model.use_fingerprint_conditioning else None):
        if m is not None:
            params += list(m.parameters())
    print(f'{sum(p.numel() for p in params) / 1e6:.1f} M trainable parameters', flush=True)
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg.get('wd', 0.0))
    collator = Collator(config)

    class Lines(torch.utils.data.Dataset):
        def __len__(self):
            return len(safe)

        def __getitem__(self, i):
            return dict(input=safe[i])

    loader = torch.utils.data.DataLoader(Lines(), batch_size=cfg['batch'], shuffle=True, drop_last=True, num_workers=cfg['workers'], collate_fn=collator, prefetch_factor=4, persistent_workers=True)
    weight = config.training.get('formula_loss_weight', 0.0)

    def loss_of(batch):
        ids, mask = batch['input_ids'].to(dev), batch['attention_mask'].to(dev)
        formula = batch.get('formula')
        fp = batch['fingerprint'].to(dev)
        if model.fingerprint_flip_prob > 0:
            fp = model._apply_fingerprint_flip(fp, dev)
        t = model.mdlm.sample_time(ids.shape[0]).to(dev)
        xt = model.mdlm.forward_process(ids, t)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.forward(xt, mask, formula=formula, fingerprint=fp, fingerprint_mask=batch['fingerprint_mask'].to(dev))
            if config.training.global_mean_loss:
                loss = model.mdlm.loss(logits, ids, xt, t, mask=mask, global_mean=True)
            else:
                loss = model.mdlm.loss(logits, ids, xt, t, mask=mask).mean()
            if formula is not None and weight > 0:
                truth = model.formula_encoder.encode_batch(formula, normalize='none').to(dev)
                valid = mask.bool()
                last = ids.gather(1, (valid.sum(1).clamp(min=1) - 1)[:, None])[:, 0]
                loss = loss + weight * model.compute_formula_loss(logits, xt, truth, mask, (valid.any(1) & (last == model.tokenizer.sep_token_id)).float())
        return loss

    def save(path):
        torch.save(dict(keep, state_dict={k: v.cpu() for k, v in model.state_dict().items()}, ema=model.ema.state_dict()), path)
        print(f'saved {path} step {step} {time.time() - T0:.0f}s', flush=True)

    step, running, t_save, t_start = 0, [], time.time(), time.time()
    budget = cfg['budget']
    while time.time() - t_start < budget:
        for batch in loader:
            elapsed = time.time() - t_start
            if elapsed > budget:
                break
            lr = cfg['lr'] * min(1.0, (step + 1) / cfg.get('warmup', 200)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * elapsed / budget)))
            for g in opt.param_groups:
                g['lr'] = lr
            loss = loss_of(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.get('clip', 1.0))
            opt.step()
            model.ema.update(itertools.chain(model.backbone.parameters()))
            step += 1
            running.append(loss.item())
            if step % cfg.get('log_every', 500) == 0:
                print(f'{time.time() - T0:.0f}s step {step} loss {np.mean(running):.4f} lr {lr:.2e} {step * cfg["batch"] / (time.time() - t_start):.0f} molecules/s, {step * cfg["batch"] / len(safe):.2f} passes, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
                running = []
            if time.time() - t_save > cfg.get('save_secs', 7200):
                save(f"{fg.WORK}/DLM_{cfg['name']}.ckpt")
                t_save = time.time()
    save(f"{fg.WORK}/DLM_{cfg['name']}.ckpt")
    print('done', flush=True)
