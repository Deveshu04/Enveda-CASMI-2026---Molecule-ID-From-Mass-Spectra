"""Provenance: original.

FRIGID candidates for a task list, in a process of its own: python frigid_driver.py <config.json>. A task is [molecule, formula,
encoders joined by +, attempts]; joined encoders condition the decoder on their mean probabilities and mean threshold. The output json
maps molecule -> [[smiles, formula, encoders, count, similarity], ...] and is rewritten as it grows, so a stop at the budget keeps the rest."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg

T0 = time.time()
cfg = json.load(open(sys.argv[1]))
fg.bootstrap()
import torch
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from dlm.sampler import Sampler

import random
random.seed(cfg.get('seed', 0)); np.random.seed(cfg.get('seed', 0)); torch.manual_seed(cfg.get('seed', 0))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
enc = {n: fg.load_encoder(fg.found(f'mist_{n}.pt')[0], dev) for e in cfg['encoders'] for n in e.split('+')}
sampler = Sampler(fg.found('DLM.ckpt')[0])
sampler.model.eval()
print(f'models ready {time.time() - T0:.0f}s', flush=True)
groups = {m: list(g.itertuples()) for m, g in pd.read_parquet(cfg['test']).groupby('molecule_id', sort=False)}
out, skipped, failed, done = {}, 0, 0, 0
for i, (mol, form, e, attempts) in enumerate(cfg['tasks']):
    if time.time() - T0 > cfg['budget']:
        print('budget reached at task', i, flush=True)
        break
    try:
        spectra = fg.annotated_spectra(groups.get(mol, []), form)
        if spectra is None:
            skipped += 1
            continue
        members = [enc[n] for n in e.split('+')]
        probs = np.mean([fg.encoder_probs(x, spectra, dev) for x in members], 0)
        out.setdefault(mol, []).extend([s, form, e, n, v] for s, n, v in fg.generate(sampler, probs, form, n_required=cfg['n_required'], max_attempts=attempts, batch_size=cfg['batch_size'],
                                                                                    randomness=cfg['randomness'], threshold=float(np.mean([x.threshold for x in members]))))
    except Exception as ex:
        failed += 1
        print('failed', mol, form, e, repr(ex)[:200], flush=True)
    done += 1
    if done % 50 == 0:
        json.dump(out, open(cfg['out'], 'w'))
        print(f'{i + 1}/{len(cfg["tasks"])} {time.time() - T0:.0f}s; {np.mean([len(v) for v in out.values()]):.1f} structures per molecule', flush=True)
json.dump(out, open(cfg['out'], 'w'))
print(f'frigid: {len(out)} molecules, {done} tasks, {skipped} without an annotated spectrum, {failed} failures, {time.time() - T0:.0f}s', flush=True)
