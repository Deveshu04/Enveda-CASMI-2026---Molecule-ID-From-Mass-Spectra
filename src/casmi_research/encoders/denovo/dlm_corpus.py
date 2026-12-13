"""Provenance: original.

Natural-product structures for fine-tuning the FRIGID decoder: python dlm_corpus.py <config.json>. Takes the rows of the PubChem tier and its
later additions with a natural-product membership (COCONUT, LOTUS, NPAtlas), plus every training structure outside enveda-180. Structures held out
of the encoders (mist_data.py) go to their own file, so hit rates measured on them stay clean; the final run adds them back."""
import json, os, sys, time
import numpy as np, pandas as pd

if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    X = cfg['prior_dir']
    tier = os.path.dirname(cfg['pc_smiles'])
    flags = np.load(f'{X}/pc_np.npy', mmap_mode='r')
    rows = np.flatnonzero(flags)
    print(f'{len(rows):,} natural-product rows in the tier of {len(flags):,}; COCONUT {(flags[rows] & 1 > 0).sum():,}, LOTUS {(flags[rows] & 2 > 0).sum():,}, NPAtlas {(flags[rows] & 4 > 0).sum():,}', flush=True)
    off, buf, ik = np.load(f'{tier}/pc_off.npy', mmap_mode='r'), np.load(cfg['pc_smiles'], mmap_mode='r'), np.load(f'{X}/pc_ik14.npy', mmap_mode='r')
    starts, ends = np.asarray(off[rows]).astype(np.int64), np.asarray(off[rows + 1]).astype(np.int64)
    smiles = [bytes(buf[a:b]).decode('ascii') for a, b in zip(starts, ends)]
    keys = np.asarray(ik[rows]).astype(str).tolist()
    print(f'tier read {time.time() - T0:.0f}s', flush=True)
    for name in ('delta', 'growth'):
        extra = np.flatnonzero(np.load(f'{X}/{name}_pc_np.npy'))
        o, b, k = np.load(f'{X}/{name}_pc_off.npy'), np.load(f'{X}/{name}_pc_smiles.npy'), np.load(f'{X}/{name}_pc_ik14.npy')
        smiles += [bytes(b[o[i]:o[i + 1]]).decode('ascii') for i in extra]
        keys += k[extra].astype(str).tolist()
        print(f'{name}: {len(extra):,} natural-product rows', flush=True)
    mols = pd.read_parquet(cfg['mols'])
    public = mols[~mols.enveda_only.values.astype(bool)]
    smiles += public.smiles.tolist()
    keys += public.key.tolist()
    table = pd.DataFrame(dict(key=keys, smiles=smiles)).drop_duplicates('key')
    held = set(mols.key[mols.group != 'train'])
    is_held = table.key.isin(held).values
    os.makedirs(cfg['out'], exist_ok=True)
    table.smiles[~is_held].to_csv(f"{cfg['out']}/np_train.smi", index=False, header=False)
    table.smiles[is_held].to_csv(f"{cfg['out']}/np_holdout.smi", index=False, header=False)
    n = table.smiles.str.len()
    print(f'{len(table):,} unique structures, {(~is_held).sum():,} for training, {is_held.sum():,} held out; SMILES length median {n.median():.0f}, 99th percentile {n.quantile(.99):.0f}, {time.time() - T0:.0f}s', flush=True)
