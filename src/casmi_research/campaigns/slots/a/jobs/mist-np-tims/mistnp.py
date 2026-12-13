"""Provenance: original.

Shared code of the slot-A MIST-NP jobs (mist-prep, mist-np-msg, mist-np-can, mist-eval). Canonical copy in
`slots/a/jobs/mist-prep/`; `slots/a/sync_mist.py` copies it (with mist_aug.py) into the other job folders.

Data are coleygroup/MIST compact caches (their schema: form_vec [N, 11, 18] int16 in their element order, ion_vec, intens,
peak_type, lengths, instruments, fingerprints [N, 512] packed little-endian) held in RAM; batches are drawn in the main
process, so no DataLoader worker and no /dev/shm. Decoys: per formula, packed fingerprints of same-formula structures.
"""
import glob, json, os, time
import numpy as np

ARRAYS = ('form_vec', 'ion_vec', 'intens', 'peak_type', 'lengths', 'instruments', 'fingerprints')
ELEMENTS = ('C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si')
WIDTH = 11
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:.0f}s]', *a, flush=True)


def pack(bits):
    return np.packbits(np.asarray(bits, np.uint8), axis=-1, bitorder='little')


def morgan_packed(smiles_list):
    """Packed (little-endian) Morgan r2 4096 fingerprints; zeros for unparsable SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = np.zeros((len(smiles_list), 512), np.uint8)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = pack(gen.GetFingerprintAsNumPy(m))
    return out


def write_compact(folder, arrays, dataset, split, extra=None):
    """One-part compact cache in coleygroup/MIST's schema (CompactFeatureDataset reads it), plus extra row-aligned arrays."""
    part = os.path.join(folder, 'part_00000')
    os.makedirs(part, exist_ok=True)
    for k in ARRAYS:
        np.save(os.path.join(part, k + '.npy'), arrays[k])
    for k, v in (extra or {}).items():
        np.save(os.path.join(part, k + '.npy'), v)
    n = len(arrays['lengths'])
    meta = dict(schema_version=1, kind='simulated_spectrum', dataset_name=dataset, split=split, max_peaks=WIDTH - 1, rows=n,
                fingerprint='Morgan radius=2 fpSize=4096 includeChirality=false', source_contract=dict(schema_version=1, source_type='simulated',
                dataset_name=dataset, split=split, conditioning=dict(kind='none')), parts=[dict(path='part_00000', rows=n)])
    json.dump(meta, open(os.path.join(folder, 'manifest.json'), 'w'), indent=1)


def load_compact(folder, extra=()):
    """All parts of a compact cache in RAM: dict of arrays (and the extra arrays named)."""
    meta = json.load(open(os.path.join(folder, 'manifest.json')))
    parts = [os.path.join(folder, p['path']) for p in meta['parts']]
    return {k: np.concatenate([np.load(os.path.join(p, k + '.npy')) for p in parts]) for k in ARRAYS + tuple(extra)}


def batch(arrays, idx, dev):
    """Model inputs and float targets of rows `idx` (their collate_compact on RAM arrays)."""
    import torch
    t = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x).astype(dt)).to(dev, non_blocking=True)
    b = dict(form_vec=t(arrays['form_vec'][idx], np.float32), ion_vec=t(arrays['ion_vec'][idx], np.int64), intens=t(arrays['intens'][idx], np.float32),
             types=t(arrays['peak_type'][idx], np.int64), num_peaks=t(arrays['lengths'][idx], np.int64), instruments=t(arrays['instruments'][idx], np.int64))
    y = t(np.unpackbits(arrays['fingerprints'][idx], axis=1, count=4096, bitorder='little'), np.float32)
    return b, y


def merge_batches(a, b):
    import torch
    return {k: torch.cat([a[k], b[k]]) for k in a}


class Decoys:
    """formula id -> packed fingerprints of same-formula structures (fp [M, 512], start [F + 1])."""

    def __init__(self, folder):
        self.fp = np.load(os.path.join(folder, 'decoy_fp.npy'))
        self.start = np.load(os.path.join(folder, 'decoy_start.npy'))
        self.forms = json.load(open(os.path.join(folder, 'decoy_forms.json')))

    def sample(self, fid, k, rng, own=None):
        """[B, k, 512] decoys and [B, k] mask (False where the formula has no pool or the decoy equals the row's own fingerprint)."""
        a, b = self.start[fid], self.start[fid + 1]
        n = b - a
        j = a[:, None] + (rng.random((len(fid), k)) * np.maximum(n, 1)[:, None]).astype(np.int64)
        d = self.fp[np.minimum(j, len(self.fp) - 1)]
        keep = (n > 0)[:, None] & np.ones((1, k), bool)
        if own is not None:
            keep &= (d != own[:, None, :]).any(-1)
        return d, keep


def nce_loss(pred, y, decoys, keep, tau):
    """InfoNCE on the cosine (src/casmi_research/encoders/mist/mist_train.py): the truth against same-formula decoys."""
    import torch
    import torch.nn.functional as F
    if not keep.any():
        return pred.new_zeros(())
    d = decoys.float()
    p = F.normalize(pred.float(), dim=-1)
    neg = torch.einsum('bkd,bd->bk', d, p) / d.sum(-1).clamp(min=1).sqrt()
    logits = torch.cat([(p * F.normalize(y, dim=-1)).sum(-1, keepdim=True), neg.masked_fill(~keep, -10.0)], 1) / tau
    rows = keep.any(1)
    return F.cross_entropy(logits[rows], torch.zeros(int(rows.sum()), dtype=torch.long, device=pred.device))


def unpack_t(packed, dev):
    import torch
    return torch.from_numpy(np.unpackbits(packed, axis=-1, count=4096, bitorder='little')).to(dev, non_blocking=True)


def predict(model, arrays, idx, dev, bs=512):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(idx), bs):
            b, _ = batch(arrays, idx[i:i + bs], dev)
            out.append(model(b)[0].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4096), np.float32)


def tanimoto_cal(P, Y):
    """Mean Tanimoto at the threshold that matches the total on-bit count (their calibrate_threshold), and the threshold."""
    flat = P.ravel()
    on = int(Y.sum())
    thr = float(np.partition(flat, flat.size - on)[flat.size - on]) if 0 < on < flat.size else 0.5
    pb, yb = P >= thr, Y.astype(bool)
    return float(((pb & yb).sum(1) / np.maximum((pb | yb).sum(1), 1)).mean()), thr


def decoy_mrr(P, own, fid, decoys, k=None):
    """Mean reciprocal rank of the truth among all decoys of its formula (cosine, ties half); rows without decoys skipped."""
    rr = []
    for p, f, o in zip(P, fid, own):
        a, b = decoys.start[f], decoys.start[f + 1]
        if b <= a:
            continue
        D = np.unpackbits(decoys.fp[a:b], axis=1, count=4096, bitorder='little').astype(np.float32)
        D = D[(decoys.fp[a:b] != o).any(1)]
        if not len(D):
            continue
        u = p / max(np.linalg.norm(p), 1e-9)
        t = np.unpackbits(o, count=4096, bitorder='little').astype(np.float32)
        st = float(t @ u / max(np.linalg.norm(t), 1e-9))
        sd = (D @ u) / np.maximum(np.linalg.norm(D, axis=1), 1e-9)
        rr.append(1.0 / (1 + (sd > st).sum() + 0.5 * (sd == st).sum()))
    return float(np.mean(rr)) if rr else float('nan'), len(rr)


def save_release(path, ema_state, model_config, step, extra):
    """Release-format checkpoint (as export_scaled_release.py): loads with torch.load(weights_only=True) and mist_aug.load."""
    import torch
    tmp = path + '.partial'
    torch.save({'checkpoint_kind': 'mist_ema_release', 'step': int(step), 'ema_model': {k: v.detach().cpu().clone() for k, v in ema_state.items()},
                'config': {'model': dict(model_config), 'data': {'dataset_name': 'np_pool_glacier'}, 'experiment': {k: v for k, v in extra.items()}}}, tmp)
    os.replace(tmp, path)


def find_one(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, '**', pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f'{pattern} under {root}')
    return hits[0]


def load_npz(root, rel):
    """Arrays of an .npz below `root` (path ending in `rel`), or of the folder of .npy files a dataset upload unpacked it into."""
    hits = sorted(glob.glob(os.path.join(root, '**', rel), recursive=True))
    if hits and os.path.isfile(hits[0]):
        return dict(np.load(hits[0]))
    dirs = [d for d in sorted(glob.glob(os.path.join(root, '**', rel[:-4]), recursive=True)) if os.path.isdir(d)]
    if not dirs:
        raise FileNotFoundError(f'{rel} under {root}')
    return {os.path.basename(p)[:-4]: np.load(p) for p in sorted(glob.glob(os.path.join(dirs[0], '*.npy')))}
