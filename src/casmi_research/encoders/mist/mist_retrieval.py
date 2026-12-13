"""Provenance: original.

Rank of hold-out structures among the PubChem structures of their formula in the +-10 ppm window, by the cosine between Morgan fingerprints
and the fingerprint predicted from the spectrum: python mist_retrieval.py <config.json>. No decoder is involved, so encoders compare on
thousands of structures rather than tens. The truth joins every pool, and in_pc says whether PubChem holds it. Spectra of a molecule are read
per sign (first positive and last negative adduct, as mist_train.py) and scored per sign and on the mean of both.
"""
import json, os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import frigid_gen as fg
from mist_data import MONO, H_AT, merge, collate

PPM, CHUNK = 10.0, 2000
GROUPS = ('np', 'riken', 'msdial', 'spectraverse', 'pluskal_ms2', 'enveda-180')
POSITIVE = {0, 1, 2, 3, 4}
THRESHOLDS = (0.1, 0.15, 0.187, 0.25, 0.3, 0.4, 0.5)


def scan(args):
    """Packed fingerprints of the structures with `formula`, and whether one of them is the structure `key`."""
    smis, formula, truth, key = args
    if fg.SITE not in sys.path:
        sys.path.insert(0, fg.SITE)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    fps, held = [], False
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None and CalcMolFormula(m) == formula:
            fp = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
            fps.append(fp)
            held = held or (fp.tobytes() == truth and Chem.MolToInchiKey(m)[:14] == key)
    return fps, held


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def report(rows):
    x = pd.DataFrame([dict(group=r['group'], combo=k, rank=v) for r in rows for k, v in r['ranks'].items()])
    x['rr'] = np.where(x['rank'] <= 25, 1 / x['rank'], 0.0)
    x['top1'], x['top10'], x['top25'] = x['rank'] == 1, x['rank'] <= 10, x['rank'] <= 25
    agg = dict(n=('rr', 'size'), mrr=('rr', 'mean'), top1=('top1', 'mean'), top10=('top10', 'mean'), top25=('top25', 'mean'))
    print(f"{len(rows)} molecules, in PubChem {np.mean([r['in_pc'] for r in rows]):.3f}, median pool {np.median([r['pool'] for r in rows]):.0f}", flush=True)
    print('all but np\n' + x[x.group != 'np'].groupby('combo').agg(**agg).sort_values('mrr', ascending=False).round(4).to_string(), flush=True)
    print('per group\n' + x.pivot_table(index='combo', columns='group', values='rr', aggfunc='mean').round(4).to_string(), flush=True)


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    pc_dir = os.path.dirname(fg.found('pc_smiles.npy')[0])
    mass = np.load(os.path.join(pc_dir, 'pc_mass.npy'), mmap_mode='r')
    off = np.load(os.path.join(pc_dir, 'pc_off.npy'), mmap_mode='r')
    buf = np.load(os.path.join(pc_dir, 'pc_smiles.npy'), mmap_mode='r')

    def window(target):
        tol = target * PPM * 1e-6
        a, b = int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))
        if b <= a:
            return []
        o = np.asarray(off[a:b + 1]).astype(np.int64)
        raw = bytes(buf[o[0]:o[-1]])
        return [raw[o[i] - o[0]:o[i + 1] - o[0]].decode('ascii') for i in range(b - a)]

    pool = get_context('fork').Pool(cfg['workers'])
    fg.bootstrap()
    import torch
    D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
    mols = pd.read_parquet(f'{D}/mols.parquet')
    load = lambda n: np.load(f'{D}/{n}.npy')
    fp_all, root_all, spec_start, peak_form, peak_int, spec_order = (load(n) for n in ('fp', 'root', 'spec_start', 'peak_form', 'peak_int', 'spec_order'))
    group_start, group_mol, group_ion = (load(n) for n in ('group_start', 'group_mol', 'group_ion'))
    held_out = pd.DataFrame({'g': np.arange(len(group_mol)), 'm': group_mol, 'i': group_ion})
    held_out = held_out[mols.group.values[group_mol] != 'train']
    groups_of = dict(pos=held_out[held_out.i.isin(POSITIVE)].groupby('m').g.first(), neg=held_out[~held_out.i.isin(POSITIVE)].groupby('m').g.last())

    def predict(enc, peaks, gs, bs=64):
        out = []
        for i in range(0, len(gs), bs):
            items = []
            for g in gs[i:i + bs]:
                ids = spec_order[group_start[g]:group_start[g + 1]]
                f, v = merge([peak_form[spec_start[s]:spec_start[s + 1]] for s in ids], [peak_int[spec_start[s]:spec_start[s + 1]] for s in ids], peaks)
                items.append((f, v, group_ion[g], root_all[group_mol[g]]))
            with torch.no_grad():
                out.append(enc(collate(items))[0].float().numpy())
        return np.concatenate(out)

    probs = {}
    for name, peaks in cfg['encoders']:
        enc = fg.load_encoder(fg.found(f'mist_{name}.pt')[0], 'cpu')
        for sign, s in groups_of.items():
            probs[name, sign] = dict(zip(s.index, predict(enc, peaks, s.values)))
        del enc
        print(f'{name} predicted {time.time() - T0:.0f}s', flush=True)
    names = mols.group.values
    for combo in cfg['combos']:                    # Tanimoto of the decoder's condition: thresholded mean probabilities, positive spectra
        ms = np.array(sorted(probs[combo[0], 'pos']))
        P = np.mean([np.stack([probs[e, 'pos'][m] for m in ms]) for e in combo], 0)
        truth = np.unpackbits(fp_all[ms], axis=1).astype(bool)
        table = {t: pd.Series(((P >= t) & truth).sum(1) / np.maximum(((P >= t) | truth).sum(1), 1)).groupby(names[ms]).mean() for t in THRESHOLDS}
        best = max(table, key=lambda t: table[t].drop('np').mean())
        print('tanimoto', '+'.join(combo), 'threshold', best, table[best].round(3).to_dict(), flush=True)
    probs = {k: {m: unit(p) for m, p in v.items()} for k, v in probs.items()}

    rng = np.random.default_rng(0)
    order = [list(rng.permutation(np.flatnonzero(mols.group.values == g))) for g in GROUPS]
    queue = [o[i] for i in range(max(map(len, order))) for o in order if i < len(o)]
    print(f'{len(queue)} molecules queued', flush=True)
    rows, out_file = [], f'{fg.WORK}/retrieval.json'
    for done, m in enumerate(queue):
        if time.time() - T0 > cfg['budget']:
            break
        r = mols.iloc[m]
        smis, truth = window(float(root_all[m] @ MONO)), fp_all[m]
        fps, held = [], False
        for part, h in pool.imap_unordered(scan, [(smis[j:j + CHUNK], r.formula, truth.tobytes(), r.key) for j in range(0, len(smis), CHUNK)]):
            fps += part
            held = held or h
        F = unit(np.unpackbits(np.unique(np.array(fps + [truth]), axis=0), axis=1).astype(np.float32))
        t = unit(np.unpackbits(truth).astype(np.float32))
        ranks = {}
        for combo in cfg['combos']:
            parts = {sign: [probs[e, sign][m] for e in combo if m in probs[e, sign]] for sign in ('pos', 'neg')}
            parts = {sign: np.mean(v, 0) for sign, v in parts.items() if v}
            if len(parts) == 2:
                parts['both'] = (parts['pos'] + parts['neg']) / 2
            for mode, p in parts.items():
                ranks['+'.join(combo) + '/' + mode] = 1 + int((F @ p > t @ p).sum())
        rows.append(dict(key=r.key, group=r.group, heavy=int(root_all[m].sum() - root_all[m][H_AT]), pool=len(F), in_pc=bool(held), ranks=ranks))
        if (done + 1) % 200 == 0:
            print(f'--- {done + 1} {time.time() - T0:.0f}s', flush=True)
            report(rows)
            json.dump(rows, open(out_file, 'w'))
    print(f'=== final {time.time() - T0:.0f}s', flush=True)
    report(rows)
    json.dump(rows, open(out_file, 'w'))
    os._exit(0)
