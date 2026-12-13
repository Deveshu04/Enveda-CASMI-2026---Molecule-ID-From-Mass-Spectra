"""Provenance: original.

Rank-1/2 voter scores of the out-of-fold contrastive models (slot-B jobs cssm-oof-f0..f4), in a process of its own:
python oof_voter.py <config.json>. Config as mist_aug_voter.py: `pairs` {molecule: [rank-1 SMILES, rank-2 SMILES]}, `test`
(parquet of spectra), `out`; optional `submission` (default /kaggle/working/submission.csv: the group of a pair = the
candidates of the molecule's list with rank 1's RDKit formula), `ckpts` (glob of oof_f<k>.pt), `folds` (folder of
casmi26-folds). Each fold model embeds all spectra of the molecule (mean embedding) and scores the group; scores are
z-scored within the group per model, and each candidate takes the z of the model of its own fold (folds_lookup.FoldMap),
which never trained on its cluster. Output {molecule: [z rank 1, z rank 2] or the reason it has none}."""
import glob, json, os, sys, time
import numpy as np, pandas as pd

T0 = time.time()
cfg = json.load(open(sys.argv[1]))
import torch, torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
found = lambda pat: sorted(glob.glob(pat, recursive=True))
FOLDS = cfg.get('folds') or os.path.dirname(found('/kaggle/input/**/casmi26-folds/folds_lookup.py')[0])
sys.path.insert(0, FOLDS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from folds_lookup import FoldMap
from common import CSSM, FP_BITS

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
nets = {}
for p in found(cfg.get('ckpts', '/kaggle/input/**/oof_f*.pt')):
    if p.endswith('_last.pt'):
        continue
    ck = torch.load(p, map_location='cpu', weights_only=True)
    net = CSSM(len(ck['vocab']), **ck['config']).eval(); net.load_state_dict(ck['model'])
    nets.setdefault(int(ck['fold']), (net.to(dev), {a: i for i, a in enumerate(ck['vocab'])}, p))
print('fold models', {k: v[2] for k, v in nets.items()}, flush=True)
fm = FoldMap(FOLDS)
GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
        rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)]


def bits(mols):
    return torch.from_numpy(np.stack([np.concatenate([g.GetFingerprintAsNumPy(m) for g in GENS]) for m in mols]).astype(np.float32)[:, :FP_BITS])


def tokens(mz, it, prec):
    mz, it = np.asarray(mz, np.float32), np.asarray(it, np.float32)
    om, oi = np.zeros(128, np.float32), np.zeros(128, np.float32)
    ok = mz <= prec + 1.5
    mx = it[ok].max() if ok.any() else 0.0
    if mx > 0:
        sel = np.flatnonzero(ok & (it >= 0.001 * mx))
        if len(sel) > 128:
            sel = np.sort(sel[np.argsort(-it[sel], kind='stable')[:128]])
        om[:len(sel)], oi[:len(sel)] = mz[sel], np.sqrt(it[sel] / mx)
    return om, oi


sub = cfg.get('submission', '/kaggle/working/submission.csv')
lists = pd.read_csv(sub, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.str.split(';').to_dict() if os.path.exists(sub) else {}
rows = {str(m): g for m, g in pd.read_parquet(cfg['test']).groupby('molecule_id', sort=False)}
out = {}
with torch.no_grad():
    for mid, pair in cfg['pairs'].items():
        try:
            mols = [Chem.MolFromSmiles(s) for s in pair]
            if any(m is None for m in mols):
                out[mid] = 'unparsable'; continue
            form = CalcMolFormula(mols[0])
            if CalcMolFormula(mols[1]) != form:
                out[mid] = 'formulas differ'; continue
            g = rows.get(str(mid))
            if g is None or not len(g):
                out[mid] = 'no spectrum'; continue
            group = list(pair)
            for s in lists.get(str(mid), []):
                m = Chem.MolFromSmiles(s) if s not in group else None
                if m is not None and CalcMolFormula(m) == form:
                    group.append(s)
            gm = mols + [Chem.MolFromSmiles(s) for s in group[2:]]
            folds = [fm.fold(mol=m) for m in gm[:2]]
            if any(f not in nets for f in folds):
                out[mid] = f'no model for fold {[f for f in folds if f not in nets]}'; continue
            tk = [tokens(a, b, float(p)) for a, b, p in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)]
            ce = [np.asarray(c if c is not None else [], np.float32) for c in g.collision_energy_ev]
            cef = torch.tensor([[c.mean() / 100 if len(c) else 0.0, len(c) / 4, float(len(c) > 0)] for c in ce], dtype=torch.float32)
            B = bits(gm).to(dev)
            z = {}
            for k in set(folds):
                net, vocab, _ = nets[k]
                e = net(torch.from_numpy(np.stack([t[0] for t in tk])).to(dev), torch.from_numpy(np.stack([t[1] for t in tk])).to(dev),
                        torch.tensor(g.precursor_mz.values, dtype=torch.float32, device=dev), torch.tensor([vocab.get(a, 0) for a in g.adduct], device=dev),
                        cef.to(dev))[1].float()
                s = (net.embed_mol(B).float() @ F.normalize(e.mean(0), dim=0)).cpu().numpy().astype(np.float64)
                z[k] = (s - s.mean()) / (s.std() + 1e-12)
            out[mid] = [float(z[folds[0]][0]), float(z[folds[1]][1])]
        except Exception as ex:
            out[mid] = 'error ' + repr(ex)[:160]
json.dump(out, open(cfg['out'], 'w'))
reasons = pd.Series([v if isinstance(v, str) else 'scored' for v in out.values()]).str[:24].value_counts().to_dict()
print(f'oof voter: {len(out)} pairs, {reasons}, {len(nets)} fold models, device {dev}, {time.time() - T0:.0f}s', flush=True)
