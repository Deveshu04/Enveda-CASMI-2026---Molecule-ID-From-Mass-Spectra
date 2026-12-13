"""Provenance: original.

Features of the isomer re-judge (docs/05-isomer-rejudge-ranker.md, "Features"): one module, run unchanged in the A100 jobs over the
training molecules and in the notebook cell over the test lists. Module-level imports are numpy, pandas and RDKit only; the
CSSM network, the FPNet model bank and the `casmi` modules are passed in, and torch is imported inside `cssm_cosines`.

Spectra: dicts {mz, it, prec, adduct, ce} as src/casmi_research/rejudge/trainset.py writes them, positive mode, `ce` the list of collision
energies merged into the spectrum. Candidate SMILES arrive canonical (trainset.canon_smiles) and are used as given.

Raw features per candidate (RAW): cssm (cosine of the out-of-fold CSSM to the mean spectrum embedding), fpnet (fold-safe
FPNet fingerprint score), gl and ice (GLACIER and ICEBERG similarity as gl_runner.py / ice_runner.py score_molecule gives it:
entropy similarity to the predicted spectrum, mean over the spectra; the runners expose no per-spectrum value, so there is no
max form). Within the molecule, over the finite values of each: <f>_rank (1 = highest, ties share the better rank), <f>_z
(z-score), <f>_gap (value minus the highest). Per candidate from RDKit: mass_ppm (neutral monoisotopic mass against
target_mass, signed), heavy atoms, N, O, S, P and halogen counts. A raw feature left out, a NaN or infinite value and an
unparsable SMILES give NaN, never an error. SIM_FEATURES are the columns of the simulator raws, dropped by `nosim`.
"""
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
RDLogger.DisableLog('rdApp.*')

RAW = ['cssm', 'fpnet', 'gl', 'ice']
SIM_RAW = ['gl', 'ice']
FORMS = ['', '_rank', '_z', '_gap']
MOL = ['mass_ppm', 'heavy', 'n_N', 'n_O', 'n_S', 'n_P', 'n_hal']
FEATURES = [f + s for f in RAW for s in FORMS] + MOL
SIM_FEATURES = [f + s for f in SIM_RAW for s in FORMS]
HALOGENS = (9, 17, 35, 53)
CSSM_GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
             rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)]


def _mol(s):
    return Chem.MolFromSmiles(s) if isinstance(s, str) else None


def _energies(s):
    ce = s.get('ce')
    ce = np.zeros(0) if ce is None else np.atleast_1d(np.asarray(ce, np.float64))
    return ce[np.isfinite(ce)]


def _tokens(sp):
    """oof_eval.py `tokens`."""
    mz, it, prec = np.asarray(sp['mz'], np.float32), np.asarray(sp['it'], np.float32), float(sp['prec'])
    om, oi = np.zeros(128, np.float32), np.zeros(128, np.float32)
    ok = mz <= prec + 1.5
    mx = it[ok].max() if ok.any() else 0.0
    if mx > 0:
        sel = np.flatnonzero(ok & (it >= 0.001 * mx))
        if len(sel) > 128:
            sel = np.sort(sel[np.argsort(-it[sel], kind='stable')[:128]])
        om[:len(sel)], oi[:len(sel)] = mz[sel], np.sqrt(it[sel] / mx)
    ce = _energies(sp).astype(np.float32)
    return om, oi, prec, sp.get('adduct', '[M+H]+'), np.array([ce.mean() / 100 if len(ce) else 0.0, len(ce) / 4, float(len(ce) > 0)], np.float32)


def cssm_cosines(net, idx, spectra, smiles):
    """Cosine of each candidate's CSSM molecule embedding to the renormalised mean of the spectra's embeddings, as
    oof_eval.py:140-148 (raw cosine, not z). `net`: a CSSM in eval mode, on any device; `idx`: its adduct vocabulary
    {adduct: index}. NaN for an unparsable SMILES; all NaN without spectra."""
    out = np.full(len(smiles), np.nan)
    mols = [_mol(s) for s in smiles]
    ok = np.array([m is not None for m in mols], bool)
    if not spectra or not ok.any():
        return out
    import torch
    import torch.nn.functional as F
    dev = next(net.parameters()).device
    toks = [_tokens(s) for s in spectra]
    bits = np.stack([np.concatenate([g.GetFingerprintAsNumPy(m) for g in CSSM_GENS]) for m in mols if m is not None]).astype(np.float32)
    with torch.no_grad():
        e = net(torch.from_numpy(np.stack([t[0] for t in toks])).to(dev), torch.from_numpy(np.stack([t[1] for t in toks])).to(dev),
                torch.tensor([t[2] for t in toks], dtype=torch.float32, device=dev), torch.tensor([idx.get(t[3], 0) for t in toks], device=dev),
                torch.from_numpy(np.stack([t[4] for t in toks])).to(dev))[1]
        q = F.normalize(e.mean(0), dim=0)
        out[ok] = (net.embed_mol(torch.from_numpy(bits).to(dev)) @ q).cpu().numpy()
    return out


def fpnet_scores(z, smiles, bits, chem):
    """`chem.raw_fingerprint(s)[bits] @ z` per candidate, as the pipeline's PubChem tier scores it. NaN for an unparsable
    SMILES; all NaN when `z` is None (no spectra)."""
    out = np.full(len(smiles), np.nan)
    if z is None:
        return out
    z = np.asarray(z, np.float32)
    for i, s in enumerate(smiles):
        fp = chem.raw_fingerprint(s) if isinstance(s, str) else None
        if fp is not None:
            out[i] = float(fp[bits].astype(np.float32) @ z)
    return out


def fpnet_logits(bank, spectra, fpnet, chem, merge_spectra):
    """FPNet logits of a molecule, the v4g `molecule_logits` form: 0.5 * (mean over the single spectra + the merged
    spectrum), one fold model, no ensemble factor. Items as the pipeline builds them: mode 1, ce the mean of the spectrum's
    energies (unknown when it has none), ce_n their number (at least 1). `bank` has `logits_el`; `fpnet` and `chem` are the
    casmi modules, `merge_spectra` is casmi.spectra.merge_spectra. None without spectra."""
    if not spectra:
        return None

    def item(mz, it, prec, adduct, ce, n):
        pm, pi = fpnet.prep_peaks(mz, it, prec)
        known = not np.isnan(ce)
        return dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(adduct), ce=ce if known else 0.0,
                    ce_known=1.0 if known else 0.0, n_merged=min(n, 8), mode=1.0)

    peaks = [(np.asarray(s['mz'], np.float64), np.asarray(s['it'], np.float64)) for s in spectra]
    ces = [_energies(s) for s in spectra]
    ce = [float(c.mean()) if len(c) else np.nan for c in ces]
    n = [max(len(c), 1) for c in ces]
    single = [item(mz, it, float(s['prec']), s['adduct'], c, k) for (mz, it), s, c, k in zip(peaks, spectra, ce, n)]
    known = [c for c in ce if not np.isnan(c)]
    adducts = [s['adduct'] for s in spectra]
    mm, ii = merge_spectra(peaks)
    merged = item(mm, ii, float(np.median([s['prec'] for s in spectra])), max(adducts, key=adducts.count),
                  float(np.mean(known)) if known else np.nan, sum(n))
    zs, _ = bank.logits_el(single)
    zm, _ = bank.logits_el([merged])
    return (0.5 * (zs.mean(0) + zm.mean(0))).astype(np.float32)


def _relative(x):
    rank, z, gap = np.full((3, len(x)), np.nan)
    ok = np.isfinite(x)
    if ok.any():
        v = x[ok]
        rank[ok] = pd.Series(v).rank(ascending=False, method='min').to_numpy()
        z[ok] = (v - v.mean()) / (v.std() + 1e-12)
        gap[ok] = v - v.max()
    return rank, z, gap


def _mol_features(s, target):
    m = _mol(s)
    if m is None:
        return [np.nan] * len(MOL)
    el = [a.GetAtomicNum() for a in m.GetAtoms()]
    return [1e6 * (CalcExactMolWt(m) - target) / target, m.GetNumHeavyAtoms(), el.count(7), el.count(8), el.count(16), el.count(15),
            sum(el.count(h) for h in HALOGENS)]


def assemble(mid, smiles, raw, target_mass):
    """The ranker's table of one molecule: one row per candidate, columns mid, smiles, then FEATURES. `raw` maps names of
    RAW to values aligned with `smiles` (None, NaN or inf: missing); a name left out gives NaN columns. `target_mass`: the
    neutral mass measured from the spectra (never the truth's), NaN when unknown."""
    n = len(smiles)
    if set(raw) - set(RAW):
        raise ValueError(f'unknown raw features {sorted(set(raw) - set(RAW))}')
    cols = {}
    for f in RAW:
        x = np.asarray(raw[f], np.float64) if f in raw else np.full(n, np.nan)
        if x.shape != (n,):
            raise ValueError(f'{f}: {x.shape} values for {n} candidates')
        cols[f] = np.where(np.isfinite(x), x, np.nan)
        cols[f + '_rank'], cols[f + '_z'], cols[f + '_gap'] = _relative(cols[f])
    t = float(target_mass) if target_mass is not None and float(target_mass) > 0 else np.nan
    mol = np.array([_mol_features(s, t) for s in smiles], np.float64).reshape(n, len(MOL))
    cols.update(zip(MOL, mol.T))
    return pd.DataFrame({'mid': [mid] * n, 'smiles': list(smiles), **{c: cols[c] for c in FEATURES}})
