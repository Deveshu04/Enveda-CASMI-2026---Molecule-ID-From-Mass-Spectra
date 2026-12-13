"""Provenance: original.

Can FRIGID's decoder be conditioned on the pipeline's fingerprint network? On the enveda-np-examples of train.parquet (timsTOF, true
formula) the fold-safe FPNet has not seen the structure, while the MIST encoders mostly have, so its hit rate is the closer estimate for
structures outside every library. Reports the Tanimoto of each predicted fingerprint to the truth, then generation hit rates; every
molecule goes through every variant. FRIGID_SHARD=i/n selects a slice for one GPU.
"""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frigid_gen as fg

BUDGET = float(os.environ.get('FRIGID_BUDGET', 1500))
SHARD, N_SHARD = map(int, os.environ.get('FRIGID_SHARD', '0/1').split('/'))
T0 = time.time()
fg.bootstrap()
sys.path.insert(0, os.path.dirname(os.path.dirname(fg.found('casmi26-v3-models/**/casmi/engine.py')[0])))
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
from dlm.sampler import Sampler
from casmi import fpnet, chem
from casmi.spectra import merge_spectra

torch.manual_seed(SHARD); np.random.seed(SHARD); __import__('random').seed(SHARD)
dev = 'cuda'
enc = {e: fg.load_encoder(fg.found(f'mist_{e}.pt')[0], dev) for e in ('msg', 'canopus')}
bank = fpnet.ModelBank([fg.found('fpnet_fold0.pt')[0]], device=dev)
bits = np.load(fg.found('casmi26-v2-pool/fp_bits.npy')[0])
sel = np.where(bits < 4096)[0]
print('fingerprint network bits', len(bits), 'Morgan r2 block', len(sel), 'nbits', bank.nbits, flush=True)
sampler = Sampler(os.environ.get('FRIGID_DECODER') or fg.found('DLM.ckpt')[0])
sampler.model.eval()
ann = fg.Annotator()
print(f'models ready {time.time() - T0:.0f}s', flush=True)

cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities']
tr = pd.read_parquet(fg.found('train.parquet')[0], columns=cols, filters=[('ingest_lib', '==', 'enveda-np-examples')])
mols = [(k, g) for k, g in tr.groupby('inchikey14', sort=True)]
mols = [mols[i] for i in np.random.default_rng(0).permutation(len(mols))][SHARD::N_SHARD]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
taut = rdMolStandardize.TautomerEnumerator()


def key14(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try:
        return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
    except Exception:
        return Chem.MolToInchiKey(m)[:14]


def fpnet_probs(rows):
    """Probabilities over the 4096 Morgan bits (0 outside the selected ones): single-spectrum and merged-per-polarity views, as the pipeline's channel."""
    sp = []
    for r in rows[:16]:
        ce = np.atleast_1d(np.asarray(r.collision_energy_ev, float)) if r.collision_energy_ev is not None else np.zeros(0)
        sp.append(dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float), mode=1 if r.ionization_mode == 'positive' else -1,
                       adduct=r.adduct, prec=float(r.precursor_mz), ce=float(ce.mean()) if len(ce) else np.nan, ce_n=len(ce) or 1))
    item = lambda s, mz, it, n: dict(mz=mz, it=it, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']), ce=0.0 if np.isnan(s['ce']) else s['ce'],
                                     ce_known=0.0 if np.isnan(s['ce']) else 1.0, n_merged=min(n, 8), mode=float(s['mode']))
    single = [item(s, *fpnet.prep_peaks(s['mz'], s['it'], s['prec']), s['ce_n']) for s in sp]
    merged = []
    for md in (1, -1):
        g = [s for s in sp if s['mode'] == md]
        if g:
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in g])
            prec = float(np.median([s['prec'] for s in g]))
            merged.append(item(dict(g[0], prec=prec), *fpnet.prep_peaks(mm, ii, prec), sum(s['ce_n'] for s in g)))
    z = 0.5 * (bank.logits_el(single)[0].mean(0) + bank.logits_el(merged)[0].mean(0))
    p = np.zeros(4096, np.float32)
    p[bits[sel]] = 1.0 / (1.0 + np.exp(-z[sel]))
    return p


def tani(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum() / max((a | b).sum(), 1)


# fingerprint quality on every molecule of this shard
TS = (0.1, 0.2, 0.3, 0.4, 0.5)
fp_rows, cache = [], {}
for k, g in mols:
    rows, r0 = list(g.itertuples()), g.iloc[0]
    truth = gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(r0.normalized_smiles))
    pf = fpnet_probs(rows)
    rec = dict(key=k, on_truth=int(truth.sum()), covered=float(truth[bits[sel]].sum() / max(truth.sum(), 1)), on_fpnet={t: int((pf >= t).sum()) for t in TS})
    for t in TS:
        rec[f'fpnet{t}'] = tani(pf >= t, truth)
    chosen = fg.choose_spectra(rows)
    pm = {}
    if chosen:
        for e in enc:
            p = fg.fp_probs([enc[e]], ann, r0.molecular_formula, chosen[0], chosen[1], dev)
            if p is not None:
                pm[e] = p
                rec[e] = tani(p >= fg.THRESHOLD, truth)
    cache[k] = (pf, pm, chosen)
    fp_rows.append(rec)
d = pd.DataFrame(fp_rows)
print(f'{len(d)} molecules; {time.time() - T0:.0f}s; truth on-bits {d.on_truth.mean():.1f}, covered by the network {d.covered.mean():.3f}', flush=True)
print('mean Tanimoto to truth:', {c: round(float(d[c].mean()), 3) for c in d.columns if c.startswith('fpnet') or c in enc}, flush=True)
print('mean on-bits:', {t: float(np.mean([r['on_fpnet'][t] for r in fp_rows])) for t in TS}, flush=True)

FPT = float(d[[f'fpnet{t}' for t in TS]].mean().idxmax().replace('fpnet', ''))
print('best FPNet threshold', FPT, flush=True)
VARIANTS = ('fpnet', 'msg', 'canopus', 'fpnet_msg')
_dec = os.environ.get('FRIGID_DECODER')
TAG = ('_ft_' + os.path.basename(_dec).replace('DLM_', '').replace('.ckpt', '')) if _dec else ''
res, out_file = {v: [] for v in VARIANTS}, f'{fg.WORK}/frigid_eval_{SHARD}{TAG}.json'
for done, (k, g) in enumerate(mols):
    if time.time() - T0 > BUDGET:
        break
    r0 = g.iloc[0]
    truth = key14(r0.normalized_smiles)
    pf, pm, _ = cache[k]
    for name in VARIANTS:
        t = time.time()
        if name == 'fpnet':
            probs, thr = pf, FPT
        elif name == 'fpnet_msg':      # the network where it has the bit, the encoder elsewhere
            if 'msg' not in pm: res[name].append(dict(key=k, rr=0.0, n=0, secs=0.0, truth=truth, gen=[])); continue
            probs = (pm['msg'] >= fg.THRESHOLD).astype(np.float32)
            probs[bits[sel]] = (pf[bits[sel]] >= FPT).astype(np.float32)
            thr = 0.5
        else:
            if name not in pm: res[name].append(dict(key=k, rr=0.0, n=0, secs=0.0, truth=truth, gen=[])); continue
            probs, thr = pm[name], fg.THRESHOLD
        rr, got = 0.0, []
        try:
            got = fg.generate(sampler, probs, r0.molecular_formula, n_required=25, max_attempts=96, batch_size=48, threshold=thr)
            got.sort(key=lambda x: -x[2])
            for i, (s, _, _) in enumerate(got):
                if key14(s) == truth:
                    rr = 1.0 / (i + 1); break
        except Exception as e:
            print('failed', name, k, repr(e)[:300], flush=True)
        res[name].append(dict(key=k, rr=rr, n=len(got), secs=time.time() - t, truth=truth, gen=got))
    if (done + 1) % 5 == 0:
        line = [f'{time.time() - T0:.0f}s {done + 1} mols']
        for name, v in res.items():
            x = pd.DataFrame(v)
            line.append(f'{name}: hit {(x.rr > 0).mean():.3f} top1 {(x.rr == 1).mean():.3f} mrr {x.rr.mean():.3f} | n {x.n.mean():.1f} {x.secs.mean():.1f}s')
        print('\n  '.join(line), flush=True)
        json.dump(res, open(out_file, 'w'))
json.dump(res, open(out_file, 'w'))
json.dump(fp_rows, open(f'{fg.WORK}/frigid_fp_{SHARD}{TAG}.json', 'w'), default=str)
print('done', flush=True)
