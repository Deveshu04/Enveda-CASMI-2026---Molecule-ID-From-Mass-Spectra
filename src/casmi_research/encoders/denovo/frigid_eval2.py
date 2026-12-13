"""Provenance: original.

Generation hit rates of released and retrained MIST encoders on structures held out of the retraining (mist_data.py). All encoders read
the same annotated spectra and feed the same decoder settings, so differences come from the fingerprint. FRIGID_SHARD=i/n selects a slice
for one GPU; FRIGID_ENCODERS is a json list of [name, peaks, threshold or null for the one in the checkpoint]. FRIGID_DECODER names another
decoder checkpoint, FRIGID_GROUPS the hold-out groups, FRIGID_ATTEMPTS the samples per molecule and FRIGID_TAG the output file; molecules come
in the same order whatever the settings, so runs compare molecule by molecule.
"""
import itertools, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frigid_gen as fg
from mist_data import merge, collate

BUDGET = float(os.environ.get('FRIGID_BUDGET', 1500))
SHARD, N_SHARD = map(int, os.environ.get('FRIGID_SHARD', '0/1').split('/'))
ENCODERS = json.loads(os.environ['FRIGID_ENCODERS'])
GROUPS = tuple(os.environ.get('FRIGID_GROUPS', 'np,riken,pluskal_ms2,enveda-180').split(','))
ATTEMPTS, TAG = int(os.environ.get('FRIGID_ATTEMPTS', 96)), os.environ.get('FRIGID_TAG', '')
T0 = time.time()
fg.bootstrap()
import torch
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from dlm.sampler import Sampler

np.random.seed(SHARD); torch.manual_seed(SHARD); __import__('random').seed(SHARD)
dev = 'cuda'
enc, thr = {}, {}
for name, peaks, t in ENCODERS:
    path = fg.found(f'mist_{name}.pt')[0]
    enc[name] = fg.load_encoder(path, dev)
    thr[name] = t if t is not None else float(torch.load(path, map_location='cpu', weights_only=True)['threshold'])
sampler = Sampler(os.environ.get('FRIGID_DECODER') or fg.found('DLM.ckpt')[0])
sampler.model.eval()
print(f'models ready {time.time() - T0:.0f}s; thresholds {thr}', flush=True)

D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
mols = pd.read_parquet(f'{D}/mols.parquet')
load = lambda n: np.load(f'{D}/{n}.npy')
fp_all, root_all, spec_start, peak_form, peak_int, spec_order = (load(n) for n in ('fp', 'root', 'spec_start', 'peak_form', 'peak_int', 'spec_order'))
group_start, group_mol, group_ion = (load(n) for n in ('group_start', 'group_mol', 'group_ion'))


def first_positive(mol):
    """The molecule's adduct group with the lowest ion slot, if that slot is a positive one."""
    g = np.flatnonzero(group_mol == mol)
    return g[0] if len(g) and group_ion[g[0]] <= 4 else None


rng = np.random.default_rng(0)
order = []
for name in GROUPS:
    ids = np.flatnonzero(mols.group.values == name)
    order.append([(name, i) for i in rng.permutation(ids)])
rows = [x for tup in itertools.zip_longest(*order) for x in tup if x][SHARD::N_SHARD]        # one of each group in turn
print(len(rows), 'molecules queued', flush=True)


def key14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


res, out_file = [], f'{fg.WORK}/frigid_eval2{TAG}_{SHARD}.json'
for done, (group, i) in enumerate(rows):
    if time.time() - T0 > BUDGET:
        break
    g = first_positive(i)
    if g is None:
        continue
    r = mols.iloc[i]
    truth, truth_fp = key14(r.smiles), np.unpackbits(fp_all[i]).astype(bool)
    ids = spec_order[group_start[g]:group_start[g + 1]]
    forms, ints = [peak_form[spec_start[s]:spec_start[s + 1]] for s in ids], [peak_int[spec_start[s]:spec_start[s + 1]] for s in ids]
    for name, peaks, _ in ENCODERS:
        t = time.time()
        f, v = merge(forms, ints, peaks)
        batch = collate([(f, v, group_ion[g], root_all[i])])
        with torch.no_grad():
            probs = enc[name]({k: x.to(dev) for k, x in batch.items()})[0][0].float().cpu().numpy()
        pred = probs >= thr[name]
        tani = float((pred & truth_fp).sum() / max((pred | truth_fp).sum(), 1))
        got = fg.generate(sampler, probs, r.formula, n_required=25, max_attempts=ATTEMPTS, batch_size=48, threshold=thr[name])
        got.sort(key=lambda x: -x[2])
        rr = next((1.0 / (j + 1) for j, x in enumerate(got) if key14(x[0]) == truth), 0.0)
        res.append(dict(group=group, key=r.key, encoder=name, tani=tani, rr=rr, n=len(got), top_sim=got[0][2] if got else 0.0, secs=time.time() - t, gen=got[:25], truth=truth))
    if (done + 1) % 4 == 0:
        x = pd.DataFrame(res)
        s = x.groupby(['group', 'encoder']).agg(n=('rr', 'size'), hit=('rr', lambda a: (a > 0).mean()), top1=('rr', lambda a: (a == 1).mean()), tani=('tani', 'mean'), secs=('secs', 'mean')).round(3)
        print(f'{time.time() - T0:.0f}s\n{s}', flush=True)
        json.dump(res, open(out_file, 'w'))
json.dump(res, open(out_file, 'w'))
print('done', flush=True)
