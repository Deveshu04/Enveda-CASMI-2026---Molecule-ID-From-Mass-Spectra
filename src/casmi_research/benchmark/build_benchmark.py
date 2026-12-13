"""Provenance: original.

Writes the Kaggle GPU kernel casmi26-bench-r1 into runs/kernels/bench_r1/: the rank-1 scorers of the community pipeline C17
(V10, V9, V7-CrossPhys, V11) with their held-out (stage 1, scaffold-disjoint) checkpoints on the molecules those
checkpoints never saw, next to the CSSM, FPNet, GLACIER and ICEBERG scores our A100 re-judge jobs already computed.

    python src/casmi_research/benchmark/build_benchmark.py

Needs src/casmi_research/benchmark/scoring_region.py: the scoring block of the notebook's e160 cell (from `_dev = ...` to the V11 audit
line), dedented and otherwise unchanged. Output of the kernel: bench_r1.csv, one row per molecule and candidate (the 25
candidates with the best channel score fpnet_z + 0.25 doc_z, plus the truth when it is not among them).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'runs' / 'kernels' / 'bench_r1'
BASE_META = ROOT / 'ref' / 'cosmorin-0532' / 'kernel-metadata.json'   # C17 pulled with `kaggle kernels pull -m`
SETS = [('', '9a188d83f05b'), ('-s2', '9a188d83f05b')] + [(f'-s{i}', '0a2037dc0cee') for i in (3, 4, 5, 6)]
JN = ['v7-xinst', 'v7-crossphys', 'v9-fwdfrag', 'v10-fwdfrag', 'v11-isomercross']

MAIN = r'''
import gc, glob, importlib, json, math, os, sys, time, types
T0 = time.time()
D = '/tmp/bench'
os.makedirs(D, exist_ok=True)
for name, text in CODE.items():
    with open(os.path.join(D, name), 'w', encoding='utf8', newline='') as f:
        f.write(text)
sys.path.insert(0, D)
import train_ranker as TR
import numpy as np, pandas as pd, torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
IN = '/kaggle/input'
log = lambda *a: print(f'[{(time.time() - T0) / 60:6.1f} min]', *a, flush=True)


def one(pattern):
    hits = sorted(glob.glob(os.path.join(IN, '**', pattern), recursive=True))
    assert hits, pattern
    return hits[0]


held = pd.read_csv(one('cv_excluded_train_inchikey14.csv'))
role = dict(zip(held.inchikey14, held.cv_holdout_role))
ck = dict(v10=one('best_validation_v10_fwdfrag.pt'), v9=one('best_validation_v9_fwdfrag.pt'), cp=one('best_validation_crossphys.pt'),
          v7g=one('v7_g_xinst_best/final_model.pt'), v11=one('best_validation_v11_isomercross.pt'))
for p in (os.path.dirname(ck['v11']), os.path.dirname(ck['v10']), os.path.dirname(ck['v9']), os.path.dirname(ck['cp']),
          os.path.dirname(os.path.dirname(ck['v7g']))):
    if p not in sys.path:
        sys.path.insert(0, p)


def score(lists, rows):
    import glob as _g, math as _m, time as _t
    from collections import defaultdict
    formula = {}

    def identify(s):
        if s not in formula:
            m = Chem.MolFromSmiles(s)
            formula[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ''
        return s, formula[s]
    ns = dict(_ig_np=np, _ig_torch=torch, _ig_math=math, _ig_dd=defaultdict, _ig_Chem=Chem, _ig_time=time, _audit={},
              _top25_by_mid=lists, _qrows=rows, _identify=identify, _v10_ckpts=[ck['v10']], _v9_hits=[ck['v9']], _cp_hits=[ck['cp']],
              _v7g_hits=[ck['v7g']], _v11_ckpts=[(ck['v11'], 1.0)])
    for alias, mod in (('_mk', 'magma_v2_kit'), ('_v6k', 'v6_phys_kit'), ('_v7k', 'v7_xinst_kit'), ('_v7c', 'v7_crossphys_kit'),
                       ('_v9k', 'v9_fwdfrag_kit'), ('_v10k', 'v10_fwdfrag_kit'), ('_v11k', 'v11_isomer_crossphys_kit')):
        ns[alias] = importlib.import_module(mod)
    exec(compile(REGION, 'score_region.py', 'exec'), ns)
    return {k: ns[f'_{k}_out'] for k in ('v10', 'v9', 'cp', 'v11')}, ns['_audit']


frames, rows = [], {}
for suffix, campaign in SETS:
    specs = {k: f'your-username/casmi26-rejudge-{k}{suffix}' for k in TR.MARKERS}
    inp = TR.load(TR.locate(IN, specs), campaign)
    keep = {x['mid'] for x in inp['items'] if x['mid'][2:] in role}
    inp['items'] = [x for x in inp['items'] if x['mid'] in keep]
    inp['mols'] = [m for m in inp['mols'] if m['mid'] in keep]
    for k in ('fp', 'cssm', 'cands', 'fpm'):
        inp[k] = inp[k][inp[k].mid.isin(keep)].reset_index(drop=True)
    df, info = TR.table(inp)
    doc = inp['cands'].assign(doc=pd.to_numeric(inp['cands'].doc, errors='coerce').fillna(0.0)).groupby(['mid', 'smiles']).doc.max()
    df = df[['mid', 'smiles', 'lib', 'truth', 'proxy_leader', 'train'] + TR.RAW].merge(doc.reset_index(), how='left', on=['mid', 'smiles'])
    df['doc'] = df.doc.fillna(0.0)
    df['channel'] = np.nan
    for _, g in df.groupby('mid', sort=False):
        df.loc[g.index, 'channel'] = TR.channel(g.fpnet.to_numpy(), g.doc.to_numpy())
    df['channel_rank'] = df.groupby('mid').channel.rank(ascending=False, method='first')
    df = df[(df.channel_rank <= 25) | df.truth].sort_values(['mid', 'channel_rank'])
    df['role'] = df.mid.str[2:].map(role)
    df['set'] = suffix or '-s1'
    frames.append(df)
    for m in inp['mols']:
        rows[m['mid']] = [types.SimpleNamespace(precursor_mz=s['prec'], ms2_mzs=s['mz'], ms2_normalized_intensities=s['it'], adduct=s['adduct'],
                                                ionization_mode='positive', collision_energy_ev=s['ce']) for s in m['spectra']]
    log(f'set {suffix or "-s1"}: {len(keep)} held-out molecules, {len(df)} rows, truth in list {int(df.truth.sum())}')
    del inp
    gc.collect()
    if len(frames) == 1:
        sample = {m: g.smiles.tolist() for m, g in list(df.groupby('mid', sort=False))[:4]}
        out, audit = score(sample, rows)
        log('smoke', audit, {k: len(v) for k, v in out.items()})
        assert all(len(v) == len(sample) for v in out.values())

df = pd.concat(frames, ignore_index=True).drop_duplicates(['mid', 'smiles'])
lists = {m: g.smiles.tolist() for m, g in df.groupby('mid', sort=False)}
df.to_csv('/kaggle/working/bench_r1_partial.csv', index=False)
mids, done = list(lists), {k: {} for k in ('v10', 'v9', 'cp', 'v11')}
for a in range(0, len(mids), 150):
    part = {m: lists[m] for m in mids[a:a + 150]}
    out, audit = score(part, rows)
    for k in done:
        done[k].update(out[k])
    log(f'{min(a + 150, len(mids))}/{len(mids)}', audit)
for k in done:
    df[k] = [done[k].get(m, {}).get(s) for m, s in zip(df.mid, df.smiles)]
df['formula'] = [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in df.smiles]
df.to_csv('/kaggle/working/bench_r1.csv', index=False)
log('done', df.shape, df[['v10', 'v9', 'cp', 'v11', 'gl', 'ice', 'cssm', 'fpnet']].notna().mean().round(4).to_dict())
for k in ('channel', 'fpnet', 'cssm', 'gl', 'ice', 'v10', 'v9', 'cp', 'v11'):
    best = df.loc[df.groupby('mid')[k].idxmax().dropna()]
    log(f'top-1 {k:8s} all {best.truth.mean():.4f}', best.groupby('lib').truth.mean().round(3).to_dict())
'''


def main():
    code = {n: (ROOT / 'src' / 'casmi_research' / 'rejudge' / n).read_text(encoding='utf-8') for n in ('rejudge_features.py', 'train_ranker.py')}
    region = Path(__file__).with_name('scoring_region.py').read_text(encoding='utf-8')
    src = f'CODE = {code!r}\nREGION = {region!r}\nSETS = {SETS!r}\n' + MAIN
    compile(src, 'casmi26-bench-r1.py', 'exec')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'casmi26-bench-r1.py').write_text(src, encoding='utf-8', newline='\n')
    base = json.loads(BASE_META.read_text())
    meta = dict(id='your-username/casmi26-bench-r1', title='casmi26-bench-r1', code_file='casmi26-bench-r1.py', language='python',
                kernel_type='script', is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                dataset_sources=[f'your-username/casmi26-rejudge-{k}{s}' for s, _ in SETS for k in ('trainset', 'fpnet', 'ice', 'gl', 'cssm')]
                + [f'jnliang/casmi26-scorer-{x}' for x in JN] + ['jnliang/casmi26-scorers-training-code', 'metric/rdkit-2026-3-3-wheel'],
                competition_sources=[], kernel_sources=[], model_sources=[], docker_image=base['docker_image'], machine_shape=base['machine_shape'])
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(OUT, len(src), 'bytes,', len(meta['dataset_sources']), 'datasets')


if __name__ == '__main__':
    main()
