"""Provenance: original.

PubChem-isomer benchmark of the released augmented MIST encoders: python mist_aug_bench.py <role> <config.json>.

Same molecules, windows, spectra and ranking as the Nov 12 baseline (pcisomer_inputs.py, 'bench' mode: the [M+H]+
spectra of bench_pc_<group>.json, rank of the truth by cosine between unit Morgan r2 4096 fingerprints and the mean unit
prediction, ties half). Roles: `ours` predicts with our retrained encoders (FRIGID's samgoldman MIST, mist_data
annotation, as the baseline); `aug` predicts with msg-aug / canopus-aug through mist_aug.py in every featurisation mode,
plus mode 'mdata' (mist_data annotation and merge, 10 peaks); `main` fingerprints the windows, runs both roles in their
own processes and writes the table per group, also for the molecules whose InChIKey first block is not among the
MassSpecGym training structures (msg_compact train `structure_ids.npy`).
"""
import glob, json, os, subprocess, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

T0 = time.time()
say = lambda *a: print(f'[{time.time() - T0:.0f}s]', *a, flush=True)
INPUT = os.environ.get('CASMI_INPUT', '/kaggle/input')


def found(pattern):
    return sorted(glob.glob(INPUT + '/**/' + pattern, recursive=True))


def molecules():
    import pandas as pd
    out = []
    for g, name in (('np', 'bench_pc_np.json'), ('enveda-180', 'bench_pc_enveda.json')):
        for m in json.load(open(found(name)[0]))['molecules']:
            out.append(dict(m, group=g))
    form = pd.read_csv(found('molecules.csv')[0]).set_index('mid').formula.to_dict()
    for m in out:
        m['formula'] = form[m['mid']]
    return out


def role_ours(cfg):
    import frigid_gen as fg
    import mist_data as md
    fg.bootstrap()
    import torch
    torch.set_num_threads(cfg['workers'])
    out = {}
    for name, peaks in cfg['ours']:
        enc = fg.load_encoder(fg.found(f'mist_{name}.pt')[0], 'cpu')
        got = {}
        for m in molecules():
            root = md.formula_vector(m['formula'])
            grid = None if root is None else md.heavy_grid(root)
            ann = [] if grid is None else [md.annotate(root, grid, s['mz'], s['it'], md.IONS['[M+H]+'][1]) for s in m['spectra']]
            ann = [x for x in ann if x is not None]
            if ann:
                with torch.no_grad():
                    p = enc(md.collate([md.merge([x[0] for x in ann], [x[1] for x in ann], peaks) + (0, root)]))[0][0].float().numpy()
                got[m['mid']] = (p / max(np.linalg.norm(p), 1e-9)).tolist()
        out[name] = got
        say('ours', name, len(got))
    json.dump(out, open(cfg['tmp'] + '/ours.json', 'w'))


def role_aug(cfg):
    import mist_aug as ma
    import mist_data as md
    import torch
    torch.set_num_threads(cfg['workers'])
    ma.setup()
    out = {}
    for name in cfg['aug']:
        model = ma.load(name)
        for mode in cfg['modes']:
            got, t = {}, time.time()
            for m in molecules():
                specs = [(s['mz'], s['it']) for s in m['spectra']]
                prec = float(np.median([s['prec'] for s in m['spectra']]))
                if mode == 'mdata':
                    root = md.formula_vector(m['formula'])
                    grid = None if root is None else md.heavy_grid(root)
                    ann = [] if grid is None else [md.annotate(root, grid, mz, it, md.IONS['[M+H]+'][1]) for mz, it in specs]
                    ann = [x for x in ann if x is not None]
                    if not ann:
                        continue
                    with torch.no_grad():
                        p = model(md.collate([md.merge([x[0] for x in ann], [x[1] for x in ann], 10) + (0, root)]))[0][0].float().numpy()
                    got[m['mid']] = ma.unit(p).tolist()
                else:
                    items = ma.items_for(specs, prec, m['formula'], '[M+H]+', mode)
                    if items:
                        got[m['mid']] = ma.unit(ma.predict([model], items).mean(0)).tolist()
            out[f'{name}/{mode}'] = got
            say('aug', name, mode, len(got), f'{time.time() - t:.0f}s')
    json.dump(out, open(cfg['tmp'] + '/aug.json', 'w'))


def _fp(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8)) if m is not None else np.zeros(512, np.uint8))
    return np.stack(out)


def rank_in(F, ti, p):
    u, inv = np.unique(F, axis=0, return_inverse=True)
    U = np.unpackbits(u, axis=1).astype(np.float32)
    s = ((U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)) @ p)[inv.ravel()]
    return 1 + float((s > s[ti]).sum()) + 0.5 * float((s == s[ti]).sum() - 1)


def stats(r):
    r = np.array(r, float)
    if not len(r):
        return dict(n=0)
    return dict(n=len(r), top1=round(float((r <= 1).mean()), 4), mrr=round(float((1 / r).mean()), 4), top5=round(float((r <= 5).mean()), 4),
                top25=round(float((r <= 25).mean()), 4))


def glacier_compare():
    """Tensors of Zenodo's glacier_msg.ckpt against the pipeline's GLACIER (casmi26-glacier/ckpt/glacier.pt), by content hash."""
    import hashlib, torch

    def tensors(path):
        try:
            ck = torch.load(path, map_location='cpu', weights_only=True)
        except Exception:
            ck = torch.load(path, map_location='cpu', weights_only=False)
        sd = ck.get('state_dict', ck.get('model', ck)) if isinstance(ck, dict) else ck
        sd = {k: v for k, v in sd.items() if hasattr(v, 'shape')}
        hp = {k: ck[k] for k in ('hyper_parameters', 'config', 'step', 'epoch') if isinstance(ck, dict) and k in ck}
        return {hashlib.sha256(v.float().contiguous().numpy().tobytes()).hexdigest(): (k, tuple(v.shape)) for k, v in sd.items()}, hp, sum(v.numel() for v in sd.values())

    a, b = found('glacier_msg.ckpt'), found('casmi26-glacier/**/glacier.pt')
    if not a or not b:
        return dict(missing=dict(zenodo=a, pipeline=b))
    (ta, ha, na), (tb, hb, nb) = tensors(a[0]), tensors(b[0])
    return dict(zenodo=a[0], pipeline=b[0], zenodo_tensors=len(ta), pipeline_tensors=len(tb), zenodo_params=int(na), pipeline_params=int(nb),
                identical=len(set(ta) & set(tb)), zenodo_hparams=str(ha)[:3000], pipeline_hparams=str(hb)[:3000])


def role_main(cfg):
    import pandas as pd
    os.makedirs(cfg['tmp'], exist_ok=True)
    gl = glacier_compare()
    say('glacier', json.dumps(gl, default=str)[:4000])
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    me = os.path.abspath(__file__)
    procs = [subprocess.Popen([sys.executable, me, r, sys.argv[2]], env=env) for r in ('ours', 'aug')]
    st = pd.read_csv(found('structures.csv')[0], usecols=['pid', 'smiles'])
    chunks = [st.smiles.values[i:i + 5000] for i in range(0, len(st), 5000)]
    with Pool(cfg['workers']) as pool:
        F = np.concatenate(pool.map(_fp, chunks))
    row = dict(zip(st.pid.values, range(len(st))))
    say('fingerprints', F.shape)
    assert all(p.wait() == 0 for p in procs)
    probs = {**json.load(open(cfg['tmp'] + '/ours.json')), **json.load(open(cfg['tmp'] + '/aug.json'))}
    mols = molecules()
    ids = {}
    for tag, pat in (('msg_train', 'compact/msg/train/**/'), ('msg_all', 'compact/msg/**/'), ('canopus_train', 'compact/canopus/train/**/')):
        ids[tag] = set(np.concatenate([np.load(p).astype(str) for p in found(pat + 'structure_ids.npy')]).tolist())
    say('structure ids', {k: len(v) for k, v in ids.items()})
    combos = {}
    for mode in cfg['modes']:
        combos[f'msg/{mode}'] = [f'msg/{mode}']
        combos[f'canopus/{mode}'] = [f'canopus/{mode}']
        combos[f'msg+canopus/{mode}'] = [f'msg/{mode}', f'canopus/{mode}']
        combos[f'msg+canopus+nc1+nfm/{mode}'] = [f'msg/{mode}', f'canopus/{mode}', 'nc1', 'nfm']
        combos[f'msg+nc1+nfm/{mode}'] = [f'msg/{mode}', 'nc1', 'nfm']
        combos[f'canopus+nc1+nfm/{mode}'] = [f'canopus/{mode}', 'nc1', 'nfm']
    combos['nc1+nfm'] = ['nc1', 'nfm']
    rows = []
    for m in mols:
        win = [row[p] for p in m['window']]
        ti = m['window'].index(m['truth_pid'])
        r = {}
        for c, encs in combos.items():
            if all(m['mid'] in probs[e] for e in encs):
                p = np.mean([np.asarray(probs[e][m['mid']], np.float32) for e in encs], 0)
                r[c] = rank_in(F[win], ti, p / max(np.linalg.norm(p), 1e-9))
        rows.append(dict(mid=m['mid'], group=m['group'], window=len(win), in_msg_train=m['mid'] in ids['msg_train'], in_msg_any=m['mid'] in ids['msg_all'],
                         in_canopus_train=m['mid'] in ids['canopus_train'], ranks=r))
    subsets = {'all': lambda x: True, 'not_msg_train': lambda x: not x['in_msg_train'], 'not_msg_any': lambda x: not x['in_msg_any']}
    table = {}
    for g in ('np', 'enveda-180', 'all'):
        for sname, f in subsets.items():
            sub = [x for x in rows if g in ('all', x['group']) and f(x)]
            table[f'{g}|{sname}'] = {c: stats([x['ranks'][c] for x in sub if c in x['ranks']]) for c in combos}
            table[f'{g}|{sname}']['molecules'] = len(sub)
    json.dump(dict(config=cfg, glacier=gl, table=table, molecules=rows), open(cfg['out'], 'w'), indent=1, default=str)
    say('membership', {g: dict(n=sum(x['group'] == g for x in rows), msg_train=sum(x['group'] == g and x['in_msg_train'] for x in rows),
                               msg_any=sum(x['group'] == g and x['in_msg_any'] for x in rows), canopus_train=sum(x['group'] == g and x['in_canopus_train'] for x in rows))
                           for g in ('np', 'enveda-180')})
    for key, t in table.items():
        say(key, 'molecules', t.pop('molecules'))
        for c, s in t.items():
            print(f'   {c:34s} n {s.get("n", 0):4d}  top1 {s.get("top1", float("nan")):.4f}  mrr {s.get("mrr", float("nan")):.4f}  top5 {s.get("top5", float("nan")):.4f}', flush=True)


if __name__ == '__main__':
    CFG = json.load(open(sys.argv[2]))
    {'ours': role_ours, 'aug': role_aug, 'main': role_main}[sys.argv[1]](CFG)
