"""Provenance: original.

Inputs of the PubChem-isomer benchmark of the ICEBERG simulator: python pcisomer_inputs.py <config.json>.
Molecules: hold-outs of mist_data.py (never trained by the MIST encoders), all of the np group and the enveda-180 group in crc32 order,
with an [M+H]+ spectrum of their own library at 20, 40 or 60 eV or their merge (up to 6, chosen by crc32 as src/casmi_research/isomers/atlas/build_inputs.py).
Candidates: every PubChem structure of the true formula within 10 ppm (as mist_retrieval.py), one per InChIKey first block, plus the truth.
A molecule with more than `cap` candidates is dropped; enveda-180 molecules are added until `enveda` or the structure `budget` is reached.
Writes the atlas formats (structures.csv, bench_pc_<group>.json), molecules.csv, and the MIST baseline on the same windows.
"""
import json, os, sys, time, zlib
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import frigid_gen as fg
import mist_data as md

PPM, CHUNK, PID0, MAX_SPECTRA = 10.0, 2000, 7_000_000, 6
GRID = {(20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)}
LIB = {'np': 'enveda-np-examples', 'enveda-180': 'enveda-180'}
NAME = {'np': 'bench_pc_np', 'enveda-180': 'bench_pc_enveda'}
POSITIVE = {0, 1, 2, 3, 4}
COLS = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']


def crc(s):
    return zlib.crc32(s.encode())


def scan(args):
    """(InChIKey first block, canonical SMILES, exact mass, heavy atoms, packed Morgan r2 4096) of the SMILES with `formula`."""
    smis, formula = args
    if fg.SITE not in sys.path:
        sys.path.insert(0, fg.SITE)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula, CalcExactMolWt
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None and CalcMolFormula(m) == formula:
            k = Chem.MolToInchiKey(m)[:14]
            if k:
                out.append((k, Chem.MolToSmiles(m), CalcExactMolWt(m), m.GetNumHeavyAtoms(), np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8)).tobytes()))
    return out


def bench_spectra(path, keys_of_lib):
    """key -> up to 6 usable [M+H]+ spectra of the structure from its own library, in the atlas format."""
    pf = pq.ParquetFile(path)
    li, start, parts = pf.schema_arrow.names.index('ingest_lib'), 0, []
    for g in range(pf.metadata.num_row_groups):
        n, s = pf.metadata.row_group(g).num_rows, pf.metadata.row_group(g).column(li).statistics
        if s is None or any(s.min <= lib <= s.max for lib in keys_of_lib):
            t = pf.read_row_group(g, columns=COLS).to_pandas()
            t.index = np.arange(start, start + n)
            keep = np.zeros(n, bool)
            for lib, keys in keys_of_lib.items():
                keep |= (t.ingest_lib.values == lib) & t.inchikey14.isin(list(keys)).values
            t = t[keep & (t.adduct.values == '[M+H]+') & (t.ionization_mode.values == 'positive')].copy()
            t['ce'] = [tuple(float(x) for x in v) if v is not None else () for v in t.collision_energy_ev]
            parts.append(t[t.ce.isin(GRID)])
        start += n
    sp, out = pd.concat(parts), {}
    for key, g in sp.groupby('inchikey14', sort=True):
        g = g.iloc[np.argsort([crc(f'{key}:{i}') for i in g.index], kind='stable')[:MAX_SPECTRA]]
        out[key] = [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities], prec=float(r.precursor_mz),
                         adduct='[M+H]+', ce=list(r.ce)) for r in g.itertuples()]
    return out


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def rank_in(F, ti, p):
    """Rank of row `ti` of the packed fingerprints F by cosine to p; ties count half, as atlas_bench.rank_of."""
    u, inv = np.unique(F, axis=0, return_inverse=True)
    s = (unit(np.unpackbits(u, axis=1).astype(np.float32)) @ p)[inv.ravel()]
    return 1 + float((s > s[ti]).sum()) + 0.5 * float((s == s[ti]).sum() - 1)


def stats(r, n):
    r, n = np.array(r, float), np.array(n, float)
    if not len(r):
        return dict(molecules=0)
    return dict(molecules=len(r), mrr=round(float((1 / r).mean()), 4), mrr25=round(float(np.where(r <= 25, 1 / r, 0).mean()), 4),
                top1=round(float((r <= 1).mean()), 4), top5=round(float((r <= 5).mean()), 4), top25=round(float((r <= 25).mean()), 4),
                median_window=float(np.median(n)), chance_top1=round(float((1 / n).mean()), 4))


if __name__ == '__main__':
    T0 = time.time()
    cfg = json.load(open(sys.argv[1]))
    OUT = cfg['out']
    os.makedirs(OUT, exist_ok=True)
    say = lambda *a: print(f'[{time.time() - T0:.0f}s]', *a, flush=True)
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
    D = os.path.dirname(fg.found('mist_data/mols.parquet')[0])
    mols = pd.read_parquet(f'{D}/mols.parquet')
    mols['m'] = np.arange(len(mols))
    held = {g: mols[mols.group == g].assign(crc=lambda x: [crc(k) for k in x.key]).sort_values('crc', kind='stable') for g in LIB}
    say('hold-outs', {g: len(x) for g, x in held.items()}, 'pc rows', len(mass))
    train = max(fg.found('train.parquet'), key=os.path.getsize)
    spectra = bench_spectra(train, {LIB[g]: set(x.key) for g, x in held.items()})
    say('molecules with usable spectra', {g: int(x.key.isin(spectra).sum()) for g, x in held.items()})
    elig = pd.concat([x[x.key.isin(spectra)] for x in held.values()])
    truths = dict(zip(elig.key, pool.map(scan, [([s], f) for s, f in zip(elig.smiles, elig.formula)], chunksize=16)))

    fg.bootstrap()
    import torch
    torch.set_num_threads(cfg['workers'])
    load = lambda n: np.load(f'{D}/{n}.npy')
    root_all, spec_start, peak_form, peak_int, spec_order = (load(n) for n in ('root', 'spec_start', 'peak_form', 'peak_int', 'spec_order'))
    group_start, group_mol, group_ion = (load(n) for n in ('group_start', 'group_mol', 'group_ion'))
    gi = pd.DataFrame({'g': np.arange(len(group_mol)), 'm': group_mol, 'i': group_ion})
    pos_group = gi[gi.i.isin(POSITIVE)].groupby('m').g.first().to_dict()

    def item_pos(m):
        g = pos_group.get(m)
        if g is None:
            return None
        ids = spec_order[group_start[g]:group_start[g + 1]]
        return [peak_form[spec_start[s]:spec_start[s + 1]] for s in ids], [peak_int[spec_start[s]:spec_start[s + 1]] for s in ids], int(group_ion[g]), root_all[m]

    def item_bench(m, specs):
        root = root_all[m]
        grid = md.heavy_grid(root)
        got = [] if grid is None else [md.annotate(root, grid, s['mz'], s['it'], md.IONS['[M+H]+'][1]) for s in specs]
        got = [x for x in got if x is not None]
        return ([x[0] for x in got], [x[1] for x in got], 0, root) if got else None

    items = {'pos': {m: item_pos(m) for m in elig.m}, 'bench': {m: item_bench(m, spectra[k]) for m, k in zip(elig.m, elig.key)}}
    probs = {}
    for name, peaks in cfg['encoders']:
        enc = fg.load_encoder(fg.found(f'mist_{name}.pt')[0], 'cpu')
        for mode, its in items.items():
            ms = [m for m, x in its.items() if x is not None]
            with torch.no_grad():
                P = np.concatenate([enc(md.collate([md.merge(*its[m][:2], peaks) + its[m][2:] for m in ms[i:i + 64]]))[0].float().numpy()
                                    for i in range(0, len(ms), 64)])
            probs[name, mode] = dict(zip(ms, unit(P)))
        del enc
        say(name, 'predicted', {mode: len(v) for (e, mode), v in probs.items() if e == name})

    cache, REG, kept, log = {}, {}, [], []

    def isomers(formula):
        if formula not in cache:
            smis, got = window(float(md.formula_vector(formula).astype(float) @ md.MONO)), {}
            for part in pool.imap(scan, [(smis[j:j + CHUNK], formula) for j in range(0, len(smis), CHUNK)]):
                for k, *rest in part:
                    got.setdefault(k, tuple(rest))
            cache[formula] = (got, len(smis))
        return cache[formula]

    for g, limit in (('np', cfg.get('np_limit')), ('enveda-180', cfg['enveda'])):
        stop = None
        for r in held[g].itertuples():
            row = dict(mid=r.key, group=g, crc=r.crc, formula=r.formula, n_spectra=len(spectra.get(r.key, [])), status='', window=0, mass_window=0, in_pc=None)
            log.append(row)
            if stop or (limit is not None and sum(x['group'] == g for x in kept) >= limit):
                row['status'] = stop or 'not needed'
                continue
            if r.key not in spectra:
                row['status'] = 'no usable spectrum'
                continue
            if not truths[r.key]:
                row['status'] = 'truth formula mismatch'
                continue
            tk, *truth = truths[r.key][0]
            got, row['mass_window'] = isomers(r.formula)
            win = dict(got)
            row['in_pc'], row['truth_key_differs'] = tk in got, tk != r.key
            win[tk] = tuple(truth)
            row['window'] = len(win)
            if len(win) > cfg['cap']:
                row['status'] = f"over {cfg['cap']} isomers"
                continue
            new = sum(k not in REG for k in win)
            if len(REG) + new > cfg['budget']:
                row['status'] = stop = 'over the structure budget'
                continue
            for k, v in win.items():
                REG.setdefault(k, list(v) + [0])
            REG[tk][:4], REG[tk][4] = list(truth), 1
            row['status'] = 'kept'
            kept.append(dict(row, truth_key=tk, keys=list(win)))
            if len(kept) % 10 == 0:
                say(len(kept), 'kept', len(REG), 'structures', g, 'last window', len(win))
    say('selection', pd.DataFrame(log).groupby(['group', 'status']).size().to_dict())

    kept.sort(key=lambda x: (x['window'], x['crc']))
    order = {}
    for x in kept:
        for k in x['keys']:
            order.setdefault(k, len(order))
    keys = sorted(order, key=order.get)
    st = pd.DataFrame(dict(order=np.arange(len(keys)), pid=PID0 + np.arange(len(keys)), key=keys, smiles=[REG[k][0] for k in keys],
                           formula='', mass=[round(REG[k][1], 6) for k in keys], n_heavy=[REG[k][2] for k in keys], src=[REG[k][4] for k in keys], tier=0))
    form = {k: x['formula'] for x in kept for k in x['keys']}
    st['formula'] = st.key.map(form)
    st.to_csv(f'{OUT}/structures.csv', index=False)
    pid = dict(zip(st.key, st.pid))
    for g in LIB:
        ms = [dict(mid=x['mid'], truth_pid=int(pid[x['truth_key']]), window=sorted(int(pid[k]) for k in x['keys']), spectra=spectra[x['mid']]) for x in kept if x['group'] == g]
        note = (f"{g} hold-outs of mist_data.py, [M+H]+ at 20/40/60 eV or merged from {LIB[g]}; window = every PubChem structure of the true "
                f"formula within {PPM:g} ppm, one per InChIKey first block, plus the truth")
        json.dump(dict(name=NAME[g], note=note, ppm=PPM, molecules=ms), open(f'{OUT}/{NAME[g]}.json', 'w'))
    pd.DataFrame(log).to_csv(f'{OUT}/molecules.csv', index=False)
    say('written', len(st), 'structures', {g: sum(x['group'] == g for x in kept) for g in LIB})

    m_of = dict(zip(mols.key, mols.m))
    rows = []
    for x in kept:
        F = np.frombuffer(b''.join(REG[k][3] for k in x['keys']), np.uint8).reshape(len(x['keys']), -1)
        ti, m, ranks = x['keys'].index(x['truth_key']), m_of[x['mid']], {}
        for combo in cfg['combos']:
            for mode in items:
                if all(m in probs[e, mode] for e in combo):
                    ranks['+'.join(combo) + '/' + mode] = rank_in(F, ti, np.mean([probs[e, mode][m] for e in combo], 0))
        rows.append(dict(mid=x['mid'], group=x['group'], formula=x['formula'], window=x['window'], in_pc=x['in_pc'], ranks=ranks))
    summary = {}
    for g in list(LIB) + ['all']:
        sub = [r for r in rows if g in ('all', r['group'])]
        summary[g] = {c: stats([r['ranks'][c] for r in sub if c in r['ranks']], [r['window'] for r in sub if c in r['ranks']])
                      for c in sorted({c for r in sub for c in r['ranks']})}
    note = ('Rank of the truth among its window by cosine between the unit Morgan r2 4096 fingerprint and the mean unit fingerprint predicted by the '
            'ensemble; ties count half (atlas_bench.rank_of). pos = first positive ion group of mist_data.py, all its spectra (mist_retrieval.py); '
            'bench = only the spectra in bench_pc_*.json. mrr = mean 1/rank; mrr25 = 0 beyond rank 25.')
    json.dump(dict(note=note, summary=summary, molecules=rows), open(f'{OUT}/mist_baseline.json', 'w'), indent=1)
    for g, s in summary.items():
        say(g, json.dumps(s))
    os._exit(0)
