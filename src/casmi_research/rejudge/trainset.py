"""Provenance: original.

Training set of the isomer re-judge (docs/05-isomer-rejudge-ranker.md, "Training set"), built in a Kaggle CPU kernel
(src/casmi_research/rejudge/build_trainset_kernel.py). Output: molecules.json, cands.csv, summary.json, README.md (this text).

Molecules: training structures (train.parquet `inchikey14`) with [M+H]+ positive-mode spectra at 20, 40 or 60 eV or their
merge, in two halves of `n_each`, each walked in crc32(inchikey14) order after skipping the first `offset` accepted ones:
- enveda-180: structures found in no other library of the training file (unseen by the simulators, as
  src/casmi_research/isomers/atlas/build_inputs.py); spectra from enveda-180;
- other libraries: structures with such spectra in a library other than enveda-180, the enveda-np-examples ones first (all
  included); spectra from enveda-np-examples when the structure has some there, else from its library with the most
  (ties by name); `lib` names that library.
Up to 6 spectra per molecule, ordered by crc32(f'{inchikey14}:{train row}') (as build_inputs.py and pcisomer_inputs.py).
A molecule needs a parsable, uncharged truth (the most frequent non-null `normalized_smiles` of those spectra, ties by name;
stored as `canon_smiles` with its RDKit formula and exact neutral mass) and exactly one fold in each scheme:
- fold_scaffold: `fold` of casmi26-folds/structures.parquet, training rows looked up by inchikey14 (docs/03-contrastive-encoders.md);
- fold_identity: `fold_identity` of casmi26-identity-disjoint-validation-folds/spectra_folds.parquet over the molecule's
  spectra. Join key: spectra_folds `row` is the 0-based row position in train.parquet (file order); its `inchikey14` equals
  train.parquet's at every row (asserted by the kernel).
mid = 't_' + inchikey14.

Candidates (cands.csv: mid, pid, smiles, key14, formula, mass, src, doc), one row per key14 per molecule, rows of a molecule
in crc32(key14) order so that the truth's position carries no information:
- src 0: the truth, key14 = the molecule's inchikey14;
- src 1: PubChem tier structures within 10 ppm of the truth's neutral mass whose RDKit formula is the truth's, one per RDKit
  InChIKey first block (the first in tier order), at most 1,200;
- src 2: candidate-pool structures (pool_meta.parquet) within 10 ppm of that mass, any formula, keyed by the RDKit InChIKey
  first block of their SMILES (not the pool's alias-resolved `key`), one per key, rows that do not parse dropped and counted
  (summary.json `pool_unparsable`), at most 300.
A key equal to the truth's (its inchikey14 or the RDKit key of its SMILES) or already listed is skipped before capping.
A cap keeps the best-documented structures (highest doc, ties by crc32(key14) ascending), as the design's "top N by the
documentation prior"; the kept ones are written in crc32(key14) order.
smiles: every SMILES (molecules.json and cands.csv, the truth included) is `canon_smiles`: RDKit canonical non-isomeric SMILES.
mass: neutral monoisotopic mass. doc: ln(1 + PubChem substances) + ln(1 + PubMed articles), pc_lsid + pc_lpmid of the tier
row (src 1), pool_lsid + pool_lpmid of the pool row (src 2), for the truth its tier row, else its pool row, else 0; for the
proxy leader only, never a feature. pid: one id per key14 across the file, in order of first appearance.
"""
import argparse, csv, functools, glob, json, os, subprocess, sys, time, zlib
from collections import Counter
import numpy as np, pandas as pd

try:
    from rdkit import Chem, RDLogger
except ImportError:
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True) if 'cp%d%d-' % sys.version_info[:2] in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
RDLogger.DisableLog('rdApp.*')

PPM, MAX_SPECTRA, CAP_ISO, CAP_POOL = 10.0, 6, 1200, 300
GRID = {(20.0,), (40.0,), (60.0,), (20.0, 40.0, 60.0)}
ENVEDA, NP = 'enveda-180', 'enveda-np-examples'
COLUMNS = ['mid', 'pid', 'smiles', 'key14', 'formula', 'mass', 'src', 'doc']


def crc(s):
    return zlib.crc32(s.encode())


def canon_smiles(s):
    """RDKit canonical non-isomeric SMILES of a SMILES string (or an RDKit Mol); None when it does not parse. Every SMILES written
    to molecules.json and cands.csv goes through it."""
    m = s if isinstance(s, Chem.Mol) else Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def _ce(v):
    return tuple(float(x) for x in v) if isinstance(v, (list, tuple, np.ndarray)) else ()


def usable(df):
    """[M+H]+, positive mode, collision energy 20, 40 or 60 eV or their merge."""
    grid = np.fromiter((_ce(v) in GRID for v in df.collision_energy_ev), bool, len(df))
    return (df.adduct == '[M+H]+') & (df.ionization_mode == 'positive') & grid


def _truth(smiles):
    c = Counter(s for s in smiles if isinstance(s, str))
    if not c:
        return None
    m = Chem.MolFromSmiles(min(c, key=lambda s: (-c[s], s)))
    if m is None:
        return None
    f = CalcMolFormula(m)
    return None if '+' in f or '-' in f else dict(smiles=canon_smiles(m), formula=f, mass=CalcExactMolWt(m))


def _spectra(key, g):
    g = g.iloc[np.argsort([crc(f'{key}:{i}') for i in g.index], kind='stable')[:MAX_SPECTRA]]
    return [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities], prec=float(r.precursor_mz),
                 adduct='[M+H]+', ce=list(_ce(r.collision_energy_ev))) for r in g.itertuples()]


def pick_molecules(train, folds_scaffold, folds_identity, n_each, offset=0, stats=None):
    """Molecules of both halves (enveda-180 first), `n_each` each after skipping `offset` accepted ones. `train`: training rows
    (index = train.parquet row) with all rows of a structure present, so that its libraries are known; folds_*: inchikey14 ->
    set of folds. `stats`, when given, receives per half the structures walked, kept and rejected by reason."""
    elsewhere = set(train.inchikey14[(train.ingest_lib != ENVEDA).to_numpy()])
    u = train[usable(train).to_numpy()]
    e = u[(u.ingest_lib == ENVEDA).to_numpy() & ~u.inchikey14.isin(elsewhere).to_numpy()]
    o = u[(u.ingest_lib != ENVEDA).to_numpy()]
    rows_e = e.groupby('inchikey14', sort=False).indices
    rows_o = o.groupby(['inchikey14', 'ingest_lib'], sort=False).indices
    libs = {}
    for (k, lib), ix in rows_o.items():
        libs.setdefault(k, []).append((lib != NP, -len(ix), lib))
    lib_o = {k: min(v)[2] for k, v in libs.items()}
    halves = ((ENVEDA, sorted(rows_e, key=crc), lambda k: (ENVEDA, e.iloc[rows_e[k]])),
              ('other', sorted(lib_o, key=lambda k: (lib_o[k] != NP, crc(k))), lambda k: (lib_o[k], o.iloc[rows_o[k, lib_o[k]]])))
    out = []
    for half, order, rows_of in halves:
        got, why, walked = [], Counter(), 0
        for k in order:
            if len(got) == offset + n_each:
                break
            walked += 1
            fs, fi = folds_scaffold.get(k, ()), folds_identity.get(k, ())
            if len(fs) != 1 or len(fi) != 1:
                why['folds'] += 1
                continue
            lib, g = rows_of(k)
            t = _truth(g.normalized_smiles)
            if t is None:
                why['truth missing, unparsable or charged'] += 1
                continue
            got.append((k, lib, g, t, int(next(iter(fs))), int(next(iter(fi)))))
        kept = [dict(mid='t_' + k, key14=k, smiles=t['smiles'], formula=t['formula'], mass=t['mass'], lib=lib, fold_scaffold=fs, fold_identity=fi,
                     spectra=_spectra(k, g)) for k, lib, g, t, fs, fi in got[offset:]]
        out += kept
        if stats is not None:
            stats[half] = dict(eligible=len(order), walked=walked, kept=len(kept), rejected=dict(why))
    return out


class PubChemTier:
    """PubChem tier rows in mass order: masses (float64, ascending), offsets (int64, rows + 1) into an ASCII SMILES buffer, and
    row-aligned arrays summed into `doc`."""

    def __init__(self, mass, off, buf, docs=()):
        self.mass, self.off, self.buf, self.docs = mass, off, buf, docs

    @classmethod
    def load(cls, tier_dir, prior_dir):
        ld = lambda d, n: np.load(os.path.join(d, n), mmap_mode='r')
        pc = cls(ld(tier_dir, 'pc_mass.npy'), ld(tier_dir, 'pc_off.npy'), ld(tier_dir, 'pc_smiles.npy'),
                 (ld(prior_dir, 'pc_lsid.npy'), ld(prior_dir, 'pc_lpmid.npy')))
        assert pc.off.shape == (len(pc.mass) + 1,) and all(d.shape == pc.mass.shape for d in pc.docs)
        return pc

    def window(self, target):
        """SMILES and doc of the rows within PPM of `target` (src/casmi_research/encoders/mist/mist_pubchem.py)."""
        tol = target * PPM * 1e-6
        a, b = int(np.searchsorted(self.mass, target - tol, 'left')), int(np.searchsorted(self.mass, target + tol, 'right'))
        if b <= a:
            return [], np.zeros(0, np.float32)
        o = np.asarray(self.off[a:b + 1]).astype(np.int64)
        raw = bytes(self.buf[o[0]:o[-1]])
        doc = np.zeros(b - a, np.float32)
        for d in self.docs:
            doc += np.nan_to_num(np.asarray(d[a:b], np.float32))
        return [raw[o[i] - o[0]:o[i + 1] - o[0]].decode('ascii') for i in range(b - a)], doc


class PoolIndex:
    """Candidate-pool structures in mass order: smiles, formula, mass, doc arrays. The pool's own `key` is not used: it is
    alias-resolved and differs from the RDKit key of the SMILES for some rows."""

    def __init__(self, smiles, formula, mass, doc):
        self.smiles, self.formula, self.mass, self.doc = smiles, formula, mass, doc

    @classmethod
    def from_frame(cls, df):
        df = df.sort_values('mass', kind='stable')
        return cls(*(df[c].to_numpy() for c in ('smiles', 'formula', 'mass', 'doc')))


def best_documented(rows, cap):
    """The `cap` rows (None: all) with the highest doc, ties by crc32(key14) ascending, returned in crc32(key14) order."""
    keep = sorted(rows, key=lambda r: (-r[4], crc(r[0])))[:cap]
    return sorted(keep, key=lambda r: crc(r[0]))


@functools.lru_cache(maxsize=8)
def pubchem_isomers(formula, mass, pc, cap):
    """(key14, smiles, formula, mass, doc) of the tier structures within PPM of `mass` with RDKit formula `formula`, one per RDKit
    InChIKey first block (the first in tier order); at most `cap` (None: all) by `best_documented`."""
    smis, doc = pc.window(mass)
    got = {}
    for s, d in zip(smis, doc):
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        if k and k not in got:
            got[k] = (k, canon_smiles(m), formula, CalcExactMolWt(m), float(d))
    return best_documented(got.values(), cap)


def pool_same_mass(mass, pool, cap, stats=None):
    """(key14, smiles, formula, mass, doc) of the pool structures within PPM of `mass`, keyed by the RDKit InChIKey first block of
    their SMILES (the first in mass order per key); at most `cap` by `best_documented`. Unparsable rows are dropped and counted
    in `stats['pool unparsable']`."""
    tol = mass * PPM * 1e-6
    a, b = int(np.searchsorted(pool.mass, mass - tol, 'left')), int(np.searchsorted(pool.mass, mass + tol, 'right'))
    got = {}
    for i in range(a, b):
        m = Chem.MolFromSmiles(pool.smiles[i]) if isinstance(pool.smiles[i], str) else None
        k = Chem.MolToInchiKey(m)[:14] if m is not None else ''
        if not k:
            if stats is not None:
                stats['pool unparsable'] += 1
        elif k not in got:
            got[k] = (k, canon_smiles(m), pool.formula[i], float(pool.mass[i]), float(pool.doc[i]))
    return best_documented(got.values(), cap)


def candidates(mol, pc, pool, cap_iso=CAP_ISO, cap_pool=CAP_POOL, stats=None):
    """cands.csv rows of one molecule, without pid. Keys of the truth, then of kept isomers, are removed before each cap."""
    truth_keys = {mol['key14'], Chem.MolToInchiKey(Chem.MolFromSmiles(mol['smiles']))[:14]}
    iso = pubchem_isomers(mol['formula'], mol['mass'], pc, None)
    near = pool_same_mass(mol['mass'], pool, None, stats)
    doc = next((r[4] for r in iso if r[0] in truth_keys), next((r[4] for r in near if r[0] in truth_keys), 0.0))
    iso = best_documented([r for r in iso if r[0] not in truth_keys], cap_iso)
    seen = truth_keys | {r[0] for r in iso}
    near = best_documented([r for r in near if r[0] not in seen], cap_pool)
    rows = [dict(mid=mol['mid'], smiles=canon_smiles(mol['smiles']), key14=mol['key14'], formula=mol['formula'], mass=mol['mass'], src=0, doc=doc)]
    rows += [dict(mid=mol['mid'], smiles=s, key14=k, formula=f, mass=m, src=src, doc=d) for src, found in ((1, iso), (2, near))
             for k, s, f, m, d in found]
    return sorted(rows, key=lambda r: crc(r['key14']))


def fold_sets(keys, folds):
    out = {}
    for k, f in zip(keys, folds):
        out.setdefault(k, set()).add(int(f))
    return out


_PC = _POOL = None


def _job(mol):
    stats = Counter()
    return mol['mid'], candidates(mol, _PC, _POOL, stats=stats), stats


def main(n_each, offset, slug, out, inputs):
    global _PC, _POOL
    import pyarrow.parquet as pq
    from multiprocessing import get_context
    T0 = time.time()
    log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

    def one(pattern):
        hits = sorted(set(glob.glob(os.path.join(inputs, '**', pattern), recursive=True)))
        assert len(hits) == 1, (pattern, hits)
        return hits[0]

    os.makedirs(out, exist_ok=True)
    train_path = one('train.parquet')
    log('rdkit', __import__('rdkit').__version__, 'cores', os.cpu_count(), 'n_each', n_each, 'offset', offset, 'train', train_path)
    pf = pq.ParquetFile(train_path)
    tr = pf.read(columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'adduct', 'ionization_mode', 'collision_energy_ev',
                          'precursor_mz']).to_pandas()
    sf = pd.read_parquet(one('spectra_folds.parquet'), columns=['row', 'inchikey14', 'fold_identity'])
    assert len(sf) == len(tr) and (sf.row.to_numpy() == np.arange(len(tr))).all()
    assert (sf.inchikey14.to_numpy() == tr.inchikey14.to_numpy()).all(), 'spectra_folds rows differ from train.parquet'
    fi = fold_sets(sf.inchikey14.to_numpy(), sf.fold_identity.to_numpy())
    st = pd.read_parquet(one('casmi26-folds/**/structures.parquet'), columns=['inchikey14', 'fold', 'train'])
    st = st[st.train.to_numpy()]
    fs = fold_sets(st.inchikey14.to_numpy(), st.fold.to_numpy())
    del sf, st
    u = usable(tr).to_numpy()
    mz, it, start = np.full(len(tr), None, object), np.full(len(tr), None, object), 0
    for g in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        sel = np.flatnonzero(u[start:start + n])
        if len(sel):
            t = pf.read_row_group(g, columns=['ms2_mzs', 'ms2_normalized_intensities']).take(sel)
            mz[start + sel] = t.column(0).to_pandas().to_numpy()
            it[start + sel] = t.column(1).to_pandas().to_numpy()
        start += n
    tr['ms2_mzs'], tr['ms2_normalized_intensities'] = mz, it
    log('train rows', len(tr), 'usable', int(u.sum()), 'structures with a scaffold fold', len(fs), 'with an identity fold', len(fi))
    stats = {}
    mols = pick_molecules(tr, fs, fi, n_each, offset, stats)
    del tr, mz, it
    log('selection', json.dumps(stats))

    pm = pd.read_parquet(one('pool_meta.parquet'), columns=['pid', 'key', 'smiles', 'formula', 'mass', 'src'])
    prior = os.path.dirname(one('pc_lsid.npy'))
    ls, lp = np.load(os.path.join(prior, 'pool_lsid.npy')), np.load(os.path.join(prior, 'pool_lpmid.npy'))
    assert (pm.pid.to_numpy() == np.arange(len(pm))).all() and ls.shape == lp.shape == (len(pm),)
    pm['doc'] = np.nan_to_num(ls.astype(np.float32) + lp.astype(np.float32))
    _POOL = PoolIndex.from_frame(pm)
    _PC = PubChemTier.load(os.path.dirname(one('casmi26-pubchem-tier/pc_mass.npy')), prior)
    sample = pm[pm.src.to_numpy() == 1]
    sample = sample.iloc[np.argsort([crc(k) for k in sample.key], kind='stable')[:20]]
    agree = []
    for r in sample.itertuples():
        m = Chem.MolFromSmiles(r.smiles)
        tier = {x[0]: x[4] for x in pubchem_isomers(r.formula, CalcExactMolWt(m), _PC, None)}
        k = Chem.MolToInchiKey(m)[:14]
        if k in tier:
            agree.append(abs(tier[k] - r.doc) < 0.01)
    log('pool rows', len(pm), 'PubChem tier rows', len(_PC.mass), f'doc of pool rows vs their tier rows: {sum(agree)}/{len(agree)} agree')

    pid, n_rows, n_src, truth_doc, dropped = {}, {}, Counter(), [], Counter()
    order = sorted(mols, key=lambda m: (m['formula'], m['mid']))
    with open(os.path.join(out, 'cands.csv'), 'w', newline='') as fh, get_context('fork').Pool(os.cpu_count()) as pool:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i, (mid, rows, st) in enumerate(pool.imap(_job, order, chunksize=4)):
            dropped.update(st)
            assert sum(r['src'] == 0 for r in rows) == 1 and len({r['key14'] for r in rows}) == len(rows), mid
            for r in rows:
                w.writerow([mid, pid.setdefault(r['key14'], len(pid)), r['smiles'], r['key14'], r['formula'], f"{r['mass']:.6f}", r['src'],
                            f"{r['doc']:.4f}"])
            n_rows[mid] = Counter(r['src'] for r in rows)
            n_src.update(n_rows[mid])
            truth_doc.append(next(r['doc'] for r in rows if r['src'] == 0))
            if (i + 1) % 250 == 0 or i + 1 == len(order):
                log(f'{i + 1}/{len(order)} molecules, {sum(n_src.values()):,} rows, median {np.median([sum(c.values()) for c in n_rows.values()]):.0f}')
    json.dump(mols, open(os.path.join(out, 'molecules.json'), 'w'))

    sizes = np.array([sum(n_rows[m['mid']].values()) for m in mols])
    halves = {h: [m for m in mols if (m['lib'] == ENVEDA) == (h == ENVEDA)] for h in (ENVEDA, 'other')}
    q = lambda x: dict(zip(('min', 'p10', 'median', 'p90', 'max'), (float(v) for v in np.percentile(x, [0, 10, 50, 90, 100]))))
    summary = dict(
        slug=slug, n_each=n_each, offset=offset, molecules=len(mols), seconds=round(time.time() - T0), rdkit=__import__('rdkit').__version__,
        caps=dict(isomers=CAP_ISO, pool=CAP_POOL, spectra=MAX_SPECTRA, ppm=PPM), selection=stats,
        halves={h: dict(molecules=len(ms), libs=dict(Counter(m['lib'] for m in ms)),
                        fold_scaffold=dict(sorted(Counter(m['fold_scaffold'] for m in ms).items())),
                        fold_identity=dict(sorted(Counter(m['fold_identity'] for m in ms).items())),
                        spectra_mean=round(float(np.mean([len(m['spectra']) for m in ms])), 3) if ms else 0) for h, ms in halves.items()},
        candidates=dict(per_molecule=q(sizes), rows=int(sizes.sum()), by_src={str(k): int(v) for k, v in sorted(n_src.items())},
                        isomers_capped=sum(c[1] == CAP_ISO for c in n_rows.values()), pool_capped=sum(c[2] == CAP_POOL for c in n_rows.values()),
                        truth_only=int((sizes == 1).sum()), structures=len(pid), truth_doc_positive=round(float(np.mean(np.array(truth_doc) > 0)), 4),
                        pool_unparsable=int(dropped['pool unparsable'])))
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    open(os.path.join(out, 'README.md'), 'w').write(f'# {slug}\n\n```\n{__doc__.strip()}\n```\n\nThis build: n_each {n_each}, offset {offset}; '
                                                    f'counts in summary.json.\n')
    json.dump(dict(title=slug, id=f'your-username/{slug}', licenses=[dict(name='CC0-1.0')]), open(os.path.join(out, 'dataset-metadata.json'), 'w'))
    log('summary', json.dumps(summary))
    os._exit(0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-each', type=int, default=2000)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--slug', default='casmi26-rejudge-trainset')
    ap.add_argument('--out', default='/kaggle/working')
    ap.add_argument('--inputs', default='/kaggle/input')
    a = ap.parse_args()
    main(a.n_each, a.offset, a.slug, a.out, a.inputs)
