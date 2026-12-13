"""Provenance: original.

Training data for MIST from train.parquet. Every spectrum of a usable adduct keeps its most intense peaks with the subformula of the
molecule's formula they match (closest within 20 ppm, intensities summed per subformula, as frigid_gen.Annotator), and every structure
gets the 4096-bit Morgan r2 fingerprint the FRIGID decoder is conditioned on. Structures of the hold-out groups stay out of training:
none of them is in the training fold, and apart from `np` none is in the libraries the released encoders were trained on, so the
groups compare retrained and released encoders on structures both have not seen.
"""
import os, re, sys, time, zlib
from multiprocessing import Pool
import numpy as np

ELEMENTS = ('C', 'H', 'As', 'B', 'Br', 'Cl', 'Co', 'F', 'Fe', 'I', 'K', 'N', 'Na', 'O', 'P', 'S', 'Se', 'Si')
MONO = np.array([12.0, 1.00782503207, 74.9215965, 11.0093054, 78.9183371, 34.96885268, 58.933195, 18.99840322, 55.9349375, 126.904473, 38.96370668,
                 14.0030740048, 22.9897692809, 15.99491461956, 30.97376163, 31.972071, 79.9165213, 27.9769265325])
EL = {e: i for i, e in enumerate(ELEMENTS)}
H_AT = EL['H']
_H, _E = MONO[H_AT], 0.00054858
# adduct -> (slot of the encoder's 8-way ion input, mass added to a subformula). Slots 0-4 are MIST's; 5-7 hold what it had no input for
IONS = {'[M+H]+': (0, _H - _E), '[M+Na]+': (1, MONO[EL['Na']] - _E), '[M+K]+': (2, MONO[EL['K']] - _E), '[M-H2O+H]+': (3, -MONO[EL['O']] - _H - _E),
        '[M+NH4]+': (4, MONO[EL['N']] + 4 * _H - _E), '[M+Cl]-': (5, -_H + _E), '[M+CH2O2-H]-': (6, -_H + _E), '[M+C2H4O2-H]-': (6, -_H + _E), '[M-H]-': (7, -_H + _E)}
PPM, TOP_RAW, TOP_KEPT, MAX_GRID = 20.0, 60, 30, 100_000
_WEIGHTS = np.random.default_rng(0).integers(1, 2 ** 40, len(ELEMENTS))
PUBLIC = {'gnps', 'massbank', 'mona'}
# library -> crc32 modulus of its structures outside the public libraries, in order of priority
HOLDOUT = (('riken', 4), ('msdial', 4), ('spectraverse', 32), ('pluskal_ms2', 64), ('enveda-180', 256))
COLS = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']


def formula_vector(formula):
    """Element counts of a neutral formula over ELEMENTS, or None if it has a charge, another element or a count above 255."""
    if not formula or set('+-') & set(formula):
        return None
    v = np.zeros(len(ELEMENTS), int)
    for a, n in re.findall(r'([A-Z][a-z]*)(\d*)', formula):
        if a not in EL:
            return None
        v[EL[a]] += int(n or 1)
    return v.astype(np.uint8) if v.max() <= 255 else None


def heavy_grid(root):
    """All combinations of the formula's non-hydrogen atoms: (combinations with hydrogen 0, their masses)."""
    nz = [i for i, n in enumerate(root) if n and i != H_AT]
    if np.prod([int(root[i]) + 1 for i in nz], dtype=float) > MAX_GRID:
        return None
    grids = np.meshgrid(*[np.arange(int(root[i]) + 1) for i in nz], indexing='ij') if nz else []
    forms = np.zeros((int(np.prod([g.size for g in grids[:1]] or [1])), len(root)), np.uint8)
    for i, g in zip(nz, grids):
        forms[:, i] = g.ravel()
    return forms, forms.astype(float) @ MONO


def annotate(root, grid, mz, it, ion_mass, ppm=PPM, top_raw=TOP_RAW, top_kept=TOP_KEPT):
    """(subformulas, intensities scaled to the base annotated peak) of the most intense peaks, or None when no peak has a subformula."""
    mz, it = np.asarray(mz, float), np.asarray(it, float)
    if len(mz) > top_raw:
        keep = np.argpartition(it, -top_raw)[-top_raw:]
        mz, it = mz[keep], it[keep]
    keep = it > 0
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return None
    forms, masses = grid
    target = mz - ion_mass
    nh = np.clip(np.rint((target[:, None] - masses[None, :]) / _H), 0, int(root[H_AT]))
    err = np.abs(masses[None, :] + nh * _H - target[:, None])
    j = err.argmin(1)
    rows = np.arange(len(mz))
    ok = err[rows, j] <= mz * ppm * 1e-6
    if not ok.any():
        return None
    code = j[ok] * 1024 + nh[rows, j][ok].astype(np.int64)
    uniq, inv = np.unique(code, return_inverse=True)
    val = np.bincount(inv, it[ok])
    out = forms[uniq // 1024].copy()
    out[:, H_AT] = uniq % 1024
    if len(val) > top_kept:
        keep = np.argpartition(val, -top_kept)[-top_kept:]
        out, val = out[keep], val[keep]
    return out, (val / val.max()).astype(np.float32)


def merge(forms, ints, peaks, rng=None):
    """Union of annotated spectra: intensities summed per subformula, the `peaks` most intense scaled to the base one. With `rng`, peaks
    are dropped at random first, half of the time."""
    forms, ints = np.concatenate(forms), np.concatenate(ints)
    if len(forms) > 1:
        uniq, first, inv = np.unique(forms @ _WEIGHTS, return_index=True, return_inverse=True)
        forms, ints = forms[first], np.bincount(inv, ints)
    if rng is not None and len(ints) > 1 and rng.random() < 0.5:
        keep = rng.random(len(ints)) >= rng.uniform(0, 0.3)
        if keep.any():
            forms, ints = forms[keep], ints[keep]
    if len(ints) > peaks:
        keep = np.argpartition(ints, -peaks)[-peaks:]
        forms, ints = forms[keep], ints[keep]
    return forms, ints / ints.max()


def collate(items):
    """Batch for the encoder from items (subformulas, intensities, ion slot, root formula): peaks, then the root as the class token."""
    import torch
    n, L = len(items), max(len(x[1]) for x in items) + 1
    form, intens, types, ions = np.zeros((n, L, len(ELEMENTS)), np.float32), np.zeros((n, L), np.float32), np.zeros((n, L), np.int64), np.zeros((n, L), np.float32)
    lens = np.zeros(n, np.int64)
    for i, (f, v, ion, root) in enumerate(items):
        m = len(v)
        form[i, :m], form[i, m] = f, root
        intens[i, :m], intens[i, m] = v, 1.0
        types[i, m] = 3
        ions[i, :m + 1] = ion
        lens[i] = m + 1
    return dict(types=torch.from_numpy(types), form_vec=torch.from_numpy(form), ion_vec=torch.from_numpy(ions), intens=torch.from_numpy(intens),
                num_peaks=torch.from_numpy(lens), instruments=torch.zeros(n))


def assign_groups(libs_of_key):
    """key -> 'train' or the name of its hold-out group; `np` is every structure of the natural-product examples."""
    groups = {}
    for k, libs in libs_of_key.items():
        group = 'train'
        if 'enveda-np-examples' in libs:
            group = 'np'
        elif not libs & PUBLIC:
            for lib, mod in HOLDOUT:
                if lib in libs and zlib.crc32(k.encode()) % mod == 0:
                    group = lib
                    break
        groups[k] = group
    return groups


def _row_group(args):
    path, i = args
    import pyarrow.parquet as pq
    t = pq.ParquetFile(path).read_row_group(i, columns=COLS).to_pandas()
    keys, ions, ns, libs, forms, ints, meta, grids = [], [], [], [], [], [], {}, {}
    for lib, smi, k, f, a, mz, it in zip(*[t[c].values for c in COLS]):
        ion = IONS.get(a)
        if ion is None or not len(mz):
            continue
        if f not in grids:
            root = formula_vector(f)
            grids[f] = None if root is None else (root, heavy_grid(root))
        g = grids[f]
        if g is None or g[1] is None:
            continue
        got = annotate(g[0], g[1], mz, it, ion[1])
        if got is None:
            continue
        keys.append(k); ions.append(ion[0]); ns.append(len(got[1])); libs.append(lib); forms.append(got[0]); ints.append(got[1])
        meta.setdefault(k, (smi, f))
    return keys, np.array(ions, np.uint8), np.array(ns, np.int32), libs, np.concatenate(forms), np.concatenate(ints), meta


def _fingerprint(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else np.packbits(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096).GetFingerprintAsNumPy(m).astype(np.uint8))


def build(path, out, workers=4):
    import pandas as pd, pyarrow.parquet as pq
    T0 = time.time()
    os.makedirs(out, exist_ok=True)
    n_groups = pq.ParquetFile(path).num_row_groups
    keys, ions, ns, libs, forms, ints, meta = [], [], [], [], [], [], {}
    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap(_row_group, [(path, i) for i in range(n_groups)])):
            keys += part[0]; ions.append(part[1]); ns.append(part[2]); libs += part[3]; forms.append(part[4]); ints.append(part[5]); meta.update(part[6])
            print(f'row group {i + 1}/{n_groups} {time.time() - T0:.0f}s, {len(keys)} spectra', flush=True)
    ions, ns, forms, ints = np.concatenate(ions), np.concatenate(ns), np.concatenate(forms), np.concatenate(ints)
    uniq = sorted(meta)
    with Pool(workers) as pool:
        fps = pool.map(_fingerprint, [meta[k][0] for k in uniq], chunksize=2000)
    good = [i for i, f in enumerate(fps) if f is not None]
    index = {uniq[i]: n for n, i in enumerate(good)}
    libs_of = {}
    for k, lib in zip(keys, libs):
        libs_of.setdefault(k, set()).add(lib)
    groups = assign_groups(libs_of)
    mols = pd.DataFrame({'key': [uniq[i] for i in good], 'smiles': [meta[uniq[i]][0] for i in good], 'formula': [meta[uniq[i]][1] for i in good]})
    mols['group'] = mols.key.map(groups)
    mols['enveda_only'] = [libs_of[k] == {'enveda-180'} for k in mols.key]
    mols.to_parquet(f'{out}/mols.parquet')
    np.save(f'{out}/fp.npy', np.stack([fps[i] for i in good]))
    np.save(f'{out}/root.npy', np.stack([formula_vector(f) for f in mols.formula]))
    mol = np.array([index.get(k, -1) for k in keys], np.int32)
    start = np.concatenate([[0], np.cumsum(ns, dtype=np.int64)])
    order = np.lexsort((ions, mol))
    order = order[mol[order] >= 0]
    cut = np.flatnonzero(np.r_[True, (mol[order][1:] != mol[order][:-1]) | (ions[order][1:] != ions[order][:-1])])
    np.save(f'{out}/spec_start.npy', start); np.save(f'{out}/peak_form.npy', forms); np.save(f'{out}/peak_int.npy', ints); np.save(f'{out}/spec_order.npy', order)
    np.save(f'{out}/group_start.npy', np.r_[cut, len(order)]); np.save(f'{out}/group_mol.npy', mol[order][cut]); np.save(f'{out}/group_ion.npy', ions[order][cut])
    print(f'{len(mols)} molecules, {len(order)} spectra, {len(cut)} molecule-ion groups, {len(ints)} peaks, mean {ints.size / max(len(ns), 1):.1f} per spectrum, {time.time() - T0:.0f}s', flush=True)
    print(mols.group.value_counts().to_dict(), 'enveda only', int(mols.enveda_only.sum()), flush=True)


if __name__ == '__main__':
    sys.path.insert(0, sys.argv[3])
    build(sys.argv[1], sys.argv[2])
