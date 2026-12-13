"""Provenance: original.

The released augmented MIST encoders (coleygroup/MIST @48e339b, Zenodo 23303289, MIT) on competition spectra.

The model and featurisation code are theirs, vendored in dataset your-username/casmi26-mist-aug (`mist_src/src`): `setup()`
puts it first on sys.path (FRIGID's samgoldman `mist` package must not be imported in the same process), `load()` builds
`ScaledMIST` from the checkpoint's own config and loads the EMA weights strictly. Spectra become their input features as
their CANOPUS builder does (`mist.data.featurizers.merge_ms_spectrum` / `assign_subformulae`): base-peak scaling, peaks above
precursor + 1 dropped, square-root intensities, the 60 most intense above 0.001, a subformula of the candidate formula within
20 ppm of max(m/z, 200) with hydrogens bounded by RDBE, then the 10 most intense assigned peaks and the formula token.
Modes: 'spec' predicts each spectrum alone and averages unit probabilities (MSG trains on single-energy rows); 'merged'
max-pools the spectra at 4 decimals first (CANOPUS merges its energies); 'linear' is 'spec' without the square root.
Only positive adducts exist in their vocabulary: a molecule is featurised from the spectra of its lowest positive slot.
"""
import glob, os, sys, types
import numpy as np

INPUT = os.environ.get('CASMI_INPUT', '/kaggle/input')
DATASET = 'casmi26-mist-aug'
RELEASED = {'msg': ('checkpoints/mist_msg_aug.ckpt', '9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177'),
            'canopus': ('checkpoints/mist_canopus_aug.ckpt', '9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195')}
SLOT = {'[M+H]+': 0, '[M+Na]+': 1, '[M+K]+': 2, '[M-H2O+H]+': 3, '[M+NH4]+': 4}
THEIR_ION = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M-H2O+H]+': '[M-H2O+H]+', '[M+NH4]+': '[M+H3N+H]+'}
MODES = ('spec', 'merged', 'linear')
MAX_PEAKS, GRID_CAP = 10, 2_000_000
_F = {}


def dataset_dir(slug):
    """Folder of an attached dataset: INPUT/<slug> (A100 jobs, older Kaggle images) or INPUT/datasets/<owner>/<slug>."""
    hits = [p for p in [os.path.join(INPUT, slug)] + sorted(glob.glob(os.path.join(INPUT, 'datasets', '*', slug))) if os.path.isdir(p)]
    if not hits:
        raise FileNotFoundError(f'dataset {slug} not attached under {INPUT}')
    return hits[0]


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def setup(src=None):
    """Put the vendored coleygroup/MIST source first on sys.path and import what is used."""
    if 'mist.models.scaled_mist' in sys.modules:
        return
    if 'mist' in sys.modules:
        raise RuntimeError('another mist package is already imported: ' + str(getattr(sys.modules['mist'], '__file__', '')))
    src = src or os.path.join(dataset_dir(DATASET), 'mist_src', 'src')
    if not os.path.isfile(os.path.join(src, 'mist', 'models', 'scaled_mist.py')):
        raise FileNotFoundError(src)
    sys.path.insert(0, src)
    try:
        import h5py  # noqa: F401
    except ImportError:
        sys.modules['h5py'] = types.ModuleType('h5py')           # featurizers uses h5py only for its HDF5 reader
    from mist.models import ScaledMIST
    from mist.data import featurizers
    from mist.utils import chem_utils
    _F.update(ScaledMIST=ScaledMIST, fz=featurizers, cu=chem_utils)


def checkpoint(name):
    """Path of a checkpoint: 'msg' / 'canopus' (the released aug encoders, sha256 checked), '<dataset slug>/<file>' in an
    attached dataset, or a path."""
    if name in RELEASED:
        path = os.path.join(dataset_dir(DATASET), RELEASED[name][0])
        if sha256(path) != RELEASED[name][1]:
            raise ValueError(f'{path}: sha256 differs from the Zenodo release')
        return path
    if os.path.isfile(name):
        return name
    slug, _, rel = name.partition('/')
    path = os.path.join(dataset_dir(slug), rel)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def load(name, dev='cpu'):
    """ScaledMIST from a release-format checkpoint (EMA weights, config), strictly; never unpickles code (weights_only)."""
    import torch
    setup()
    ck = torch.load(checkpoint(name), map_location='cpu', weights_only=True)
    sd = ck['ema_model'] if 'ema_model' in ck else ck['model']
    model = _F['ScaledMIST'](**ck['config']['model'])
    model.load_state_dict(sd, strict=True)
    return model.to(dev).eval()


def peak_table(spectra, prec, mode):
    """(m/z, intensity) rows of one featurised spectrum, most intense first, as merge_ms_spectrum."""
    rows = []
    for mz, it in spectra:
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[keep], it[keep]
        if len(it):
            rows.append(np.stack([mz, it / it.max()], 1))
    if not rows:
        return np.zeros((0, 2))
    if mode == 'merged':
        peaks = {}
        for mz, it in np.concatenate(rows):
            k = float(np.round(mz, 4))
            if k not in peaks:
                peaks[k] = [mz, it]
            else:
                peaks[k][1] = max(peaks[k][1], it)
        t = np.asarray(list(peaks.values()), float).reshape(-1, 2)
    else:
        assert len(rows) == 1
        t = rows[0]
    if prec is not None and np.isfinite(prec):
        t = t[t[:, 0] <= prec + 1]
    if not len(t):
        return t
    t[:, 1] = t[:, 1] / t[:, 1].max()
    if mode != 'linear':
        t[:, 1] = np.sqrt(t[:, 1])
    t = t[np.argsort(t[:, 1])[::-1][:60]]
    return t[t[:, 1] > 0.001]


def featurize(table, formula, adduct):
    """Model inputs of one spectrum (their PeakFormula.featurize on our peaks), or None if no peak gets a subformula."""
    fz, cu = _F['fz'], _F['cu']
    ion = THEIR_ION[adduct]
    root = cu.formula_to_dense(formula)
    heavy = [int(n) + 1 for i, n in enumerate(root) if n and i != cu.element_to_ind['H']]
    if not len(table) or np.prod(heavy, dtype=float) > GRID_CAP:
        return None
    tree = fz.assign_subformulae({'cand_form': formula, 'cand_ion': ion,
                                  'output_tbl': {'mz': table[:, 0].tolist(), 'ms2_inten': table[:, 1].tolist()}})['output_tbl']
    if tree is None:
        return None
    order = np.argsort(np.asarray(tree['ms2_inten'], float))[::-1][:MAX_PEAKS]
    forms = [cu.formula_to_dense(tree['formula'][j]) for j in order] + [root]
    ions = [cu.get_ion_idx(tree['ions'][j]) for j in order] + [cu.get_ion_idx(ion)]
    intens = [float(tree['ms2_inten'][j]) for j in order] + [1.0]
    return np.asarray(forms, np.float32), np.asarray(ions, np.int64), np.asarray(intens, np.float32)


def collate(items):
    import torch
    n, W = len(items), max(len(x[2]) for x in items)
    form, ion, inten, types_ = np.zeros((n, W, 18), np.float32), np.zeros((n, W), np.int64), np.zeros((n, W), np.float32), np.zeros((n, W), np.int64)
    lens = np.zeros(n, np.int64)
    for i, (f, a, v) in enumerate(items):
        m = len(v)
        form[i, :m], ion[i, :m], inten[i, :m], types_[i, m - 1], lens[i] = f, a, v, 3, m
    return dict(form_vec=torch.from_numpy(form), ion_vec=torch.from_numpy(ion), intens=torch.from_numpy(inten), types=torch.from_numpy(types_),
                num_peaks=torch.from_numpy(lens), instruments=torch.zeros(n, dtype=torch.int64))


def items_for(spectra, prec, formula, adduct, mode):
    """Featurised spectra of one molecule under one formula: one item ('merged') or one per spectrum; [] if none annotates."""
    groups = [spectra] if mode == 'merged' else [[s] for s in spectra]
    out = []
    for g in groups:
        x = featurize(peak_table(g, prec, mode), formula, adduct)
        if x is not None and len(x[2]) > 1:
            out.append(x)
    return out


def unit(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-9)


def predict(models, items, dev='cpu', batch=256):
    """Unit fingerprint probabilities per item, averaged over the models' unit probabilities: array [len(items), 4096]."""
    import torch
    out = np.zeros((len(items), 4096), np.float32)
    with torch.inference_mode():
        for i in range(0, len(items), batch):
            b = {k: v.to(dev) for k, v in collate(items[i:i + batch]).items()}
            out[i:i + batch] = np.mean([unit(m(b)[0].float().cpu().numpy()) for m in models], 0)
    return out


def positive_spectra(rows):
    """(adduct, [(mz, it)], precursor m/z) of the lowest positive slot the molecule has, or None. `rows` have .adduct,
    .ms2_mzs, .ms2_normalized_intensities, .precursor_mz."""
    have = sorted({SLOT[r.adduct] for r in rows if r.adduct in SLOT and len(r.ms2_mzs)})
    if not have:
        return None
    adduct = next(a for a, s in SLOT.items() if s == have[0])
    use = [r for r in rows if r.adduct == adduct and len(r.ms2_mzs)]
    return adduct, [(r.ms2_mzs, r.ms2_normalized_intensities) for r in use], float(np.median([r.precursor_mz for r in use]))


def molecule_prediction(models, rows, formula, mode='spec', dev='cpu'):
    """Unit predicted fingerprint of a molecule under `formula` (mean over its spectra in 'spec'/'linear'), or None."""
    got = positive_spectra(rows)
    if got is None:
        return None
    items = items_for(got[1], got[2], formula, got[0], mode)
    if not items:
        return None
    return unit(predict(models, items, dev).mean(0))
