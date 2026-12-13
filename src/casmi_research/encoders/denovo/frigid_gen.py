"""Provenance: original.

De novo candidates from spectra with FRIGID (Bohde et al., ICML 2026; coleygroup/FRIGID, official checkpoints): a MIST
encoder predicts a Morgan fingerprint from formula-annotated peaks, and the DLM decoder writes structures conditioned on
that fingerprint and the formula. Runs in its own process because its pinned packages (`frigid_site`) must not reach the
pipeline.
"""
import glob, os, re, subprocess, sys
import numpy as np

SITE = '/tmp/frigid_site'
WHEEL_SETS = ('casmi-frigid-offline-wheels-combined', 'frigidwheels-casmi26', 'rdkit-2026-3-3-wheel')
THRESHOLD = 0.187
ION_ORDER = ('[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+', '[M+K]+')
INPUT, WORK = os.environ.get('CASMI_INPUT', '/kaggle/input'), os.environ.get('CASMI_WORK', '/kaggle/working')


def found(pattern):
    return sorted(glob.glob(INPUT + '/**/' + pattern, recursive=True))


def install_site(site=SITE):
    """Unpack the offline wheels (first set wins per package) into `site`."""
    seen, wheels = set(), []
    for slug in WHEEL_SETS:
        for w in found(slug + '/**/*.whl') + found(slug + '/*.whl'):
            name = os.path.basename(w).split('-')[0].lower().replace('_', '-')
            tag = 'cp%d%d' % sys.version_info[:2]
            if name in seen or ('-cp' in os.path.basename(w) and tag not in os.path.basename(w) and 'abi3' not in w):
                continue
            seen.add(name); wheels.append(w)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', '--upgrade', '--ignore-requires-python', '--target', site]
                   + wheels, check=True)
    return wheels


def bootstrap():
    if not os.path.isdir(SITE):
        install_site()
    sys.path[:0] = [SITE, os.path.dirname(os.path.dirname(found('dlm/sampler.py')[0]))]
    import transformers.models.gpt2.modeling_gpt2 as gpt2      # names safe.trainer imports, documentation helpers only
    for name, value in dict(_CONFIG_FOR_DOC='GPT2Config', GPT2_INPUTS_DOCSTRING='', add_start_docstrings_to_model_forward=lambda *a: lambda f: f,
                            replace_return_docstrings=lambda **k: lambda f: f).items():
        if not hasattr(gpt2, name):
            setattr(gpt2, name, value)
    try:
        import rdkit.Chem.Draw.rdMolDraw2D  # noqa: F401 -- headless images lack libXrender; stub the drawing ext if absent
    except ImportError:
        import types
        _m = types.ModuleType('rdkit.Chem.Draw.rdMolDraw2D')
        class _Stub:
            def __init__(self, *a, **k): pass
            def __call__(self, *a, **k): return b''
        _names = ['MolDraw2D', 'MolDraw2DSVG', 'MolDraw2DCairo', 'MolDraw2DQt', 'MolDrawCairo', 'MolDrawOptions']
        for _n in _names:
            setattr(_m, _n, _Stub)
        _m.__all__ = _names
        sys.modules['rdkit.Chem.Draw.rdMolDraw2D'] = _m
    import safe.tokenizer as st                                # datamol-io/safe-gpt tokenizer.json, attached for offline runs
    tokenizer = found('safe_tokenizer.json')[0]
    st.SAFETokenizer.from_pretrained = classmethod(lambda cls, *a, **k: cls.load(tokenizer))


def load_encoder(path, dev):
    import torch
    from mist.models import SpectraEncoderGrowing
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck.get('state_dict', ck)
    sd = {re.sub(r'^(model|encoder)\.', '', k): v for k, v in sd.items() if hasattr(v, 'shape')}
    hidden, magma = sd['spectra_encoder.1.0.weight'].shape[1], sd['spectra_encoder.1.0.weight'].shape[0]
    layers = 1 + max(int(m.group(1)) for m in (re.search(r'\.peak_attn_layers\.(\d+)\.', k) for k in sd) if m)
    enc = SpectraEncoderGrowing(hidden_size=hidden, magma_modulo=magma, peak_attn_layers=layers, num_heads=8, spectra_dropout=0.0,
                                output_size=4096, form_embedder='pos-cos', set_pooling='cls', refine_layers=4, pairwise_featurization=True,
                                embed_instrument=False, inten_transform='float', inten_prob=0.0, remove_prob=0.0, cls_type='ms1',
                                spec_features='peakformula', mol_features='fingerprint', top_layers=1, max_peaks=None)
    miss = enc.load_state_dict(sd, strict=False)
    print(os.path.basename(path), 'hidden', hidden, 'magma', magma, 'attn layers', layers, 'missing', list(miss.missing_keys)[:5],
          'unexpected', list(miss.unexpected_keys)[:5], 'top keys', [k for k in ck if k != 'state_dict'][:12], flush=True)
    enc.peaks, enc.threshold = ck.get('cfg', {}).get('peaks', 10), ck.get('threshold', THRESHOLD)
    return enc.to(dev).eval()


def annotated_slots(rows, formula):
    """Ion slot -> subformulas and intensities per spectrum of the molecule, and the root formula; None if no spectrum has an annotated peak."""
    import mist_data as md
    root = md.formula_vector(formula)
    grid = None if root is None else md.heavy_grid(root)
    if grid is None:
        return None
    slots = {}
    for r in rows:
        ion = md.IONS.get(r.adduct)
        if ion is not None and len(r.ms2_mzs):
            got = md.annotate(root, grid, r.ms2_mzs, r.ms2_normalized_intensities, ion[1])
            if got is not None:
                slots.setdefault(ion[0], []).append(got)
    return (slots, root) if slots else None


def annotated_spectra(rows, formula):
    """(annotated spectra, ion slot, root formula) of the molecule's first annotated adduct, the lowest positive slot before the highest
    negative one, as the encoders were scored on hold-outs (mist_data.py); None if no spectrum has an annotated peak."""
    got = annotated_slots(rows, formula)
    if got is None:
        return None
    slot = min(got[0]) if min(got[0]) <= 4 else max(got[0])
    return got[0][slot], slot, got[1]


def encoder_probs(enc, spectra, dev):
    """Fingerprint probabilities of one encoder from annotated_spectra's result, merged with the number of peaks it was trained on."""
    import torch
    from mist_data import merge, collate
    got, slot, root = spectra
    f, v = merge([x[0] for x in got], [x[1] for x in got], enc.peaks)
    with torch.no_grad():
        return enc({k: x.to(dev) for k, x in collate([(f, v, slot, root)]).items()})[0][0].float().cpu().numpy()


def spectrum_cosines(encoders, rows, formula, F, dev):
    """Cosines of the unit fingerprints F to the prediction: unit probabilities averaged over the encoders per sign and over the signs the
    molecule has (lowest positive and highest negative slot, as the retrieval benchmark's 'both'); None if no spectrum has an annotated peak."""
    got = annotated_slots(rows, formula)
    if got is None:
        return None
    slots, root = got
    unit = lambda p: p / max(np.linalg.norm(p), 1e-9)
    p = np.mean([np.mean([unit(encoder_probs(e, (slots[s], s, root), dev)) for e in encoders], 0)
                 for s in {min(slots) if min(slots) <= 4 else max(slots), max(slots) if max(slots) > 4 else min(slots)}], 0)
    return F @ unit(p)


class Annotator:
    """Peak -> best subformula of the candidate formula (closest mass within `ppm`, intensities summed per subformula)."""

    def __init__(self):
        from mist import utils
        self.u = utils

    def __call__(self, formula, mz, it, adduct, ppm=20.0, cap=4_000_000):
        u = self.u
        root = u.formula_to_dense(formula)
        if np.prod(root + 1.0) > cap:
            return None
        grids = np.meshgrid(*[np.arange(int(n) + 1) for n in root], indexing='ij', sparse=False)
        forms = np.stack([g.ravel() for g in grids], 1)
        masses = forms @ u.VALID_MONO_MASSES + u.ion_to_mass[u.ion_remap.get(adduct, adduct)]
        o = np.argsort(masses)
        masses, forms = masses[o], forms[o]
        hit = {}
        for m, i in zip(np.asarray(mz, float), np.asarray(it, float)):
            a, b = np.searchsorted(masses, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)])
            if b > a and i > 0:
                j = a + int(np.argmin(np.abs(masses[a:b] - m)))
                hit[j] = hit.get(j, 0.0) + float(i)
        if not hit:
            return np.zeros((0, len(root))), np.zeros(0), root
        idx = np.array(list(hit)); val = np.array([hit[j] for j in idx])
        return forms[idx].astype(float), val / val.max(), root


def spectrum_item(ann, formula, mz, it, adduct, max_peaks=10, flat=False):
    """Item for PeakFormula.collate_fn: the top `max_peaks` annotated peaks (as FRIGID's featurizer) plus the MS1 token."""
    u = ann.u
    got = ann(formula, mz, it, adduct)
    if got is None:
        return None
    forms, val, root = got
    if max_peaks is not None and len(val):
        keep = np.argsort(val)[::-1][:min(len(val) - 1, max_peaks) or 1]
        forms, val = forms[keep], val[keep]
    if flat:
        val = np.ones_like(val)
    ion = u.get_ion_idx(u.ion_remap.get(adduct, adduct))
    return dict(peak_type=np.array([0] * len(val) + [3]), form_vec=np.vstack([forms, root[None]]), ion_vec=[ion] * (len(val) + 1),
                frag_intens=np.append(val, 1.0), name='q', instrument=u.get_instr_idx('timsTOF'))


def merge_peaks(spectra, tol=0.01):
    """Intensity-weighted merge of (mz, it) spectra, each scaled to base peak 1."""
    mz = np.concatenate([np.asarray(m, float) for m, _ in spectra])
    it = np.concatenate([np.asarray(i, float) / max(np.max(i), 1e-12) for _, i in spectra])
    o = np.argsort(mz); mz, it = mz[o], it[o]
    out_m, out_i = [], []
    for m, i in zip(mz, it):
        if out_m and m - out_m[-1] <= tol:
            s = out_i[-1] + i
            out_m[-1] = (out_m[-1] * out_i[-1] + m * i) / max(s, 1e-12); out_i[-1] = s
        else:
            out_m.append(m); out_i.append(i)
    return np.array(out_m), np.array(out_i)


def choose_spectra(rows):
    """Positive spectra of the first adduct in ION_ORDER that the molecule has: (adduct, [(mz, it), ...]), or None."""
    for ion in ION_ORDER:
        s = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in rows if r.adduct == ion and len(r.ms2_mzs)]
        if s:
            return ion, s
    return None


def fp_probs(encoders, ann, formula, adduct, spectra, dev, merged=True, max_peaks=10, flat=False):
    """Mean fingerprint probabilities over `encoders`, from the merged spectrum or averaged over the spectra."""
    import torch
    from mist.data.featurizers import PeakFormula
    specs = [merge_peaks(spectra)] if merged else spectra
    items = [spectrum_item(ann, formula, m, i, adduct, max_peaks, flat) for m, i in specs]
    if any(x is None for x in items):
        return None
    batch = PeakFormula.collate_fn(items)
    batch = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    with torch.no_grad():
        return np.mean([enc(batch)[0].cpu().numpy().mean(0) for enc in encoders], 0)


ATOMS = ('C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'Si', 'B')
LENGTH = (np.array([1.6767, -0.1943, 2.1629, 2.7547, 2.6915, -5.4804, 2.4123, 1.8328, 2.1158, 1.6692, 4.5508, 0.0, 0.6277]), 6)   # fit_lengths on 4000 train structures, rmse 3.2, spread about 2 rmse


def atom_counts(formula):
    got = dict((a, int(n or 1)) for a, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula))
    return np.array([got.get(a, 0) for a in ATOMS] + [1.0], float)


def fit_lengths(sampler, smiles):
    """Least squares of the decoder's token count on the atom counts of the formula: (coefficients, rmse)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from dlm.utils.utils_chem import smiles_to_safe
    from dlm.utils.bracket_safe_converter import safe2bracketsafe
    bracket = sampler.model.config.training.get('use_bracket_safe')
    X, y = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        t = smiles_to_safe(Chem.MolToSmiles(m)) if m is not None else None
        if t:
            X.append(atom_counts(CalcMolFormula(m)))
            y.append(len(sampler.model.tokenizer(safe2bracketsafe(t) if bracket else t)['input_ids']))
    X, y = np.array(X), np.array(y, float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return coef, float(np.sqrt(np.mean((X @ coef - y) ** 2))), len(y)


def generate(sampler, probs, formula, length=LENGTH, n_required=10, max_attempts=100, batch_size=16, randomness=10.0, threshold=THRESHOLD, amp=False):
    """Unique formula-matching structures, most often generated first, then closest to the predicted fingerprint. `length` is
    (coefficients, spread) of the token-count model; without it the sampler draws lengths from 20-100."""
    import random, torch
    from collections import Counter
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import NumRadicalElectrons
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from dlm.utils.benchmark_utils import binarize_fingerprint, normalize_formula
    target = normalize_formula(formula)
    fp = binarize_fingerprint(probs, threshold)
    query = DataStructs.ExplicitBitVect(len(fp))
    query.SetBitsFromList([int(i) for i in np.nonzero(fp)[0]])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=len(fp))
    count, rows, done = Counter(), {}, 0
    centre = None if length is None else int(round(float(atom_counts(target) @ length[0])))
    while done < max_attempts and len(rows) < n_required:
        n = min(batch_size, max_attempts - done)
        lengths = None if length is None else [max(6, centre + random.randint(-length[1], length[1])) for _ in range(n)]
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            samples = sampler.unified_conditioned_generation(formula=target, fingerprint=fp, num_samples=n, softmax_temp=1.0,
                                                             randomness=randomness, target_lengths=lengths, min_add_len=2)
        done += n
        for s in samples:
            m = Chem.MolFromSmiles(s) if s else None
            if m is None or normalize_formula(CalcMolFormula(m)) != target or any(a.GetIsotope() for a in m.GetAtoms()) or NumRadicalElectrons(m) or Chem.GetFormalCharge(m):
                continue
            k = Chem.MolToInchiKey(m)[:14]
            count[k] += 1
            if k not in rows:
                rows[k] = (Chem.MolToSmiles(m), DataStructs.TanimotoSimilarity(query, gen.GetFingerprint(m)))
    return [(s, count[k], float(v)) for k, (s, v) in sorted(rows.items(), key=lambda r: (-count[r[0]], -r[1][1]))]
