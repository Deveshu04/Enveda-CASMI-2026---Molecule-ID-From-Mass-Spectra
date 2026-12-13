# Provenance: original.
# %% [markdown]
# ## Isomer re-judge (ours)
#
# In lists without a strong library match (`library_max < 0.9` and not in `APEX_HITS`), the top `RJ_K` list candidates and
# PubChem isomers of rank 1's formula (within ±10 ppm of the measured neutral mass, top `RJ_N_ISO` by the channel score
# `fpnet_z + 0.25 * doc_z`) are scored by fold-safe FPNet (`crc32(mid) % 5`), out-of-fold CSSM on CPU float32
# (`crc32(mid) % 5`), GLACIER and ICEBERG. A 5-fold mean LightGBM lambdarank model promotes the top non-blocked
# (non-E180X-tier-A) challenger to rank 1 (old rank 1 to rank 2) only when its margin exceeds `RJ_CUT`. If ICEBERG or
# GLACIER returns under 50% non-null scores, the cell switches to `nosim` and its cuts. Any failure keeps `submission.csv`.
# %%
RJ_MODE, RJ_CUT, RJ_VARIANT = 'new', '95', 'full'
RJ_K, RJ_N_ISO, RJ_HOURS, RJ_END = 25, 120, 2.0, 8.4
REJUDGE_CODE = {}

import glob, hashlib, json, math, os, re, shutil, sys, tempfile, time, traceback, types, zlib
import numpy as np, pandas as pd

try:
    from rdkit import Chem, RDLogger
except ImportError:
    _whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
            if f'cp{sys.version_info.major}{sys.version_info.minor}-' in w][0]
    __import__('subprocess').run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', _whl], check=True)
    from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
RDLogger.DisableLog('rdApp.*')

PROTON = 1.007276
PPM = 10.0
MAX_SPECTRA = 6
DOC_W = 0.25
RAW_TOL = {'cssm': 1e-5, 'fpnet': 0.1, 'gl': 0.01, 'ice': 0.015}
FPNET_Z_TOL = 2e-3
FOLD_MEAN_TOL = 1e-5


def _ensure_code_path(code_dir=None):
    """Put unpacked REJUDGE_CODE or repo a100/rejudge + a100 on sys.path."""
    if code_dir:
        os.makedirs(code_dir, exist_ok=True)
        for name, text in REJUDGE_CODE.items():
            with open(os.path.join(code_dir, name), 'w', encoding='utf8') as f:
                f.write(text)
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        return code_dir
    here = os.path.dirname(os.path.abspath(__file__))
    rejudge = os.path.dirname(here)
    for p in (rejudge, os.path.join(os.path.dirname(rejudge), 'encoders', 'standalone')):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    return None


def canon_smiles(s):
    m = s if isinstance(s, Chem.Mol) else Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def _key14(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return (Chem.MolToInchiKey(m)[:14] or s) if m is not None else s


def _ce_list(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [float(x) for x in v if np.isfinite(float(x))]
    if v is not None and np.isfinite(float(v)):
        return [float(v)]
    return []


def pick_spectra(df):
    """Per molecule_id: up to 6 [M+H]+ positive-mode spectra ordered by crc32(spectrum_id)."""
    u = df[(df['adduct'].astype(str) == '[M+H]+') & (df['ionization_mode'].astype(str) == 'positive')]
    out = {}
    for mid, g in u.groupby('molecule_id', sort=False):
        mid = str(mid)
        order = np.argsort([zlib.crc32(str(s).encode()) for s in g['spectrum_id']], kind='stable')[:MAX_SPECTRA]
        out[mid] = [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                         prec=float(r.precursor_mz), adduct='[M+H]+', ce=_ce_list(r.collision_energy_ev))
                    for r in g.iloc[order].itertuples()]
    return out


def item_spectra(spectra):
    return [dict(mz=s['mz'], it=s['it'], prec=float(s['prec']), adduct=s['adduct'], mode='positive', instrument=None,
                 ce_ev=[float(e) for e in s['ce']], ce_orig=','.join(f'{float(e):g}' for e in s['ce']), ce_units='eV')
            for s in spectra]


def _zscore(v):
    return (v - v.mean()) / (v.std() + 1e-12)


def kept_candidates(members, iso, fp, doc, n_iso):
    """Keep all `members` in order, plus the top `n_iso` finite-FPNet isomers by fpnet_z + 0.25 * doc_z in `iso` order."""
    members = list(members)
    if n_iso <= 0 or not iso:
        return members
    all_c = members + list(iso)
    fp_a = np.array([fp.get(s, np.nan) for s in all_c], np.float64)
    doc_a = np.nan_to_num(np.array([doc.get(s, 0.0) for s in all_c], np.float64))
    ok = np.isfinite(fp_a)
    ch = np.full(len(all_c), -np.inf)
    if ok.any():
        ch[ok] = _zscore(fp_a[ok]) + DOC_W * _zscore(doc_a[ok])
    ch_iso = ch[len(members):]
    order = [i for i in np.argsort(-ch_iso, kind='stable') if np.isfinite(ch_iso[i])][:n_iso]
    return members + [iso[i] for i in sorted(order)]


def parse_cut_spec(spec):
    """Return (kind, value, is_float) for a cut spec ('90', '95', 'p<1..99>', 'soft:<0..1>', or finite float)."""
    if spec is None or isinstance(spec, bool):
        raise ValueError(f'invalid cut spec {spec!r}')
    s = str(spec)
    if s in ('90', '95'):
        return 'margin', None, False
    m = re.fullmatch(r'p(\d+)', s)
    if m:
        p = int(m.group(1))
        if not (1 <= p < 100):
            raise ValueError(f'softmax percentile cut must be in 1..99, got {spec!r}')
        return 'softmax', p / 100.0, False
    if s.startswith('soft:'):
        p = float(s[5:])
        if not math.isfinite(p) or not (0.0 < p < 1.0):
            raise ValueError(f'softmax cut must be finite in (0, 1), got {spec!r}')
        return 'softmax', p, False
    val = float(spec)
    if not math.isfinite(val):
        raise ValueError(f'non-finite cut {spec!r}')
    return 'margin', val, True


def gate_kind(spec):
    return parse_cut_spec(spec)[0]


def is_float_cut(spec):
    return parse_cut_spec(spec)[2]


def cut_values(cuts, spec):
    kind, val, is_float = parse_cut_spec(spec)
    if kind == 'margin' and not is_float:
        s = str(spec)
        return {v: cuts[v].get(s) for v in ('full', 'nosim')}
    return {'full': val, 'nosim': val}


def variants(raw, chosen):
    """Per-molecule variant and non-null share per simulator; switches all to nosim if either share < 0.5."""
    share = {}
    for sim in ('gl', 'ice'):
        tot = sum(len(v.get(sim) or ()) for v in raw.values())
        fin = sum(x is not None and math.isfinite(float(x)) for v in raw.values() for x in (v.get(sim) or ()))
        share[sim] = fin / tot if tot else 0.0
    if chosen == 'nosim' or share['gl'] < 0.5 or share['ice'] < 0.5:
        return {m: 'nosim' for m in raw}, share
    out = {}
    for m, v in raw.items():
        has_gl = any(x is not None and math.isfinite(float(x)) for x in (v.get('gl') or ()))
        has_ice = any(x is not None and math.isfinite(float(x)) for x in (v.get('ice') or ()))
        out[m] = 'full' if (has_gl and has_ice) else 'nosim'
    return out, share


def outputs(lists, fired, mode):
    from gate import apply_promotion
    if mode == 'new':
        return {m: [fired[m]] if m in fired else ['CCO'] for m in lists}
    if mode == 'old':
        return {m: [lst[0]] if m in fired else ['CCO'] for m, lst in lists.items()}
    if mode == 'apply':
        return {m: apply_promotion(lst, fired[m], key=_key14, n=25) if m in fired else list(lst) for m, lst in lists.items()}
    raise ValueError(f'unknown mode {mode!r}')


def _clean_arr(vals):
    return np.array([np.nan if v is None else float(v) for v in vals], np.float64)


def compare_raw(mid, smiles, stored, got, target_mass, ice_tol=RAW_TOL['ice']):
    tols = dict(RAW_TOL, ice=ice_tol)
    diffs, null_mm, ok = {}, {}, True
    for k, tol in tols.items():
        sv, gv = stored[k], got[k]
        if len(sv) != len(smiles) or len(gv) != len(smiles):
            ok = False
            null_mm[k] = 'length mismatch'
            continue
        mm, mx = 0, None
        for a, b in zip(sv, gv):
            fa = a is not None and math.isfinite(float(a))
            fb = b is not None and math.isfinite(float(b))
            if fa != fb:
                mm += 1
            elif fa:
                d = abs(float(b) - float(a))
                mx = d if mx is None or d > mx else mx
        diffs[k] = mx
        if mm:
            null_mm[k] = mm
            ok = False
        if mx is not None and mx > tol:
            ok = False
    return dict(ok=ok, mid=mid, diffs=diffs, null_mismatches=null_mm)


def _find_one(root, *patterns):
    for pat in patterns:
        for base in (root, os.path.join(root, 'datasets')):
            for cand in ([os.path.join(base, pat)] + sorted(glob.glob(os.path.join(base, '*', pat)))):
                if os.path.exists(cand):
                    return cand
        hits = sorted(set(glob.glob(os.path.join(root, '**', pat), recursive=True)), key=len)
        if hits:
            return hits[0]
    raise FileNotFoundError(f'none of {patterns} found under {root}')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def _casmi_modules(code_dir):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    if 'numba' not in sys.modules and __import__('importlib').util.find_spec('numba') is None:
        nb = types.ModuleType('numba')
        nb.__spec__ = __import__('importlib.machinery').machinery.ModuleSpec('numba', None)
        nb.njit = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
        nb.prange = range
        sys.modules['numba'] = nb
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra
    return chem, fpnet, merge_spectra


def _pubchem_isomers(formula, target, mass, off, buf, docs, taken_keys):
    """Canonical non-isomeric PubChem structures within ±10 ppm of `target` having RDKit formula `formula`, keyed by key14."""
    tol = target * PPM * 1e-6
    a, b = int(np.searchsorted(mass, target - tol, 'left')), int(np.searchsorted(mass, target + tol, 'right'))
    if b <= a:
        return [], {}
    o = np.asarray(off[a:b + 1]).astype(np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    doc_arr = np.zeros(b - a, np.float32)
    for d in docs:
        doc_arr += np.nan_to_num(np.asarray(d[a:b], np.float32))
    got, doc_map = [], {}
    seen = set(taken_keys)
    for i in range(b - a):
        s = raw[o[i] - o[0]:o[i + 1] - o[0]].decode('ascii')
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k = Chem.MolToInchiKey(m)[:14]
        if not k or k in seen:
            continue
        seen.add(k)
        cs = canon_smiles(m)
        if cs:
            got.append(cs)
            doc_map[cs] = float(doc_arr[i])
    return got, doc_map


def _fold_mean(boosters, x):
    return np.mean([b.predict(x) for b in boosters], axis=0)


def _load_tier_a(comp, inputs, deadline, ex_sets_fn=None, ex_keyer_fn=None):
    g_sets = ex_sets_fn or globals().get('ex_sets')
    g_keyer = ex_keyer_fn or globals().get('ex_keyer')
    if callable(g_sets) and callable(g_keyer):
        tr = _find_one(comp, 'train.parquet') if comp else _find_one(inputs, 'train.parquet')
        tier_a, _, info = g_sets(tr, inputs, deadline)
        return tier_a, g_keyer(), info
    return set(), _key14, {'source': 'none'}


def _sim_site(assets, log):
    import importlib.util
    site = '/kaggle/working/ice_site'
    wheels = os.path.join(assets, 'casmi26-iceberg', 'wheels')
    if not os.path.exists(os.path.join(site, '.ice_site_ok')):
        site = '/tmp/rj_ice_site'
        if not os.path.exists(os.path.join(site, '.ice_site_ok')):
            spec = importlib.util.spec_from_file_location('rj_ice_runner', os.path.join(assets, 'casmi26-iceberg', 'ice_runner.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.install_site(os.path.join(assets, 'casmi26-iceberg'), site, log)
    import sim_shards
    return sim_shards.runner_site(site, wheels)


def _run_sim(sim, items, assets, site_arg, device, procs, budget_s, workdir, log):
    import sim_shards
    if not items or budget_s < 30.0:
        return {}
    r_path, pkg, extra = sim_shards.runner(sim, assets)
    shards = sim_shards.split(items, max(procs * 4, 1))
    paths = sim_shards.run_parallel(r_path, pkg, site_arg, shards, procs, device, budget_s, extra, workdir=workdir, min_start_s=20.0, log=log)
    return sim_shards.merge(paths)


def _run_selftest(st_path, cuts, boosters, fp_bank, cssm_net, assets, site_arg, device, procs, tmp_dir, RF, fpnet, chem, merge_spectra, bits, log):
    st = json.load(open(st_path))
    mols = st.get('molecules') or []
    if not mols:
        log('selftest: 0 molecules in selftest.json')
        return {'molecules': 0, 'ok': True}
    sim_items = []
    for m in mols:
        assert item_spectra(m['spectra']) == m['item_spectra'], f"{m['mid']}: item_spectra mismatch"
        sim_items.append(dict(mid=m['mid'], cands=m['smiles'], spectra=m['item_spectra']))
    gl_got = _run_sim('gl', sim_items, assets, site_arg, device, procs, 600.0, os.path.join(tmp_dir, 'st_gl'), log)
    ice_got = _run_sim('ice', sim_items, assets, site_arg, device, procs, 600.0, os.path.join(tmp_dir, 'st_ice'), log)

    max_diffs = {k: None for k in ('cssm', 'fpnet', 'fpnet_z', 'gl', 'ice', 'pred_fold_mean')}
    reports = []
    for m in mols:
        mid, smis = m['mid'], m['smiles']
        z = RF.fpnet_logits(fp_bank(m['fold_identity']), m['spectra'], fpnet, chem, merge_spectra)
        fp_v = RF.fpnet_scores(z, smis, bits, chem)
        net, idx = cssm_net(m['fold_scaffold'])
        cs_v = RF.cssm_cosines(net, idx, m['spectra'], smis)
        got = dict(cssm=[None if not np.isfinite(x) else float(x) for x in cs_v],
                   fpnet=[None if not np.isfinite(x) else float(x) for x in fp_v],
                   gl=[gl_got.get(mid, {}).get(s) for s in smis],
                   ice=[ice_got.get(mid, {}).get(s) for s in smis])
        rep = compare_raw(mid, smis, m['raw'], got, m['target_mass'])
        for k in ('cssm', 'fpnet', 'gl', 'ice'):
            d = rep['diffs'].get(k)
            if d is not None and (max_diffs[k] is None or d > max_diffs[k]):
                max_diffs[k] = d
        raw_stored = {k: _clean_arr(m['raw'][k]) for k in ('cssm', 'fpnet', 'gl', 'ice')}
        df_st = RF.assemble(mid, smis, raw_stored, m['target_mass'])
        z_s = df_st['fpnet_z'].to_numpy(np.float64)
        z_g = RF.assemble(mid, smis, {'fpnet': _clean_arr(got['fpnet'])}, m['target_mass'])['fpnet_z'].to_numpy(np.float64)
        z_ok = np.isfinite(z_s) == np.isfinite(z_g)
        fz_diff = float(np.max(np.abs(z_g[np.isfinite(z_s)] - z_s[np.isfinite(z_s)]))) if (z_ok.all() and np.isfinite(z_s).any()) else None
        if fz_diff is not None and (max_diffs['fpnet_z'] is None or fz_diff > max_diffs['fpnet_z']):
            max_diffs['fpnet_z'] = fz_diff
        if not z_ok.all() or (fz_diff is not None and fz_diff > FPNET_Z_TOL):
            rep['ok'] = False
            rep['fpnet_z_diff'] = fz_diff
        for v in ('full', 'nosim'):
            cols = cuts[v]['features']
            pf = _fold_mean(boosters[v], df_st[cols].astype(np.float64))
            ref = np.array(m['pred_fold_mean'][v], np.float64)
            fd = float(np.max(np.abs(pf - ref)))
            if max_diffs['pred_fold_mean'] is None or fd > max_diffs['pred_fold_mean']:
                max_diffs['pred_fold_mean'] = fd
            if fd > FOLD_MEAN_TOL:
                rep['ok'] = False
                rep['fold_mean_diff'] = fd
        reports.append(rep)
    all_ok = all(r['ok'] for r in reports)
    log(f'selftest {"ok" if all_ok else "FAILED"}: {len(mols)} molecules, max_diffs {json.dumps(max_diffs)}')
    if not all_ok:
        raise RuntimeError(f'selftest FAILED: {reports}')
    return {'molecules': len(mols), 'ok': True, 'max_diffs': max_diffs}


def rejudge_lists(work, deadline, *, mode='new', cut='95', variant='full', k=25, n_iso=120,
                  inputs='/kaggle/input', comp=None, model_dir=None, is_rerun=False,
                  tier_a=None, keyer=None, apex_hits=None, ex_sets_fn=None, ex_keyer_fn=None,
                  well_formed=None, log=print):
    """Run the isomer re-judge over `work/submission.csv` before `deadline` and return an audit dict."""
    t0 = time.time()
    work = os.path.abspath(str(work))
    sub_path = os.path.join(work, 'submission.csv')
    audit = dict(status='init', mode=mode, cut=cut, variant=variant, is_rerun=is_rerun)
    if time.time() >= deadline:
        audit['status'] = 'skipped: deadline passed'
        log(f'rejudge: {audit["status"]}')
        return audit

    tmp_dir = tempfile.mkdtemp(prefix='rj_run_')
    code_dir = None
    try:
        code_dir = _ensure_code_path(os.path.join(tmp_dir, 'code') if REJUDGE_CODE else None)
        import lightgbm as lgb, torch
        import common, rejudge_features as RF, sim_shards
        from gate import decide, softmax_prob

        kind = gate_kind(cut)
        audit['gate_kind'] = kind

        mdir = model_dir or os.path.dirname(_find_one(inputs, os.path.join('casmi26-rejudge-model', 'cuts.json'), 'cuts.json'))
        cuts = json.load(open(os.path.join(mdir, 'cuts.json')))
        src_p = os.path.join(mdir, '_source.json')
        src_meta = json.load(open(src_p)) if os.path.exists(src_p) else {}
        log(f'rejudge model _source: dress={src_meta.get("dress")}, campaign={src_meta.get("campaign")}, campaigns={src_meta.get("campaigns")}')
        audit['model_source'] = {f: src_meta.get(f) for f in ('dress', 'campaign', 'campaigns', 'written_utc')}

        if is_rerun and src_meta.get('dress') and not is_float_cut(cut):
            audit['status'] = 'refused: dress model in scoring rerun'
            log(f'rejudge {audit["status"]}; submission.csv kept')
            return audit

        cut_vals = cut_values(cuts, cut)
        audit['cut_values'] = cut_vals
        for v_name in ('full', 'nosim'):
            assert cuts[v_name].get('scale') == 'oof', f'{v_name}: unexpected cut scale {cuts[v_name].get("scale")}'
            if cut_vals[v_name] is None:
                log(f'rejudge note: cut {cut!r} for variant {v_name} is null (never fires)')

        boosters = {}
        for v_name in ('full', 'nosim'):
            folds = cuts[v_name].get('folds') or list(range(5))
            boosters[v_name] = [lgb.Booster(model_file=os.path.join(mdir, f'model_{v_name}_f{fk}.txt')) for fk in folds]

        cssm_nets = {}
        def get_cssm(fk):
            if fk not in cssm_nets:
                p = _find_one(inputs, os.path.join(f'casmi26-cssm-oof-f{fk}', f'oof_f{fk}.pt'), f'oof_f{fk}.pt')
                ck = torch.load(p, map_location='cpu', weights_only=True)
                assert int(ck['fold']) == fk, f'{p}: fold {ck["fold"]} != {fk}'
                net = common.CSSM(len(ck['vocab']), **ck['config']).eval()
                net.load_state_dict(ck['model'])
                cssm_nets[fk] = (net, {a: i for i, a in enumerate(ck['vocab'])})
            return cssm_nets[fk]

        fpnet_dir = os.path.dirname(_find_one(inputs, os.path.join('casmi26-fold-safe-fpnet', 'fpnet_fold0.pt'), 'fpnet_fold0.pt'))
        sums_p = os.path.join(fpnet_dir, 'SHA256SUMS_FIVEFOLD.txt')
        sums = {n.strip(): h for h, n in (l.split(maxsplit=1) for l in open(sums_p) if l.strip())} if os.path.exists(sums_p) else {}
        assets = os.path.dirname(os.path.dirname(_find_one(inputs, os.path.join('casmi26-attributed-v4g-reproduction-assets', 'casmi26-iceberg', 'ice_runner.py'),
                                                          os.path.join('casmi26-iceberg', 'ice_runner.py'))))
        chem, fpnet, merge_spectra = _casmi_modules(os.path.join(assets, 'casmi26-v3-models', 'code'))
        bits = np.load(os.path.join(assets, 'casmi26-v2-pool', 'fp_bits.npy'))
        fp_dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        fp_banks = {}
        def get_fp_bank(j):
            if j not in fp_banks:
                name = f'fpnet_fold{j}.pt'
                p = os.path.join(fpnet_dir, name)
                if name in sums:
                    assert _sha256(p) == sums[name], f'{name}: sha256 mismatch'
                b = fpnet.ModelBank([p], device=fp_dev)
                if fp_dev == 'cuda':
                    b.dtype = torch.float16
                fp_banks[j] = b
            return fp_banks[j]

        gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        sim_dev = ('cuda:' + ','.join(map(str, range(gpus)))) if gpus > 1 else ('cuda' if gpus == 1 else 'cpu')
        sim_procs = max(1, gpus)
        try:
            site_arg = _sim_site(assets, log)
        except Exception as e:
            site_arg = None
            log(f'rejudge simulator site setup failed (will fall back to nosim): {e!r}')

        if not is_rerun and os.path.exists(os.path.join(mdir, 'selftest.json')):
            if site_arg is None:
                raise RuntimeError('selftest requires a working simulator site')
            audit['selftest'] = _run_selftest(os.path.join(mdir, 'selftest.json'), cuts, boosters, get_fp_bank, get_cssm,
                                              assets, site_arg, sim_dev, sim_procs, tmp_dir, RF, fpnet, chem, merge_spectra, bits, log)

        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        orig_lists = {str(m): s.split(';') for m, s in zip(sub.molecule_id, sub.smiles)}

        if cut_vals[variant] is None:
            log(f'rejudge: cut {cut!r} for requested variant {variant!r} is null (never fires)')
            audit.update(molecules_judged=0, firings=0, firings_detail=[])
            out_map = outputs(orig_lists, {}, mode)
            changed = sum(out_map[m] != orig_lists[m] for m in orig_lists)
            if mode in ('new', 'old'):
                out_df = sub.assign(smiles=[';'.join(out_map[str(m)]) for m in sub.molecule_id])
                stage_p = os.path.join(work, 'submission_rejudge.csv')
                tmp_p = stage_p + '.part'
                out_df.to_csv(tmp_p, index=False)
                os.replace(tmp_p, stage_p)
                if well_formed is not None:
                    well_formed(stage_p, same_candidates=False)
                shutil.copyfile(stage_p, sub_path)
            audit.update(changed_lists=changed, seconds=round(time.time() - t0, 1), status='ok')
            return audit

        ev = pd.read_parquet(os.path.join(work, 'frozen_candidate_evidence.parquet'), columns=['molecule_id', 'library_max'])
        lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
        lib_max = {str(m): float(v) for m, v in lib_max.items()}
        apex = {str(m) for m in (apex_hits if apex_hits is not None else (globals().get('APEX_HITS') or ()))}
        test_p = os.path.join(comp, 'test.parquet') if comp else _find_one(inputs, 'test.parquet')
        spectra_by_mid = pick_spectra(pd.read_parquet(test_p))

        active_mids = [m for m in orig_lists if m in lib_max and m in spectra_by_mid
                       and (len(orig_lists[m]) > 1 if not is_rerun else (lib_max[m] < 0.9 and m not in apex))]

        tier_dir = os.path.dirname(_find_one(inputs, os.path.join('casmi26-pubchem-tier', 'pc_mass.npy'), 'pc_mass.npy'))
        pc_mass = np.load(os.path.join(tier_dir, 'pc_mass.npy'), mmap_mode='r')
        pc_off = np.load(os.path.join(tier_dir, 'pc_off.npy'), mmap_mode='r')
        pc_buf = np.load(os.path.join(tier_dir, 'pc_smiles.npy'), mmap_mode='r')
        prior_dir = os.path.dirname(_find_one(inputs, os.path.join('casmi26-pubchem-popularity-prior', 'pc_lsid.npy'), 'pc_lsid.npy'))
        docs = (np.load(os.path.join(prior_dir, 'pc_lsid.npy'), mmap_mode='r'),
                np.load(os.path.join(prior_dir, 'pc_lpmid.npy'), mmap_mode='r'))
        if tier_a is None or keyer is None:
            mono_dl = time.monotonic() + max(0.0, min(600.0, deadline - time.time()))
            tier_a, keyer, _ = _load_tier_a(comp, inputs, mono_dl, ex_sets_fn, ex_keyer_fn)

        def _win_size(mid):
            tm = float(np.median([s['prec'] for s in spectra_by_mid[mid]])) - PROTON
            tol = tm * PPM * 1e-6
            return int(np.searchsorted(pc_mass, tm + tol, 'right') - np.searchsorted(pc_mass, tm - tol, 'left'))

        active_mids = sorted(active_mids, key=_win_size)
        log(f'rejudge: {len(active_mids)} eligible molecules (of {len(orig_lists)} rows, {len(lib_max)} in evidence, {len(spectra_by_mid)} with [M+H]+)')

        t_prep0 = time.time()
        write_reserve = min(120.0, 0.1 * max(0.0, deadline - t_prep0))
        will_sim = variant == 'full' and site_arg is not None and cut_vals['full'] is not None
        prep_deadline = (t_prep0 + 0.45 * max(0.0, deadline - t_prep0 - write_reserve)) if will_sim else (deadline - write_reserve)

        kept_cands, r1_canon, orig_by_canon, target_mass, raw = {}, {}, {}, {}, {}
        for mid in active_mids:
            if time.time() >= prep_deadline:
                log(f'rejudge: prep stopped at deadline after {len(kept_cands)}/{len(active_mids)} molecules')
                break
            lst = orig_lists[mid]
            r1_c = canon_smiles(lst[0])
            if not r1_c:
                continue
            m1 = Chem.MolFromSmiles(r1_c)
            form1 = CalcMolFormula(m1) if m1 is not None else ''
            members, seen_keys, omap = [], set(), {}
            for s in lst[:k]:
                cs = canon_smiles(s)
                if not cs:
                    continue
                k14 = _key14(cs)
                if k14 not in seen_keys:
                    seen_keys.add(k14)
                    members.append(cs)
                    omap.setdefault(cs, s)
            if not members:
                continue
            sp = spectra_by_mid[mid]
            tmass = float(np.median([s['prec'] for s in sp])) - PROTON
            iso, doc_map = ([], {}) if (not form1 or '+' in form1 or '-' in form1) else _pubchem_isomers(
                form1, tmass, pc_mass, pc_off, pc_buf, docs, seen_keys)
            all_c = members + iso
            j = zlib.crc32(mid.encode()) % 5
            z = RF.fpnet_logits(get_fp_bank(j), sp, fpnet, chem, merge_spectra)
            fp_scores = RF.fpnet_scores(z, all_c, bits, chem)
            fp_map = dict(zip(all_c, map(float, fp_scores)))
            kept = kept_candidates(members, iso, fp_map, doc_map, n_iso)
            kept_cands[mid] = kept
            r1_canon[mid] = r1_c
            orig_by_canon[mid] = omap
            target_mass[mid] = tmass
            cs_net, cs_idx = get_cssm(j)
            cs_scores = RF.cssm_cosines(cs_net, cs_idx, sp, kept)
            raw[mid] = {'fpnet': [None if not np.isfinite(fp_map[s]) else fp_map[s] for s in kept],
                        'cssm': [None if not np.isfinite(x) else float(x) for x in cs_scores],
                        'gl': [None] * len(kept), 'ice': [None] * len(kept)}

        fp_banks.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        judged = list(kept_cands)
        if active_mids and not judged:
            audit.update(molecules_judged=0, firings=0, changed_lists=0, seconds=round(time.time() - t0, 1),
                         status='skipped: deadline during prep')
            log(f'rejudge: {audit["status"]}; submission.csv kept')
            return audit
        need_sim = variant == 'full' and site_arg is not None and cut_vals['full'] is not None and len(judged) > 0
        if need_sim:
            sim_items = [dict(mid=mid, cands=kept_cands[mid], spectra=item_spectra(spectra_by_mid[mid])) for mid in judged]
            for sim in ('gl', 'ice'):
                rem = deadline - time.time() - write_reserve
                if rem < 30.0:
                    log(f'rejudge: skipping {sim}, {rem + write_reserve:.0f} s left before deadline')
                    continue
                try:
                    res = _run_sim(sim, sim_items, assets, site_arg, sim_dev, sim_procs, rem, os.path.join(tmp_dir, sim), log)
                    for mid in judged:
                        raw[mid][sim] = [res.get(mid, {}).get(s) for s in kept_cands[mid]]
                except Exception as e:
                    log(f'rejudge {sim} failed (falling back if <50%): {e!r}')

        mol_var, shares = variants(raw, variant)
        audit.update(molecules_judged=len(judged), sim_shares=shares)
        if variant == 'full' and any(v == 'nosim' for v in mol_var.values()):
            n_nosim = sum(v == 'nosim' for v in mol_var.values())
            log(f'rejudge: switched {n_nosim}/{len(mol_var)} molecules to nosim (shares gl={shares["gl"]:.3f}, ice={shares["ice"]:.3f})')

        fired, firings_log = {}, []
        for mid in judged:
            v = mol_var[mid]
            cv = cut_vals[v]
            if cv is None:
                continue
            r_in = {'cssm': _clean_arr(raw[mid]['cssm']), 'fpnet': _clean_arr(raw[mid]['fpnet'])}
            if v == 'full':
                r_in['gl'] = _clean_arr(raw[mid]['gl'])
                r_in['ice'] = _clean_arr(raw[mid]['ice'])
            df = RF.assemble(mid, kept_cands[mid], r_in, target_mass[mid])
            preds = _fold_mean(boosters[v], df[cuts[v]['features']].astype(np.float64))
            scores = dict(zip(kept_cands[mid], map(float, preds)))
            blocked = {s for s in kept_cands[mid] if keyer(s) in tier_a}
            chal = decide(scores, r1_canon[mid], blocked, cv, kind=kind)
            if chal is not None:
                fired[mid] = orig_by_canon[mid].get(chal, chal)
                entry = dict(mid=mid, variant=v, cut=cv, margin=round(scores[chal] - scores[r1_canon[mid]], 4),
                             in_list=chal in orig_by_canon[mid])
                if kind == 'softmax':
                    entry['prob'] = round(softmax_prob(scores, chal), 4)
                firings_log.append(entry)

        audit.update(firings=len(fired), firings_detail=firings_log)
        out_map = outputs(orig_lists, fired, mode)
        changed = sum(out_map[m] != orig_lists[m] for m in orig_lists)
        if mode in ('new', 'old') or changed:
            out_df = sub.assign(smiles=[';'.join(out_map[str(m)]) for m in sub.molecule_id])
            stage_p = os.path.join(work, 'submission_rejudge.csv')
            tmp_p = stage_p + '.part'
            out_df.to_csv(tmp_p, index=False)
            os.replace(tmp_p, stage_p)
            if well_formed is not None:
                well_formed(stage_p, same_candidates=False)
            else:
                f = pd.read_csv(stage_p, dtype=str, keep_default_na=False)
                assert list(f.columns) == ['molecule_id', 'smiles'] and f.molecule_id.tolist() == sub.molecule_id.tolist()
                ls = f.smiles.str.split(';')
                assert ls.map(len).between(1, 25).all() and ls.map(lambda x: all(y.strip() for y in x) and len(set(x)) == len(x)).all()
            shutil.copyfile(stage_p, sub_path)
        audit['changed_lists'] = changed
        audit['seconds'] = round(time.time() - t0, 1)
        audit['status'] = 'ok'
        log(f'rejudge ok: mode={mode} cut={cut} kind={kind} variant={variant}; molecules judged {len(judged)}, firings {len(fired)}, '
            f'changed {changed}, seconds used {audit["seconds"]:.1f} s; firings={[(x["mid"], x["variant"], x["margin"], x["prob"], x["in_list"]) if "prob" in x else (x["mid"], x["variant"], x["margin"], x["in_list"]) for x in firings_log]}')
        return audit
    except Exception as e:
        audit['status'] = f'failed: {e!r}'
        audit['seconds'] = round(time.time() - t0, 1)
        log(f'rejudge failed (submission.csv kept): {e!r}\n{traceback.format_exc()[-1500:]}')
        return audit
    finally:
        if code_dir and code_dir in sys.path:
            sys.path.remove(code_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_from_notebook(ns):
    """Entry point when called from a packed notebook cell with notebook globals `ns`."""
    if not ns.get('RUN_PIPELINE', True) and not ns.get('IS_RERUN', False):
        print('rejudge skipped: fast commit mode', flush=True)
        return
    now = time.time()
    rj_hours = ns.get('RJ_HOURS', 2.0)
    rj_end = ns.get('RJ_END', 8.4)
    dl = now + max(0.0, min(rj_hours * 3600.0, rj_end * 3600.0 - (now - float(ns.get('NB_T0', now)))))
    audit = rejudge_lists(ns['ROOT'], dl, mode=ns['RJ_MODE'], cut=ns['RJ_CUT'], variant=ns['RJ_VARIANT'],
                          k=ns.get('RJ_K', 25), n_iso=ns.get('RJ_N_ISO', 120), inputs=str(ns['INPUT']),
                          comp=str(ns['COMP']), is_rerun=bool(ns.get('IS_RERUN', False)),
                          apex_hits=ns.get('APEX_HITS'), ex_sets_fn=ns.get('ex_sets'), ex_keyer_fn=ns.get('ex_keyer'),
                          well_formed=ns.get('well_formed'), log=print)
    try:
        (ns['ROOT'] / 'rejudge_audit.json').write_text(json.dumps(audit, indent=2, default=str) + '\n')
    except Exception:
        pass
    if audit.get('status') == 'ok' and (ns['RJ_MODE'] in ('new', 'old') or audit.get('changed_lists', 0) > 0):
        ns['SUBMITTED'] = f"{ns['SUBMITTED']} -> rejudge {ns['RJ_MODE']} ({ns['RJ_VARIANT']}, cut={ns['RJ_CUT']}, {audit.get('firings', 0)} firings)"


if 'ROOT' in globals():
    run_from_notebook(globals())
