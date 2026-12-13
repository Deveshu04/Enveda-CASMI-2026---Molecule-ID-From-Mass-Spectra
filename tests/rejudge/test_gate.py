"""Provenance: original.

Tests of the re-judge gate (src/casmi_research/rejudge/gate.py) and of the notebook cell's pure parts and entry point (src/casmi_research/rejudge/cells/rejudge_cell.py):
python tests/rejudge/test_gate.py"""
import importlib.util, inspect, json, os, shutil, sys, tempfile, time, zlib
from pathlib import Path
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, 'src', 'casmi_research')
REJUDGE = os.path.join(PKG, 'rejudge')
sys.path[:0] = [REJUDGE, os.path.join(REJUDGE, 'cells')]
import numpy as np, pandas as pd
from gate import apply_promotion, decide, softmax_prob
import rejudge_cell as RC
from rejudge_cell import rejudge_lists

LISTS = {'m_a': ['CCO', 'CCN', 'CCC'], 'm_b': ['c1ccccc1O', 'c1ccccc1N'], 'm_c': ['CC(=O)O']}


def write_csv(path, lists):
    pd.DataFrame({'molecule_id': list(lists), 'smiles': [';'.join(v) for v in lists.values()]}).to_csv(path, index=False)


def test_decide_needs_margin_and_respects_blocked():
    s = {'A': 0.0, 'B': 1.2, 'C': 0.9}
    assert decide(s, 'A', set(), 1.0) == 'B'
    assert decide(s, 'A', {'B'}, 0.5) == 'C'
    assert decide(s, 'A', set(), 1.5) is None
    assert decide({'A': 2.0, 'B': 1.0}, 'A', set(), 0.1) is None


def test_apply_moves_only_rank1_and_keeps_25_unique():
    out = apply_promotion(['a', 'b', 'c'] + [f'x{i}' for i in range(22)], 'n')
    assert out[:2] == ['n', 'a'] and len(out) == 25 and len(set(out)) == 25
    out = apply_promotion(['a', 'n'] + [f'x{i}' for i in range(23)], 'n')   # challenger already in the list
    assert out[:2] == ['n', 'a'] and len(out) == 25 and len(set(out)) == 25


def test_empty_or_nan_candidates_never_fire():
    assert decide({}, 'A', set(), 0.0) is None
    assert decide({'A': np.nan, 'B': np.nan}, 'A', set(), 0.0) is None


def test_passed_deadline_keeps_file(tmp):
    write_csv(tmp / 'submission.csv', LISTS)
    before = (tmp / 'submission.csv').read_bytes()
    rejudge_lists(tmp, deadline=time.time() - 1)          # the cell's entry point
    assert (tmp / 'submission.csv').read_bytes() == before


def test_decide_edge_cases():
    assert decide({'A': 1.0, 'B': 1.0}, 'A', set(), 0.0) is None                     # a tie is no win, as train_ranker fires on margin > 0
    assert decide({'A': 0.0, 'B': 0.5, 'C': np.nan}, 'A', set(), None) is None       # a null cut never fires
    assert decide({'A': np.nan, 'B': 3.0}, 'A', set(), 0.0) is None                  # rank 1 without a score
    assert decide({'B': 3.0}, 'A', set(), 0.0) is None
    assert decide({'A': 0.0, 'B': 2.0, 'C': 2.0}, 'A', set(), 1.0) == 'B'             # first on ties, as train_ranker


def test_apply_by_key_and_short_lists():
    key = lambda s: s.lower()
    assert apply_promotion(['a', 'N', 'b'], 'n', key=key) == ['n', 'a', 'b']
    assert apply_promotion(['a'], 'n') == ['n', 'a']
    assert apply_promotion(['a', 'b'], 'a') == ['a', 'b']


def test_canon_is_trainset_canon():
    spec = importlib.util.spec_from_file_location('trainset_for_test', os.path.join(REJUDGE, 'trainset.py'))
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    for s in ['C[C@H](N)C(=O)O', 'OC(=O)/C=C/c1ccccc1', 'c1ccccc1O', '[13CH3]O', 'C1=CC=CC=C1', 'not a smiles']:
        assert RC.canon_smiles(s) == ts.canon_smiles(s), s


def test_pick_spectra_mh_positive_six_by_crc():
    rows = []
    for i in range(9):
        rows.append(dict(molecule_id='m1', spectrum_id=f's{i}', ms2_mzs=np.array([50.0 + i, 80.0]), ms2_normalized_intensities=np.array([1.0, 0.5]),
                         adduct='[M+H]+', ionization_mode='positive', precursor_mz=101.0 + i, collision_energy_ev=np.array([20.0, 40.0, 60.0])))
    rows.append(dict(molecule_id='m1', spectrum_id='na', ms2_mzs=np.array([1.0]), ms2_normalized_intensities=np.array([1.0]), adduct='[M+Na]+',
                     ionization_mode='positive', precursor_mz=123.0, collision_energy_ev=np.array([40.0])))
    rows.append(dict(molecule_id='m2', spectrum_id='neg', ms2_mzs=np.array([1.0]), ms2_normalized_intensities=np.array([1.0]), adduct='[M+H]+',
                     ionization_mode='negative', precursor_mz=99.0, collision_energy_ev=np.array([40.0])))
    sp = RC.pick_spectra(pd.DataFrame(rows))
    assert set(sp) == {'m1'} and len(sp['m1']) == 6
    want = sorted((f's{i}' for i in range(9)), key=lambda s: zlib.crc32(s.encode()))[:6]
    assert [s['prec'] for s in sp['m1']] == [101.0 + int(w[1:]) for w in want]
    s0 = sp['m1'][0]
    assert set(s0) == {'mz', 'it', 'prec', 'adduct', 'ce'} and s0['adduct'] == '[M+H]+' and s0['ce'] == [20.0, 40.0, 60.0]
    assert all(type(x) is float for x in s0['mz'] + s0['it'] + s0['ce'])


def test_item_spectra_is_rj_fpnet_item_spectra():
    spec = importlib.util.spec_from_file_location('rj_fpnet_run', os.path.join(PKG, 'campaigns', 'slots', 'rj', 'jobs', 'rj-fpnet', 'run.py'))
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    sp = [dict(mz=[50.0, 80.5], it=[1.0, 0.25], prec=101.0, adduct='[M+H]+', ce=[20.0, 40.0, 60.0]),
          dict(mz=[60.0], it=[1.0], prec=101.0, adduct='[M+H]+', ce=[40.0])]
    assert RC.item_spectra(sp) == run.item_spectra(sp)


def test_kept_list_always_and_best_isomers_by_channel():
    members = ['L1', 'L2']
    iso = ['I1', 'I2', 'I3', 'I4']
    fp = {'L1': 0.0, 'L2': -5.0, 'I1': 1.0, 'I2': np.nan, 'I3': 3.0, 'I4': 2.0}
    doc = {'L1': 0.0, 'L2': 0.0, 'I1': 0.0, 'I2': 9.0, 'I3': 0.0, 'I4': 0.0}
    assert RC.kept_candidates(members, iso, fp, doc, 2) == ['L1', 'L2', 'I3', 'I4']
    doc['I1'] = 50.0
    assert RC.kept_candidates(members, iso, fp, doc, 2) == ['L1', 'L2', 'I1', 'I3']
    assert RC.kept_candidates(members, iso, fp, doc, 0) == ['L1', 'L2']


def test_cut_values_null_and_float():
    cuts = {'full': {'95': None, '90': 0.4, 'scale': 'oof'}, 'nosim': {'95': 1.5, '90': None, 'scale': 'oof'}}
    assert RC.cut_values(cuts, '95') == {'full': None, 'nosim': 1.5}
    assert RC.cut_values(cuts, '90') == {'full': 0.4, 'nosim': None}
    assert RC.cut_values(cuts, 0.25) == {'full': 0.25, 'nosim': 0.25} == RC.cut_values(cuts, '0.25')


def test_variant_per_molecule_and_global_switch():
    raw = {'m1': {'gl': [0.1, 0.2, None, 0.3], 'ice': [0.1, None, 0.2, 0.3]},
           'm2': {'gl': [None, None, None], 'ice': [0.1, 0.2, 0.3]},
           'm3': {'gl': [0.1, 0.2], 'ice': [0.4, 0.5]}}
    v, share = RC.variants(raw, 'full')
    assert v == {'m1': 'full', 'm2': 'nosim', 'm3': 'full'} and share['gl'] == 5 / 9 and share['ice'] == 8 / 9
    raw['m3']['gl'] = [None, None]
    v, share = RC.variants(raw, 'full')
    assert v == {'m1': 'nosim', 'm2': 'nosim', 'm3': 'nosim'} and share['gl'] < 0.5
    assert RC.variants({'m1': {'gl': [0.1], 'ice': [0.2]}}, 'nosim')[0] == {'m1': 'nosim'}


def test_outputs_by_mode():
    lists = {'m1': ['a', 'b', 'c'], 'm2': ['d', 'e'], 'm3': ['f']}
    fired = {'m1': 'c', 'm2': 'z'}
    assert RC.outputs(lists, fired, 'new') == {'m1': ['c'], 'm2': ['z'], 'm3': ['CCO']}
    assert RC.outputs(lists, fired, 'old') == {'m1': ['a'], 'm2': ['d'], 'm3': ['CCO']}
    assert RC.outputs(lists, fired, 'apply') == {'m1': ['c', 'a', 'b'], 'm2': ['z', 'd', 'e'], 'm3': ['f']}


def test_selftest_compare_tolerances():
    smiles = ['CCO', 'CCN', 'CCC']
    stored = {'cssm': [0.1, 0.2, 0.3], 'fpnet': [1.0, 2.0, 3.0], 'gl': [0.5, None, 0.2], 'ice': [0.4, 0.3, 0.2]}
    ok = {'cssm': [0.1 + 5e-6, 0.2, 0.3], 'fpnet': [1.05, 2.0, 3.0], 'gl': [0.501, None, 0.2], 'ice': [0.4, 0.3, 0.2]}
    r = RC.compare_raw('m', smiles, stored, ok, 46.04)
    assert r['ok'], r
    bad = dict(ok, cssm=[0.1 + 5e-5, 0.2, 0.3])
    assert not RC.compare_raw('m', smiles, stored, bad, 46.04)['ok']
    assert not RC.compare_raw('m', smiles, stored, dict(ok, gl=[0.5, 0.1, 0.2]), 46.04)['ok']      # a null that became a value


def test_dress_model_refused_in_rerun_keeps_file(tmp):
    write_csv(tmp / 'submission.csv', LISTS)
    model = tmp / 'casmi26-rejudge-model'
    model.mkdir()
    cut = {'90': None, '95': None, 'scale': 'oof', 'folds': [0, 1, 2, 3, 4], 'features': []}
    (model / 'cuts.json').write_text(json.dumps({'full': cut, 'nosim': cut}))
    (model / '_source.json').write_text(json.dumps({'dress': True, 'campaign': 'c1', 'campaigns': {}}))
    (model / 'selftest.json').write_text(json.dumps({'molecules': []}))
    before = (tmp / 'submission.csv').read_bytes()
    a = rejudge_lists(tmp, deadline=time.time() + 600, model_dir=str(model), is_rerun=True, cut='95', log=lambda *x: None)
    assert a['status'].startswith('refused') and (tmp / 'submission.csv').read_bytes() == before
    a = rejudge_lists(tmp, deadline=time.time() + 600, model_dir=str(model), is_rerun=True, cut=0.5, inputs=str(tmp / 'none'), log=lambda *x: None)
    assert not a['status'].startswith('refused') and a['status'].startswith('failed') and (tmp / 'submission.csv').read_bytes() == before


def _mock_rejudge_env(tmp, *, full_cut=0.2, nosim_cut=0.2, extra_test_rows=(), extra_pc=(), base_lists=None, ev_rows=None):
    import lightgbm as lgb, torch
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    sys.path.insert(0, os.path.join(PKG, 'encoders', 'standalone'))
    import common, rejudge_features as RF

    cands = ['CCCO', 'CC(C)O', 'CCOC']
    masses = np.array([CalcExactMolWt(Chem.MolFromSmiles(s)) for s in cands], np.float64)
    prec_ok = float(masses[0] + RC.PROTON)

    inp, comp = tmp / 'input', tmp / 'comp'
    comp.mkdir(parents=True)
    test_rows = [
        dict(molecule_id='m_ok', spectrum_id='s1', ms2_mzs=[41.0, 43.0], ms2_normalized_intensities=[1.0, 0.5],
             adduct='[M+H]+', ionization_mode='positive', precursor_mz=prec_ok, collision_energy_ev=[20.0]),
        dict(molecule_id='m_ok', spectrum_id='s2', ms2_mzs=[41.0], ms2_normalized_intensities=[1.0],
             adduct='[M-H]-', ionization_mode='negative', precursor_mz=prec_ok - 2.0, collision_energy_ev=[20.0]),
        dict(molecule_id='m_lib', spectrum_id='s3', ms2_mzs=[41.0], ms2_normalized_intensities=[1.0],
             adduct='[M+H]+', ionization_mode='positive', precursor_mz=prec_ok, collision_energy_ev=[20.0]),
        dict(molecule_id='m_apex', spectrum_id='s4', ms2_mzs=[41.0], ms2_normalized_intensities=[1.0],
             adduct='[M+H]+', ionization_mode='positive', precursor_mz=prec_ok, collision_energy_ev=[20.0]),
    ] + list(extra_test_rows)
    pd.DataFrame(test_rows).to_parquet(comp / 'test.parquet', index=False)

    assets = inp / 'casmi26-attributed-v4g-reproduction-assets'
    casmi_dir = assets / 'casmi26-v3-models' / 'code' / 'casmi'
    casmi_dir.mkdir(parents=True)
    (casmi_dir / '__init__.py').write_text('')
    (casmi_dir / 'chem.py').write_text(
        'import numpy as np\n'
        'def adduct_index(a): return 0\n'
        'def raw_fingerprint(s): return np.array([1.0, 0.0, 1.0, 2.0] if s in ("CCOC", "CCCCO") else [1.0, 0.0, 0.0, 0.0], np.float32)\n'
    )
    (casmi_dir / 'fpnet.py').write_text(
        'import numpy as np\n'
        'class ModelBank:\n'
        '    def __init__(self, paths, device="cpu"): self.models, self.nbits = paths, 4\n'
        '    def logits_el(self, items): return np.ones((len(items), 4), np.float32), None\n'
        'def prep_peaks(mz, it, prec): return np.asarray(mz, np.float32), np.asarray(it, np.float32)\n'
    )
    (casmi_dir / 'spectra.py').write_text('def merge_spectra(peaks): return peaks[0][0], peaks[0][1]\n')
    (assets / 'casmi26-v2-pool').mkdir(parents=True)
    np.save(assets / 'casmi26-v2-pool' / 'fp_bits.npy', np.arange(4, dtype=np.int64))
    (assets / 'casmi26-iceberg').mkdir(parents=True)
    (assets / 'casmi26-iceberg' / 'ice_runner.py').write_text('def install_site(*a): raise RuntimeError("no wheels")\n')

    all_pc = [(masses[i], cands[i]) for i in range(len(cands))] + list(extra_pc)
    all_pc.sort(key=lambda x: x[0])
    prior = inp / 'casmi26-pubchem-popularity-prior'
    tier_dir = prior / 'casmi26-pubchem-tier'
    tier_dir.mkdir(parents=True)
    tier_smis = [s.encode('ascii') for _, s in all_pc]
    np.save(tier_dir / 'pc_mass.npy', np.array([m for m, _ in all_pc], np.float64))
    np.save(tier_dir / 'pc_off.npy', np.cumsum([0] + [len(b) for b in tier_smis], dtype=np.int64))
    np.save(tier_dir / 'pc_smiles.npy', np.frombuffer(b''.join(tier_smis), dtype=np.uint8))
    np.save(prior / 'pc_lsid.npy', np.ones(len(all_pc), np.float32))
    np.save(prior / 'pc_lpmid.npy', np.zeros(len(all_pc), np.float32))

    fp_dir = inp / 'casmi26-fold-safe-fpnet'
    fp_dir.mkdir(parents=True)
    torch.manual_seed(0)
    net = common.CSSM(2, dim=8, d=12, mol_hidden=16, layers=1, heads=2).eval()
    for fk in range(5):
        (fp_dir / f'fpnet_fold{fk}.pt').write_bytes(b'stub')
        cd = inp / f'casmi26-cssm-oof-f{fk}'
        cd.mkdir(parents=True)
        torch.save({'vocab': ['[M+H]+', '[M-H]-'], 'config': {'dim': 8, 'd': 12, 'mol_hidden': 16, 'layers': 1, 'heads': 2},
                    'fold': fk, 'model': net.state_dict()}, cd / f'oof_f{fk}.pt')

    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        fp_vals = rng.normal(size=3)
        fp_vals[2] = fp_vals.max() + 2.0 if i % 2 == 0 else fp_vals.min()
        fp_vals[1] = fp_vals.max() + 2.0 if i % 2 == 1 else fp_vals[1]
        y = [int(v == fp_vals.max()) for v in fp_vals]
        f = RF.assemble(f'tr_{i}', ['CCCO', 'CC(C)O', 'CCOC'], {'cssm': rng.normal(size=3), 'fpnet': fp_vals,
                                                                  'gl': rng.normal(size=3), 'ice': rng.normal(size=3)}, prec_ok - RC.PROTON)
        f['y'] = y
        rows.append(f)
    tdf = pd.concat(rows, ignore_index=True)
    model_dir = inp / 'casmi26-rejudge-model'
    model_dir.mkdir(parents=True)
    nosim_cols = [c for c in RF.FEATURES if c not in RF.SIM_FEATURES]
    for v_name, cols in (('full', RF.FEATURES), ('nosim', nosim_cols)):
        rk = lgb.LGBMRanker(objective='lambdarank', n_estimators=30, num_leaves=4, min_child_samples=5, random_state=0, verbosity=-1)
        rk.fit(tdf[cols], tdf.y, group=[3] * 40)
        for fk in range(5):
            rk.booster_.save_model(str(model_dir / f'model_{v_name}_f{fk}.txt'))
    cuts = {'full': {'90': 0.1, '95': full_cut, 'scale': 'oof', 'folds': [0, 1, 2, 3, 4], 'features': RF.FEATURES},
            'nosim': {'90': 0.1, '95': nosim_cut, 'scale': 'oof', 'folds': [0, 1, 2, 3, 4], 'features': nosim_cols}}
    (model_dir / 'cuts.json').write_text(json.dumps(cuts))
    (model_dir / '_source.json').write_text(json.dumps({'dress': False, 'campaign': 'real1', 'campaigns': {}}))

    tier_a = {Chem.MolToInchiKey(Chem.MolFromSmiles('CC(C)O'))[:14]}
    base_lists = base_lists or {'m_ok': ['CCCO', 'CCCN'], 'm_lib': ['CCCO', 'CCCN'], 'm_apex': ['CCCO', 'CCCN']}
    ev_rows = ev_rows or [{'molecule_id': 'm_ok', 'library_max': 0.4}, {'molecule_id': 'm_lib', 'library_max': 0.95},
                          {'molecule_id': 'm_apex', 'library_max': 0.4}]
    pd.DataFrame(ev_rows).to_parquet(tmp / 'frozen_candidate_evidence.parquet', index=False)
    return inp, comp, tier_a, base_lists, prec_ok


def test_rejudge_lists_end_to_end_nosim_e180x_and_modes(tmp):
    inp, comp, tier_a, base_lists, _ = _mock_rejudge_env(tmp)
    write_csv(tmp / 'submission.csv', base_lists)
    a = rejudge_lists(tmp, deadline=time.time() + 600, mode='apply', cut='95', variant='full',
                      inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                      apex_hits={'m_apex'}, log=lambda *x: None)
    assert a['status'] == 'ok' and a['molecules_judged'] == 1 and a['firings'] == 1, a
    got_apply = pd.read_csv(tmp / 'submission.csv', dtype=str).set_index('molecule_id').smiles.to_dict()
    assert got_apply['m_ok'] == 'CCOC;CCCO;CCCN' and got_apply['m_lib'] == 'CCCO;CCCN' and got_apply['m_apex'] == 'CCCO;CCCN'

    for mode, want_ok in (('new', 'CCOC'), ('old', 'CCCO')):
        write_csv(tmp / 'submission.csv', base_lists)
        am = rejudge_lists(tmp, deadline=time.time() + 600, mode=mode, cut='95', variant='full',
                           inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                           apex_hits={'m_apex'}, log=lambda *x: None)
        assert am['status'] == 'ok' and am['firings'] == 1
        gm = pd.read_csv(tmp / 'submission.csv', dtype=str).set_index('molecule_id').smiles.to_dict()
        assert gm['m_ok'] == want_ok and gm['m_lib'] == 'CCO' and gm['m_apex'] == 'CCO'


def test_null_full_cut_never_falls_back_to_nosim_and_fires(tmp):
    inp, comp, tier_a, base_lists, _ = _mock_rejudge_env(tmp, full_cut=None, nosim_cut=0.1)
    write_csv(tmp / 'submission.csv', base_lists)
    before = (tmp / 'submission.csv').read_bytes()
    a = rejudge_lists(tmp, deadline=time.time() + 600, mode='apply', cut='95', variant='full',
                      inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                      apex_hits={'m_apex'}, log=lambda *x: None)
    assert a['status'] == 'ok' and a['firings'] == 0 and a['molecules_judged'] == 0, a
    assert (tmp / 'submission.csv').read_bytes() == before

    an = rejudge_lists(tmp, deadline=time.time() + 600, mode='new', cut='95', variant='full',
                       inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                       apex_hits={'m_apex'}, log=lambda *x: None)
    assert an['status'] == 'ok' and an['firings'] == 0
    gm = pd.read_csv(tmp / 'submission.csv', dtype=str).set_index('molecule_id').smiles.to_dict()
    assert all(v == 'CCO' for v in gm.values())


def test_prep_loop_stops_at_deadline_and_orders_smallest_window_first(tmp):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    sys.path.insert(0, os.path.join(PKG, 'encoders', 'standalone'))
    import rejudge_features as RF

    big_mass = float(CalcExactMolWt(Chem.MolFromSmiles('CCCCO')))
    prec_big = big_mass + RC.PROTON
    extra_pc = [(big_mass + 1e-6 * i, f'{"C" * (4 + i % 3)}O') for i in range(10)]
    extra_rows = [dict(molecule_id='m_big', spectrum_id='s_big', ms2_mzs=[41.0], ms2_normalized_intensities=[1.0],
                       adduct='[M+H]+', ionization_mode='positive', precursor_mz=prec_big, collision_energy_ev=[20.0])]
    # Put m_big BEFORE m_ok in submission.csv; m_ok has smaller window (3 vs >=10), so m_ok must run first
    base_lists = {'m_big': ['CCCCO', 'CCCN'], 'm_ok': ['CCCO', 'CCCN']}
    ev_rows = [{'molecule_id': 'm_big', 'library_max': 0.4}, {'molecule_id': 'm_ok', 'library_max': 0.4}]
    inp, comp, tier_a, _, _ = _mock_rejudge_env(tmp, extra_test_rows=extra_rows, extra_pc=extra_pc,
                                                base_lists=base_lists, ev_rows=ev_rows)

    # Case A: prep deadline expires before 1st molecule -> submission.csv kept unchanged even in 'new' mode
    write_csv(tmp / 'submission.csv', base_lists)
    before = (tmp / 'submission.csv').read_bytes()
    orig_logits = RF.fpnet_logits
    a0 = rejudge_lists(tmp, deadline=time.time() + 0.01, mode='new', cut='95', variant='nosim',
                       inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14, log=lambda *x: None)
    assert a0['status'] == 'skipped: deadline during prep' and a0['molecules_judged'] == 0, a0
    assert (tmp / 'submission.csv').read_bytes() == before

    # Case B: prep stops after 1 molecule; smallest window (m_ok) must be the 1 prepared & fired. The cell reads a clock
    # that advances only inside the slowed fingerprint step, so the outcome does not depend on the machine's speed.
    write_csv(tmp / 'submission.csv', base_lists)

    class Clock:
        def __init__(self):
            self.now = time.time()

        def time(self):
            return self.now

        def __getattr__(self, name):
            return getattr(time, name)

    clock = Clock()

    def slow_first_logits(*a, **k):
        clock.now += 1.4
        return orig_logits(*a, **k)

    RF.fpnet_logits, RC.time = slow_first_logits, clock
    try:
        a1 = rejudge_lists(tmp, deadline=clock.now + 1.5, mode='apply', cut='95', variant='nosim',
                           inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14, log=lambda *x: None)
    finally:
        RF.fpnet_logits, RC.time = orig_logits, time
    assert a1['status'] == 'ok' and a1['molecules_judged'] == 1 and a1['firings'] == 1, a1
    assert a1['firings_detail'][0]['mid'] == 'm_ok'
    got = pd.read_csv(tmp / 'submission.csv', dtype=str).set_index('molecule_id').smiles.to_dict()
    assert got['m_ok'] == 'CCOC;CCCO;CCCN' and got['m_big'] == 'CCCCO;CCCN'


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f'expected {exc.__name__} for {fn.__name__}{args!r} {kwargs!r}')


def test_decide_softmax_isolated_vs_clustered_and_edge_cases():
    # Isolated peak fires when prob >= cut and margin > 0
    iso = {'A': 0.0, 'B': 4.0, 'C': 0.0}
    p_b = softmax_prob(iso, 'B')
    assert abs(p_b - 1.0 / (1.0 + 2.0 * np.exp(-4.0))) < 1e-12
    assert decide(iso, 'A', set(), 0.95, kind='softmax') == 'B'
    assert decide(iso, 'A', set(), 0.98, kind='softmax') is None

    # Clustered high-margin near-tie: margin=10 passes margin gate, fails softmax gate
    clustered = {'A': 0.0, 'B': 10.0, 'C': 9.8}
    assert decide(clustered, 'A', set(), 5.0, kind='margin') == 'B'
    assert decide(clustered, 'A', set(), 0.90, kind='softmax') is None

    # Blocked candidates stay in the softmax denominator; unblocked isolated peak can still win
    assert decide({'A': 0.0, 'B': 10.0, 'C': 5.0}, 'A', {'B'}, 0.90, kind='softmax') is None
    assert decide({'A': 0.0, 'B': -10.0, 'C': 5.0}, 'A', {'B'}, 0.95, kind='softmax') == 'C'

    # Ties, non-positive margin, missing/NaN, null cut
    assert decide({'A': 0.0, 'B': 5.0, 'C': 5.0}, 'A', set(), 0.90, kind='softmax') is None
    assert decide({'A': 0.0, 'B': 5.0, 'C': 5.0}, 'A', set(), 0.45, kind='softmax') == 'B'
    assert decide({'A': 5.0, 'B': 5.0}, 'A', set(), 0.1, kind='softmax') is None
    assert decide({'A': 5.0, 'B': 1.0}, 'A', set(), 0.01, kind='softmax') is None
    assert decide({'A': np.nan, 'B': 5.0}, 'A', set(), 0.90, kind='softmax') is None
    assert decide({'B': 5.0}, 'A', set(), 0.90, kind='softmax') is None
    assert decide({'A': 0.0, 'B': 5.0, 'C': np.nan}, 'A', set(), 0.95, kind='softmax') == 'B'
    assert decide({'A': 0.0, 'B': np.nan}, 'A', set(), 0.90, kind='softmax') is None
    assert decide(iso, 'A', set(), None, kind='softmax') is None
    assert softmax_prob(iso, 'MISSING') is None
    assert softmax_prob({'A': np.nan}, 'A') is None

    # Invalid kind or out-of-range / non-finite softmax cut
    _raises(ValueError, decide, iso, 'A', set(), 0.90, kind='other')
    _raises(ValueError, decide, iso, 'A', set(), None, kind='other')
    for bad_cut in (0.0, 1.0, -0.1, 1.2, np.nan, np.inf, -np.inf, 'bad'):
        _raises(ValueError, decide, iso, 'A', set(), bad_cut, kind='softmax')


def test_cut_spec_parsing_and_validation():
    cuts = {'full': {'90': 0.4, '95': None}, 'nosim': {'90': None, '95': 1.5}}
    assert RC.gate_kind('90') == 'margin' and not RC.is_float_cut('90') and RC.cut_values(cuts, '90') == {'full': 0.4, 'nosim': None}
    assert RC.gate_kind('95') == 'margin' and not RC.is_float_cut('95') and RC.cut_values(cuts, '95') == {'full': None, 'nosim': 1.5}
    assert RC.gate_kind('p95') == 'softmax' and not RC.is_float_cut('p95') and RC.cut_values(cuts, 'p95') == {'full': 0.95, 'nosim': 0.95}
    assert RC.gate_kind('p1') == 'softmax' and RC.cut_values(cuts, 'p1') == {'full': 0.01, 'nosim': 0.01}
    assert RC.gate_kind('p99') == 'softmax' and RC.cut_values(cuts, 'p99') == {'full': 0.99, 'nosim': 0.99}
    assert RC.gate_kind('soft:0.90') == 'softmax' and not RC.is_float_cut('soft:0.90')
    assert RC.cut_values(cuts, 'soft:0.90') == {'full': 0.9, 'nosim': 0.9}
    assert RC.gate_kind('8.5') == 'margin' and RC.is_float_cut('8.5') and RC.cut_values(cuts, '8.5') == {'full': 8.5, 'nosim': 8.5}

    for bad in ('p0', 'p100', 'p-1', 'p95.5', 'soft:0.0', 'soft:1.0', 'soft:1.2', 'soft:-0.2', 'soft:nan', 'soft:inf', 'soft:x', 'nan', 'inf', 'abc', None, True):
        _raises(ValueError, RC.gate_kind, bad)
        _raises(ValueError, RC.is_float_cut, bad)
        _raises(ValueError, RC.cut_values, cuts, bad)


def test_rejudge_lists_softmax_p90_dress_and_firing(tmp):
    # Dress model must still be refused in scoring rerun for softmax cuts
    dress_dir = tmp / 'dress_model'
    dress_dir.mkdir()
    cut = {'90': None, '95': None, 'scale': 'oof', 'folds': [0, 1, 2, 3, 4], 'features': []}
    (dress_dir / 'cuts.json').write_text(json.dumps({'full': cut, 'nosim': cut}))
    (dress_dir / '_source.json').write_text(json.dumps({'dress': True, 'campaign': 'c1', 'campaigns': {}}))
    write_csv(tmp / 'submission.csv', LISTS)
    before = (tmp / 'submission.csv').read_bytes()
    refused = rejudge_lists(tmp, deadline=time.time() + 600, model_dir=str(dress_dir), is_rerun=True, cut='p90', log=lambda *x: None)
    assert refused['status'].startswith('refused') and refused['gate_kind'] == 'softmax', refused
    assert (tmp / 'submission.csv').read_bytes() == before

    # End-to-end firing with cut='p90' records prob and promotes softmax-confident challenger
    inp, comp, tier_a, base_lists, _ = _mock_rejudge_env(tmp)
    write_csv(tmp / 'submission.csv', base_lists)
    a = rejudge_lists(tmp, deadline=time.time() + 600, mode='apply', cut='p90', variant='full',
                      inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                      apex_hits={'m_apex'}, log=lambda *x: None)
    assert a['status'] == 'ok' and a['gate_kind'] == 'softmax' and a['cut_values'] == {'full': 0.9, 'nosim': 0.9}, a
    assert a['molecules_judged'] == 1 and a['firings'] == 1 and a['changed_lists'] == 1, a
    detail = a['firings_detail'][0]
    assert detail['mid'] == 'm_ok' and 0.9 <= detail['prob'] <= 1.0, detail
    got = pd.read_csv(tmp / 'submission.csv', dtype=str).set_index('molecule_id').smiles.to_dict()
    assert got['m_ok'] == 'CCOC;CCCO;CCCN' and got['m_lib'] == 'CCCO;CCCN' and got['m_apex'] == 'CCCO;CCCN'

    # Tighter softmax threshold above observed prob does not fire
    write_csv(tmp / 'submission.csv', base_lists)
    hi = rejudge_lists(tmp, deadline=time.time() + 600, mode='apply', cut='soft:0.999', variant='full',
                       inputs=str(inp), comp=str(comp), is_rerun=True, tier_a=tier_a, keyer=RC._key14,
                       apex_hits={'m_apex'}, log=lambda *x: None)
    assert hi['status'] == 'ok' and hi['gate_kind'] == 'softmax' and hi['firings'] == 0 and hi['changed_lists'] == 0, hi


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        if inspect.signature(f).parameters:
            tmp = Path(tempfile.mkdtemp(prefix='test_gate_'))
            try:
                f(tmp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        else:
            f()
    print(f'{len(tests)} passed')
