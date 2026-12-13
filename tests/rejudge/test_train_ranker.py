"""Provenance: original.

Tests of src/casmi_research/rejudge/train_ranker.py on synthetic data and a toy input folder:
python tests/rejudge/test_train_ranker.py"""
import hashlib, importlib.util, json, os, sys, tempfile
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, 'src', 'casmi_research')
REJUDGE = os.path.join(PKG, 'rejudge')
sys.path.insert(0, REJUDGE)
import numpy as np, pandas as pd
from rejudge_features import FEATURES, RAW, SIM_FEATURES, assemble
import build_train_kernel as BTK
import train_ranker as TR
from train_ranker import Refused, channel, check_campaigns, cut_table, cuts, fit_oof, load, locate, mass_rule, table, top1

RJ_FPNET = os.path.join(PKG, 'campaigns', 'slots', 'rj', 'jobs', 'rj-fpnet', 'run.py')
POOL = ['CCO', 'CCN', 'CCC', 'CCCO', 'CCCN', 'CC(C)O', 'c1ccccc1', 'Oc1ccccc1', 'CC(=O)O', 'CCOC', 'NCCO', 'OCC(O)CO', 'CCCCO',
        'CCS', 'CCP', 'CCCl', 'CCBr', 'C1CCCCC1', 'CC=O', 'CNC']


def synthetic(n_mol, n_cand, signal, noise=0.0, seed=0):
    """Molecules of n_cand candidates: `signal` is a for the truth and 0 for the others, plus noise x N(0, 1) each, with a = 1
    without noise and a ~ U(0, 2) per molecule with noise (hopeless and easy molecules); the other raw features are N(0, 1).
    The proxy leader is the top fpnet, made the truth in about a third of the molecules."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(n_mol):
        t = int(rng.integers(n_cand))
        raw = {f: rng.normal(size=n_cand) for f in RAW}
        raw[signal] = noise * rng.normal(size=n_cand)
        raw[signal][t] += rng.uniform(0, 2) if noise else 1.0
        if signal != 'fpnet' and rng.random() < 1 / 3:
            raw['fpnet'][t] = raw['fpnet'].max() + 0.5
        f = assemble(f'm{i:04d}', [POOL[(i + j) % len(POOL)] for j in range(n_cand)], raw, 46.04)
        f['truth'] = np.arange(n_cand) == t
        f['proxy_leader'] = np.arange(n_cand) == int(np.argmax(raw['fpnet']))
        f['fold_scaffold'] = i % 5
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def test_oof_learns_a_clean_signal():
    df = synthetic(n_mol=200, n_cand=20, signal='cssm')
    oof = fit_oof(df, FEATURES)
    assert top1(df, oof) > 0.95


def test_cut_table_monotone_and_cuts_reach_targets():
    df = synthetic(n_mol=300, n_cand=20, signal='cssm', noise=0.5)
    t = cut_table(df, fit_oof(df, FEATURES), 'proxy_leader')
    assert (t.fires.diff().dropna() <= 0).all()
    c = cuts(t)
    assert t.loc[t.margin == c['95'], 'precision'].iloc[0] >= 0.95
    assert t.loc[t.margin == c['90'], 'precision'].iloc[0] >= 0.90 and c['90'] <= c['95']
    assert t.precision.iloc[0] < 0.95 and t.fires.iloc[-1] == 0
    assert c['fires']['95'] >= 20 and c['fires']['95'] == t.loc[t.margin == c['95'], 'fires'].iloc[0]
    assert 0 < c['wilson95']['95'] < c['precision']['95'] and 'wilson95' in t


def test_oof_never_sees_its_own_fold_or_untrained_molecules():
    df = synthetic(n_mol=100, n_cand=10, signal='cssm', noise=0.5, seed=1)
    base = fit_oof(df, FEATURES)
    moved = df.copy()
    f0 = (moved.fold_scaffold == 0).to_numpy()
    moved.loc[f0, 'truth'] = moved.loc[f0, 'truth'].groupby(moved.loc[f0, 'mid']).shift(1, fill_value=False).to_numpy()
    after = fit_oof(moved, FEATURES)
    assert np.array_equal(base[f0], after[f0]) and not np.array_equal(base[~f0], after[~f0])
    held = df.copy()
    held['train'] = held.mid.isin(held.mid.unique()[::3])
    off = held.copy()
    shuffled = ~off.train.to_numpy()
    off.loc[shuffled, 'truth'] = off.loc[shuffled, 'truth'].groupby(off.loc[shuffled, 'mid']).shift(1, fill_value=False).to_numpy()
    assert np.array_equal(fit_oof(held, FEATURES), fit_oof(off, FEATURES))


def test_saved_fold_booster_reproduces_its_oof_fold():
    import lightgbm as lgb
    df = synthetic(n_mol=100, n_cand=10, signal='cssm', noise=0.5, seed=2)
    folds = {}
    oof = fit_oof(df, FEATURES, folds)
    assert sorted(folds) == [0, 1, 2, 3, 4]
    with tempfile.TemporaryDirectory() as d:
        for k, b in folds.items():
            path = os.path.join(d, f'model_full_f{k}.txt')
            b.save_model(path)
            held = (df.fold_scaffold == k).to_numpy()
            got = lgb.Booster(model_file=path).predict(df.loc[held, FEATURES])
            assert np.array_equal(got, oof[held]), (k, np.abs(got - oof[held]).max())
    assert np.array_equal(oof, fit_oof(df, FEATURES))


def test_cut_table_by_hand():
    """m1 right leader flipped at margin 0.3; m2 wrong leader, truth challenger at 1.0; m3 wrong challenger at 0.5; m4 without
    its truth (forced), challenger at 0.82; m5 right leader on top; m6 only its leader."""
    rows = [('m1', 0.0, 1, 1), ('m1', 0.3, 0, 0), ('m1', -1.0, 0, 0),
            ('m2', 0.0, 0, 1), ('m2', 1.0, 1, 0), ('m2', 0.2, 0, 0),
            ('m3', 0.0, 0, 1), ('m3', 0.5, 0, 0), ('m3', -0.5, 1, 0),
            ('m4', 0.0, 0, 1), ('m4', 0.82, 0, 0),
            ('m5', 2.0, 1, 1), ('m5', 1.0, 0, 0),
            ('m6', 0.0, 0, 1)]
    df = pd.DataFrame(rows, columns=['mid', 'oof', 'truth', 'lead'])
    df['truth'], df['lead'] = df.truth.astype(bool), df.lead.astype(bool)
    t = cut_table(df, df.oof.to_numpy(), 'lead').set_index('margin')
    assert t.loc[0.0, ['fires', 'right', 'flips']].tolist() == [4, 1, 1] and t.loc[0.0, 'precision'] == 0.25
    assert t.loc[0.0, 'coverage'] == 4 / 6 and t.loc[0.0, 'flip_right'] == 0.5 and t.molecules.iloc[0] == 6 and t.right_leaders.iloc[0] == 2
    assert t.loc[0.35, ['fires', 'right', 'flips']].tolist() == [3, 1, 0] and t.loc[0.8, 'fires'] == 2 and t.loc[0.8, 'precision'] == 0.5
    assert t.loc[0.85, ['fires', 'right']].tolist() == [1, 1] and t.loc[1.0, 'fires'] == 1 and t.loc[1.05, 'fires'] == 0
    assert np.isnan(t.loc[1.05, 'precision']) and list(t.index[:3]) == [0.0, 0.05, 0.1]
    c = cuts(t.reset_index(), min_fires=1)
    assert c['90'] == c['95'] == 0.85 and c['coverage'] == {'90': 1 / 6, '95': 1 / 6} and c['flip_right'] == {'90': 0.0, '95': 0.0}
    assert c['fires'] == {'90': 1, '95': 1} and c['precision'] == {'90': 1.0, '95': 1.0}
    assert abs(c['wilson95']['90'] - 0.20654931) < 1e-7 and abs(t.loc[0.0, 'wilson95'] - TR.wilson(1, 4)) < 1e-15
    assert abs(TR.wilson(1, 4) - 0.04558726) < 1e-7 and TR.wilson(0, 0) is None and TR.wilson(20, 20) < 1
    never = cuts(t.reset_index().assign(precision=0.5), min_fires=1)
    assert never['90'] is None and never['coverage'] == {'90': None, '95': None} and never['wilson95'] == {'90': None, '95': None}
    assert cuts(t.reset_index())['90'] is None and TR.MIN_FIRES == 20
    many = t.reset_index().assign(fires=lambda x: x.fires * 20)
    assert cuts(many)['90'] == 0.85 and cuts(many)['fires']['90'] == 20


def test_channel_matches_rj_fpnet_select():
    spec = importlib.util.spec_from_file_location('rj_fpnet_run', RJ_FPNET)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    rng = np.random.default_rng(3)
    for _ in range(30):
        n = int(rng.integers(1, 40))
        fp, doc = np.round(rng.normal(size=n), 1), np.round(np.abs(rng.normal(size=n)), 1)
        fp[rng.random(n) < 0.15] = np.nan
        ch = channel(fp, doc)
        for i in range(n):
            want = job.select(fp, doc, i, 5)[1]
            got = 1 + (ch > ch[i]).sum() if np.isfinite(fp[i]) else np.nan
            assert (np.isnan(want) and np.isnan(got)) or want == got, (fp, doc, i, want, got)
        if np.isfinite(fp).any():
            assert job.select(fp, doc, int(np.argmax(ch)), 5)[1] == 1.0


def test_mass_rule():
    lib = ['enveda-180'] * 4 + ['riken', 'mona', 'enveda-np-examples']
    keep = mass_rule(lib, [3.0, -2.0, 0.1, 5.0, 0.2, -0.6, 4.0])
    assert keep['drop'] is False and keep['other']['within_0.5ppm'] == 1 / 3 and keep['enveda-180']['within_0.5ppm'] == 0.25
    assert keep['enveda-180']['median_abs_ppm'] == 2.5 and keep['other']['molecules'] == 3
    drop = mass_rule(lib, [3.0, -2.0, 0.1, 5.0, 0.2, -0.4, 4.0])
    assert drop['drop'] is True


def test_check_campaigns():
    up = {n: dict(campaign='c1', final=True) for n in ('fpnet', 'ice', 'gl', 'cssm')}
    one = {n: 'c1' for n in ('fpnet', 'ice', 'gl', 'cssm')}
    assert check_campaigns(up) == one and check_campaigns(up, 'c1') == one and check_campaigns(up, one) == one
    slot2 = dict(up, ice=dict(campaign='c2', final=True))
    per = dict(fpnet='c1', ice='c2', gl='c1', cssm='c1')
    assert TR.parse_campaign('c1') == one and TR.parse_campaign('fpnet=c1,ice=c2,gl=c1,cssm=c1') == per and TR.parse_campaign(None) is None
    assert check_campaigns(slot2, TR.parse_campaign('fpnet=c1,ice=c2,gl=c1,cssm=c1')) == per
    assert TR.campaign_label(one) == 'c1' and TR.campaign_label(per) == 'fpnet=c1,ice=c2,gl=c1,cssm=c1'
    for bad in ('fpnet=c1,ice=c2', 'fpnet=c1,ice=c2,gl=c1,cssm=c1,trainset=c1', 'fpnet=c1,ice=,gl=c1,cssm=c1', 'fpnet=c1,ice=c2,gl=c1,cssm=c1,ice=c1',
                '', 'c1,c2'):
        try:
            TR.parse_campaign(bad)
        except ValueError:
            continue
        raise AssertionError(f'--campaign {bad!r} accepted')
    for bad, want in ((dict(up, gl=dict(campaign='c0', final=True)), None), ({k: v for k, v in up.items() if k != 'ice'}, None),
                      (dict(up, ice=dict(final=True)), None), (up, 'c2'), (slot2, None), (slot2, 'c1'), (up, per),
                      (slot2, dict(per, ice='c3'))):
        try:
            check_campaigns(bad, want)
        except Refused:
            continue
        raise AssertionError(f'{bad} {want} accepted')


def test_campaign_part_without_equals_gets_the_module_message():
    for bad in ('fpnet=a,ice,gl=b,cssm=c', 'fpnet=a,ice=b,gl=b,cssm'):
        try:
            TR.parse_campaign(bad)
            raise AssertionError(f'{bad} accepted')
        except ValueError as e:
            assert str(e).startswith(f'--campaign {bad!r}: name each of fpnet, ice, gl, cssm once'), str(e)


def test_rdkit_wheel_found_or_refused():
    tag = 'cp%d%d-' % sys.version_info[:2]
    with tempfile.TemporaryDirectory() as root:
        try:
            TR.rdkit_wheel(root)
            raise AssertionError('no wheel accepted')
        except Refused as e:
            assert 'rdkit' in str(e) and tag[:-1] in str(e)
        os.makedirs(os.path.join(root, 'w', 'x'))
        for name in ('rdkit-2026.3.3-cp27-cp27-manylinux.whl', f'rdkit-2026.3.3-{tag}{tag[:-1]}-manylinux.whl'):
            open(os.path.join(root, 'w', 'x', name), 'w').close()
        assert TR.rdkit_wheel(root) == os.path.join(root, 'w', 'x', f'rdkit-2026.3.3-{tag}{tag[:-1]}-manylinux.whl')


SLUGS = dict(trainset='your-username/casmi26-rejudge-trainset-dress', fpnet='your-username/casmi26-rejudge-fpnet',
             ice='your-username/casmi26-rejudge-ice', gl='your-username/casmi26-rejudge-gl', cssm='your-username/casmi26-rejudge-cssm')
SLUGS_S2 = dict(trainset='your-username/casmi26-rejudge-trainset-s2', fpnet='your-username/casmi26-rejudge-fpnet-s2',
                ice='your-username/casmi26-rejudge-ice-s2', gl='your-username/casmi26-rejudge-gl-s2', cssm='your-username/casmi26-rejudge-cssm-s2')
SPEC = dict(mz=[41.0, 43.0, 61.07], it=[1.0, 0.5, 0.2], adduct='[M+H]+', ce=[20.0])
CANDS = ['CCCO', 'CC(C)O', 'CCOC', 'CCCC']


def generated(n, seed=0, prefix='t_', key_prefix='G', offset=0):
    """n more molecules over CANDS, truth one of the three C3H8O isomers, scaffold fold i % 5, both halves; the truth leads the
    FPNet score in half of them and has the highest cssm in most."""
    rng = np.random.default_rng(seed)
    mols, fp, kept, rank, cssm = [], {}, {}, {}, {}
    for idx in range(n):
        i = idx + offset
        mid, t = f'{prefix}{key_prefix}{i:013d}', i % 3
        mols.append(dict(mid=mid, key14=f'{key_prefix}{i:013d}', smiles=CANDS[t], formula='C3H8O', mass=60.057515, lib=('enveda-180', 'riken')[i % 2],
                         fold_scaffold=i % 5, fold_identity=(i + 1) % 5, spectra=[dict(SPEC, prec=61.0649 + 0.0001 * (i % 3))]))
        f = np.round(rng.normal(size=4), 3)
        if i % 2:
            f[t] = f.max() + 1.0
        fp[mid] = f.tolist()
        rank[mid] = float(1 + (f > f[t]).sum())
        keep = set(np.argsort(-f, kind='stable')[:2].tolist()) | {t}
        kept[mid] = [CANDS[j] for j in range(4) if j in keep]
        cssm[mid] = {s: 0.75 if s == CANDS[t] and rng.random() < 0.8 else 0.25 * int(rng.integers(3)) for s in kept[mid]}
    return mols, fp, kept, rank, cssm


def toy_inputs(root, extra=0, slugs=None, prefix='t_', tag='', key_prefix='G', campaign='camp1', seed=0, offset=0):
    """Three molecules, n_keep 2: mA (truth CCCO leads), mB (truth CC(C)O at channel rank 4, forced), mC (no spectra); then
    `extra` generated ones."""
    slugs = slugs or SLUGS
    a_id, b_id, c_id = f'{prefix}{tag}AAAAAAAAAAAAAA'[:16], f'{prefix}{tag}BBBBBBBBBBBBBB'[:16], f'{prefix}{tag}CCCCCCCCCCCCCC'[:16]
    a_key, b_key, c_key = f'{tag}AAAAAAAAAAAAAA'[:14], f'{tag}BBBBBBBBBBBBBB'[:14], f'{tag}CCCCCCCCCCCCCC'[:14]
    mols = [dict(mid=a_id, key14=a_key, smiles='CCCO', formula='C3H8O', mass=60.057515, lib='enveda-180',
                 fold_scaffold=0, fold_identity=2, spectra=[dict(SPEC, prec=61.0648), dict(SPEC, prec=61.0650), dict(SPEC, prec=61.0660)]),
            dict(mid=b_id, key14=b_key, smiles='CC(C)O', formula='C3H8O', mass=60.057515, lib='riken',
                 fold_scaffold=1, fold_identity=3, spectra=[dict(SPEC, prec=61.06479)]),
            dict(mid=c_id, key14=c_key, smiles='CCOC', formula='C3H8O', mass=60.057515, lib='mona',
                 fold_scaffold=2, fold_identity=0, spectra=[])]
    fp = {a_id: [5.0, 1.0, 2.0, 0.123456789], b_id: [3.0, -1.0, 2.0, 1.0], c_id: [None] * 4}
    kept = {a_id: ['CCCO', 'CCOC'], b_id: ['CCCO', 'CC(C)O', 'CCOC'], c_id: ['CCCO', 'CC(C)O', 'CCOC']}
    rank = {a_id: 1.0, b_id: 4.0, c_id: None}
    cssm = {m['mid']: {s: 0.25 * j if m['spectra'] else None for j, s in enumerate(kept[m['mid']])} for m in mols}
    g = generated(extra, seed=seed, prefix=prefix, key_prefix=key_prefix, offset=offset)
    mols += g[0]
    for have, more in zip((fp, kept, rank, cssm), g[1:]):
        have.update(more)
    truth = {m['mid']: m['smiles'] for m in mols}
    d = {k: os.path.join(root, v.split('/')[1]) for k, v in slugs.items()}
    for p in d.values():
        os.makedirs(p)

    def dump(path, obj):
        with open(path, 'w') as f:
            json.dump(obj, f)
    dump(os.path.join(d['trainset'], 'molecules.json'), mols)
    pd.DataFrame([dict(mid=m['mid'], pid=i, smiles=s, key14=f'K{i:013d}', formula='C3H8O', mass=60.057515, src=0 if s == truth[m['mid']] else 1,
                       doc=0.0) for m in mols for i, s in enumerate(CANDS)]).to_csv(os.path.join(d['trainset'], 'cands.csv'), index=False)
    items = [dict(mid=m['mid'], cands=kept[m['mid']], spectra=[dict(s, mode='positive', instrument=None, ce_ev=s['ce'], ce_orig='20',
                                                                     ce_units='eV') for s in m['spectra']]) for m in mols]
    dump(os.path.join(d['fpnet'], 'items.json'), items)
    pd.DataFrame([dict(mid=m['mid'], smiles=s, fpnet=v) for m in mols for s, v in zip(CANDS, fp[m['mid']])]).to_csv(
        os.path.join(d['fpnet'], 'fpnet.csv'), index=False, float_format='%.9g')
    pd.DataFrame([dict(mid=m['mid'], fold_identity=m['fold_identity'], model='', spectra=len(m['spectra']), cands=4, scored=4, kept=len(kept[m['mid']]),
                       truth_rank=rank[m['mid']]) for m in mols]).to_csv(os.path.join(d['fpnet'], 'molecules.csv'), index=False)
    dump(os.path.join(d['fpnet'], 'RESULT.json'), {'pass': True, 'molecules': len(mols), 'n_keep': 2})
    sha = hashlib.sha256(open(os.path.join(d['fpnet'], 'items.json'), 'rb').read()).hexdigest()
    pd.DataFrame([dict(mid=m['mid'], smiles=s, cssm=cssm[m['mid']][s]) for m in mols for s in kept[m['mid']]]).to_csv(
        os.path.join(d['cssm'], 'cssm.csv'), index=False, float_format='%.9g')
    pd.DataFrame([dict(mid=m['mid'], fold_scaffold=m['fold_scaffold'], model='', model_fold=m['fold_scaffold'], spectra=len(m['spectra']),
                       cands=len(kept[m['mid']]), scored=len(kept[m['mid']])) for m in mols]).to_csv(os.path.join(d['cssm'], 'molecules.csv'), index=False)
    dump(os.path.join(d['cssm'], 'RESULT.json'), {'pass': True, 'molecules': len(mols), 'items_sha256': sha})
    for sim in ('ice', 'gl'):
        dump(os.path.join(d[sim], f'{sim}.json'), {m['mid']: {s: (0.5 - 0.1 * j if m['spectra'] else None) for j, s in enumerate(kept[m['mid']])}
                                                   for m in mols})
        dump(os.path.join(d[sim], 'RESULT.json'), {'pass': True, 'molecules': len(mols)})
    for k in ('fpnet', 'ice', 'gl', 'cssm'):
        dump(os.path.join(d[k], '_upload.json'), dict(id=k, job='rj-' + k, final=True, time_ist='2026-11-25 22:00:00', campaign=campaign,
                                                      files=[], rc=0, state='ended'))
    return d


def test_table_keeps_the_kept_set_and_drops_forced_truths():
    with tempfile.TemporaryDirectory() as root:
        toy_inputs(root)
        dirs = locate(root, SLUGS)
        assert dirs['fpnet'] == os.path.join(root, 'casmi26-rejudge-fpnet')
        df, info = table(load(dirs))
        a, b = df[df.mid == 't_AAAAAAAAAAAAAA'], df[df.mid == 't_BBBBBBBBBBBBBB']
        assert set(df.mid) == {'t_AAAAAAAAAAAAAA', 't_BBBBBBBBBBBBBB'} and list(df.columns[2:2 + len(FEATURES)]) == FEATURES
        assert a.smiles.tolist() == ['CCCO', 'CCOC'] and a.truth.tolist() == [True, False] and a.proxy_leader.tolist() == [True, False]
        assert b.smiles.tolist() == ['CCCO', 'CCOC'] and not b.truth.any() and b.proxy_leader.tolist() == [True, False]
        assert a.train.all() and not b.train.any() and a.fold_scaffold.tolist() == [0, 0] and b.lib.tolist() == ['riken'] * 2
        target = 61.0650 - 1.007276
        assert abs(a.mass_ppm.iloc[0] - 1e6 * (60.0575148761 - target) / target) < 1e-4
        assert a.fpnet.tolist() == [5.0, 2.0] and a.cssm.tolist() == [0.0, 0.25] and b.ice.tolist() == [0.5, 0.3]
        assert info['molecules'] == 3 and info['no_spectra'] == 1 and info['forced'] == 1 and info['trainable'] == 1
        assert info['rank_mismatch'] == 0 and info['n_keep'] == 2 and info['campaign'] == 'camp1'
        assert info['truth_ppm'] == {'t_AAAAAAAAAAAAAA': 1e6 * (60.057515 - target) / target,
                                     't_BBBBBBBBBBBBBB': 1e6 * (60.057515 - (61.06479 - 1.007276)) / (61.06479 - 1.007276)}


def test_load_refuses_inconsistent_inputs():
    def edit(d, name, fn):
        p = os.path.join(d, name)
        obj = json.load(open(p))
        fn(obj)
        json.dump(obj, open(p, 'w'))
    def edit_csv(d, name, fn):
        p = os.path.join(d, name)
        c = pd.read_csv(p, dtype={'mid': str})
        fn(c)
        c.to_csv(p, index=False)
    cases = [('cssm', '_upload.json', lambda u: u.update(campaign='camp0')),
             ('cssm', 'RESULT.json', lambda r: r.update(items_sha256='0' * 64)),
             ('ice', 'ice.json', lambda j: j['t_AAAAAAAAAAAAAA'].update({'CCCC': 0.2})),
             ('gl', 'gl.json', lambda j: j.update(t_ZZZZZZZZZZZZZZ={'C': 0.1})),
             ('trainset', 'molecules.json', lambda m: m.pop(0)),
             ('trainset', 'molecules.json', lambda m: m[1]['spectra'][0].update(prec=61.2)),
             ('trainset', 'molecules.json', lambda m: m[0].update(fold_identity=4)),
             ('trainset', 'molecules.json', lambda m: m[2].update(fold_scaffold=4))]
    csv_cases = [('fpnet', 'molecules.csv', lambda c: c.__setitem__('fold_identity', c.fold_identity.where(c.index != 1, 0))),
                 ('fpnet', 'molecules.csv', lambda c: c.drop(index=0, inplace=True)),
                 ('cssm', 'molecules.csv', lambda c: c.__setitem__('fold_scaffold', c.fold_scaffold.where(c.index != 0, 3)))]
    for k, name, fn in cases + csv_cases:
        with tempfile.TemporaryDirectory() as root:
            d = toy_inputs(root)
            (edit_csv if name.endswith('.csv') else edit)(d[k], name, fn)
            try:
                load(locate(root, SLUGS))
            except Refused:
                continue
            raise AssertionError(f'{k}/{name} edit accepted')
    with tempfile.TemporaryDirectory() as root:
        toy_inputs(root)
        assert load(locate(root, SLUGS), 'camp1')['campaign'] == 'camp1'
        for spec in ('camp2', 'fpnet=camp1,ice=camp2,gl=camp1,cssm=camp1'):
            try:
                load(locate(root, SLUGS), spec)
                raise AssertionError(f'campaign {spec} accepted')
            except Refused:
                pass
        for k in ('fpnet', 'trainset'):
            try:
                locate(root, dict(SLUGS, **{k: SLUGS[k] + '/2'}))
                raise AssertionError(f'{k} version suffix accepted')
            except Refused as e:
                assert 'version' in str(e)
        try:
            locate(root, dict(SLUGS, ice='casmi26-rejudge-ice'))
            raise AssertionError('slug without owner accepted')
        except Refused:
            pass
    with tempfile.TemporaryDirectory() as root:
        d = toy_inputs(root)
        os.makedirs(os.path.join(root, 'nested', 'casmi26-rejudge-ice'))
        json.dump({}, open(os.path.join(root, 'nested', 'casmi26-rejudge-ice', 'ice.json'), 'w'))
        try:
            locate(root, SLUGS)
        except Refused:
            return
        raise AssertionError('two ice inputs accepted')


def test_load_accepts_a_slot2_input_named_per_input():
    with tempfile.TemporaryDirectory() as root:
        d = toy_inputs(root)
        u = json.load(open(os.path.join(d['ice'], '_upload.json')))
        json.dump(dict(u, campaign='camp2'), open(os.path.join(d['ice'], '_upload.json'), 'w'))
        inp = load(locate(root, SLUGS), 'fpnet=camp1,ice=camp2,gl=camp1,cssm=camp1')
        assert inp['campaigns'] == dict(fpnet='camp1', ice='camp2', gl='camp1', cssm='camp1')
        assert inp['campaign'] == 'fpnet=camp1,ice=camp2,gl=camp1,cssm=camp1'
        for spec in (None, 'camp1', 'camp2', 'fpnet=camp1,ice=camp1,gl=camp1,cssm=camp1'):
            try:
                load(locate(root, SLUGS), spec)
                raise AssertionError(f'campaign {spec} accepted')
            except Refused:
                pass


def test_load_accepts_a_partial_rj_cssm():
    """rj-cssm stopped at its deadline: a molecule of items.json absent from its molecules.csv and cssm.csv gets NaN cssm."""
    with tempfile.TemporaryDirectory() as root:
        d = toy_inputs(root)
        for name in ('molecules.csv', 'cssm.csv'):
            p = os.path.join(d['cssm'], name)
            c = pd.read_csv(p, dtype={'mid': str})
            c[c.mid != 't_AAAAAAAAAAAAAA'].to_csv(p, index=False)
        df, info = table(load(locate(root, SLUGS)))
        a = df[df.mid == 't_AAAAAAAAAAAAAA']
        assert len(a) == 2 and a.cssm.isna().all() and a.fpnet.notna().all() and info['trainable'] == 1
        assert df[df.mid == 't_BBBBBBBBBBBBBB'].cssm.notna().all()


def test_main_lets_real_errors_through_and_refuses_a_bad_campaign():
    with tempfile.TemporaryDirectory() as root:
        toy_inputs(os.path.join(root, 'in'))
        out = os.path.join(root, 'out')
        args = ['--inputs', os.path.join(root, 'in'), '--out', out] + [x for k, v in SLUGS.items() for x in ('--' + k, v)]
        assert TR.main(args + ['--campaign', 'fpnet=camp1,ice']) == 1 and not os.path.exists(out)
        real = TR.load

        def broken(*a, **k):
            raise ValueError('a bug, not a refusal')
        TR.load = broken
        try:
            TR.main(args + ['--campaign', 'camp1'])
            raise AssertionError('ValueError swallowed')
        except ValueError as e:
            assert str(e) == 'a bug, not a refusal'
        finally:
            TR.load = real


OUTPUTS = {'README.md', '_source.json', 'cuts.json', 'dataset-metadata.json', 'oof_scores.csv', 'oof_table.csv', 'selftest.json', 'summary.json'} | \
          {f'model_{v}{f}.txt' for v in ('full', 'nosim') for f in ['', '_f0', '_f1', '_f2', '_f3', '_f4']}


def test_main_writes_what_task8_reads():
    with tempfile.TemporaryDirectory() as root:
        toy_inputs(os.path.join(root, 'in'), extra=40)
        out = os.path.join(root, 'out')
        args = ['--inputs', os.path.join(root, 'in'), '--out', out, '--kernel', 'k', '--dress'] + [x for k, v in SLUGS.items() for x in ('--' + k, v)]
        assert TR.main(args + ['--campaign', 'camp2']) == 1 and not os.path.exists(out)
        assert TR.main(args + ['--campaign', 'camp1']) == 0
        assert set(os.listdir(out)) == OUTPUTS
        c = json.load(open(os.path.join(out, 'cuts.json')))
        assert set(c) == {'full', 'nosim'}
        for v, x in c.items():
            assert set(x) == {'90', '95', 'coverage', 'flip_right', 'precision', 'fires', 'wilson95', 'features', 'scale', 'folds', 'min_fires'}
            assert x['scale'] == 'oof' and x['folds'] == [0, 1, 2, 3, 4] and x['min_fires'] == 20 and set(x['wilson95']) == {'90', '95'}
            assert x['features'] == ([f for f in FEATURES] if v == 'full' else [f for f in FEATURES if f not in SIM_FEATURES])
        s = json.load(open(os.path.join(out, 'selftest.json')))
        assert set(s) == {'rule', 'features', 'molecules'} and len(s['molecules']) == 3
        assert {m['lib'] == 'enveda-180' for m in s['molecules']} == {True, False}
        for m in s['molecules']:
            assert set(m) == {'mid', 'key14', 'lib', 'truth', 'fold_scaffold', 'fold_identity', 'target_mass', 'spectra', 'item_spectra', 'smiles',
                              'raw', 'pred', 'pred_fold_mean'}
            n = len(m['smiles'])
            assert set(m['raw']) == set(RAW) and all(len(v) == n for v in m['raw'].values()) and m['truth'] in m['smiles']
            assert set(m['pred']) == set(m['pred_fold_mean']) == {'full', 'nosim'} and all(len(v) == n for v in m['pred_fold_mean'].values())
        src = json.load(open(os.path.join(out, '_source.json')))
        assert src['dress'] is True and src['campaigns'] == {k: 'camp1' for k in ('fpnet', 'ice', 'gl', 'cssm')} and src['campaign'] == 'camp1'
        assert src['campaign_expected'] == 'camp1' and all(src['inputs'][k]['upload']['campaign'] == 'camp1' for k in ('fpnet', 'ice', 'gl', 'cssm'))
        t = pd.read_csv(os.path.join(out, 'oof_table.csv'))
        assert set(t.variant) == {'full', 'nosim'} and 'wilson95' in t


def _multiset_args(root, out, sets, campaigns=None, extra_flags=()):
    args = ['--inputs', root, '--out', out, *extra_flags]
    for slugs in sets:
        for k, v in slugs.items():
            args += ['--' + k, v]
    for c in (campaigns or ()):
        args += ['--campaign', c]
    return args


def test_multiset_main_combines_disjoint_sets_and_records_sources():
    with tempfile.TemporaryDirectory() as root:
        inp_dir = os.path.join(root, 'in')
        toy_inputs(inp_dir, extra=25, slugs=SLUGS, prefix='s1_', tag='1', key_prefix='A', campaign='camp1', seed=1)
        d2 = toy_inputs(inp_dir, extra=25, slugs=SLUGS_S2, prefix='s2_', tag='2', key_prefix='B', campaign='camp2', seed=2)
        u_ice = json.load(open(os.path.join(d2['ice'], '_upload.json')))
        json.dump(dict(u_ice, campaign='camp2b'), open(os.path.join(d2['ice'], '_upload.json'), 'w'))
        out = os.path.join(root, 'out')
        s2_camp = 'fpnet=camp2,ice=camp2b,gl=camp2,cssm=camp2'
        args = _multiset_args(inp_dir, out, (SLUGS, SLUGS_S2), ('camp1', s2_camp), ('--kernel', 'k', '--dress'))
        assert TR.main(args) == 0
        assert set(os.listdir(out)) == OUTPUTS
        summ = json.load(open(os.path.join(out, 'summary.json')))
        assert summ['table']['molecules'] == 56 and summ['table']['no_spectra'] == 2 and summ['table']['forced'] >= 2
        assert summ['table']['forced'] + summ['table']['trainable'] == 54
        oof = pd.read_csv(os.path.join(out, 'oof_scores.csv'))
        assert oof.mid.nunique() == 54 and oof.loc[oof.train, 'mid'].nunique() == summ['table']['trainable']
        assert any(m.startswith('s1_') for m in oof.mid) and any(m.startswith('s2_') for m in oof.mid)
        tbl = pd.read_csv(os.path.join(out, 'oof_table.csv'))
        assert (tbl.molecules == 54).all()
        c = json.load(open(os.path.join(out, 'cuts.json')))
        assert set(c) == {'full', 'nosim'}
        s = json.load(open(os.path.join(out, 'selftest.json')))
        assert len(s['molecules']) == 3
        src = json.load(open(os.path.join(out, '_source.json')))
        assert set(src) >= {'dress', 'campaign', 'campaigns', 'campaign_expected', 'model', 'kernel', 'written_utc', 'code', 'inputs', 'sets'}
        assert len(src['sets']) == 2
        assert src['sets'][0]['campaign'] == 'camp1' and src['sets'][0]['campaigns'] == {k: 'camp1' for k in TR.JOBS}
        assert src['sets'][1]['campaign'] == s2_camp
        assert src['sets'][1]['campaigns'] == dict(fpnet='camp2', ice='camp2b', gl='camp2', cssm='camp2')
        assert src['sets'][0]['inputs']['fpnet']['requested'] == SLUGS['fpnet']
        assert src['sets'][1]['inputs']['fpnet']['requested'] == SLUGS_S2['fpnet']


def test_multiset_main_without_campaign_checks_each_set_internally():
    with tempfile.TemporaryDirectory() as root:
        inp_dir = os.path.join(root, 'in')
        toy_inputs(inp_dir, extra=10, slugs=SLUGS, prefix='s1_', tag='1', key_prefix='A', campaign='camp1', seed=3)
        d2 = toy_inputs(inp_dir, extra=10, slugs=SLUGS_S2, prefix='s2_', tag='2', key_prefix='B', campaign='camp2', seed=4)
        out = os.path.join(root, 'out')
        assert TR.main(_multiset_args(inp_dir, out, (SLUGS, SLUGS_S2))) == 0
        src = json.load(open(os.path.join(out, '_source.json')))
        assert len(src['sets']) == 2 and src['sets'][0]['campaign'] == 'camp1' and src['sets'][1]['campaign'] == 'camp2'
        u = json.load(open(os.path.join(d2['gl'], '_upload.json')))
        json.dump(dict(u, campaign='camp_mix'), open(os.path.join(d2['gl'], '_upload.json'), 'w'))
        out_bad = os.path.join(root, 'out_bad')
        assert TR.main(_multiset_args(inp_dir, out_bad, (SLUGS, SLUGS_S2))) == 1 and not os.path.exists(out_bad)


def test_multiset_refuses_overlapping_mid_or_key14():
    for mode in ('same_mid', 'same_key14'):
        with tempfile.TemporaryDirectory() as root:
            inp_dir = os.path.join(root, 'in')
            toy_inputs(inp_dir, extra=10, slugs=SLUGS, prefix='s1_', tag='1', key_prefix='A', campaign='camp1', seed=5)
            d2 = toy_inputs(inp_dir, extra=10, slugs=SLUGS_S2, prefix='s2_', tag='2', key_prefix='B', campaign='camp2', seed=6)
            p_mol = os.path.join(d2['trainset'], 'molecules.json')
            mols2 = json.load(open(p_mol))
            if mode == 'same_mid':
                old_mid = mols2[0]['mid']
                new_mid = 's1_1AAAAAAAAAAAA'
                mols2[0]['mid'] = new_mid
                json.dump(mols2, open(p_mol, 'w'))
                cands = pd.read_csv(os.path.join(d2['trainset'], 'cands.csv'), dtype={'mid': str})
                cands['mid'] = cands['mid'].replace({old_mid: new_mid})
                cands.to_csv(os.path.join(d2['trainset'], 'cands.csv'), index=False)
                items = json.load(open(os.path.join(d2['fpnet'], 'items.json')))
                items[0]['mid'] = new_mid
                json.dump(items, open(os.path.join(d2['fpnet'], 'items.json'), 'w'))
                sha = hashlib.sha256(open(os.path.join(d2['fpnet'], 'items.json'), 'rb').read()).hexdigest()
                res_c = json.load(open(os.path.join(d2['cssm'], 'RESULT.json')))
                res_c['items_sha256'] = sha
                json.dump(res_c, open(os.path.join(d2['cssm'], 'RESULT.json'), 'w'))
                for job, fname in (('fpnet', 'fpnet.csv'), ('fpnet', 'molecules.csv'), ('cssm', 'cssm.csv'), ('cssm', 'molecules.csv')):
                    fp_p = os.path.join(d2[job], fname)
                    df_j = pd.read_csv(fp_p, dtype={'mid': str})
                    df_j['mid'] = df_j['mid'].replace({old_mid: new_mid})
                    df_j.to_csv(fp_p, index=False)
                for sim in ('ice', 'gl'):
                    sj = json.load(open(os.path.join(d2[sim], f'{sim}.json')))
                    sj[new_mid] = sj.pop(old_mid)
                    json.dump(sj, open(os.path.join(d2[sim], f'{sim}.json'), 'w'))
            else:
                mols2[0]['key14'] = '1AAAAAAAAAAAAA'
                json.dump(mols2, open(p_mol, 'w'))
            out = os.path.join(root, 'out')
            assert TR.main(_multiset_args(inp_dir, out, (SLUGS, SLUGS_S2), ('camp1', 'camp2'))) == 1
            assert not os.path.exists(out)


def test_multiset_refuses_mismatched_campaign_and_flag_counts():
    with tempfile.TemporaryDirectory() as root:
        inp_dir = os.path.join(root, 'in')
        toy_inputs(inp_dir, extra=10, slugs=SLUGS, prefix='s1_', tag='1', key_prefix='A', campaign='camp1', seed=7)
        toy_inputs(inp_dir, extra=10, slugs=SLUGS_S2, prefix='s2_', tag='2', key_prefix='B', campaign='camp2', seed=8)
        out = os.path.join(root, 'out')
        assert TR.main(_multiset_args(inp_dir, out, (SLUGS, SLUGS_S2), ('camp1', 'camp_wrong'))) == 1 and not os.path.exists(out)
        assert TR.main(_multiset_args(inp_dir, out, (SLUGS, SLUGS_S2), ('camp1',))) == 1 and not os.path.exists(out)
        assert TR.main(_multiset_args(inp_dir, out, (SLUGS,), ('camp1', 'camp2'))) == 1 and not os.path.exists(out)
        bad_flags = ['--inputs', inp_dir, '--out', out, '--trainset', SLUGS['trainset'], '--trainset', SLUGS_S2['trainset'],
                     '--fpnet', SLUGS['fpnet'], '--ice', SLUGS['ice'], '--gl', SLUGS['gl'], '--cssm', SLUGS['cssm'],
                     '--campaign', 'camp1', '--campaign', 'camp2']
        assert TR.main(bad_flags) == 1 and not os.path.exists(out)


def test_build_train_kernel_single_and_multiset():
    with tempfile.TemporaryDirectory() as tmp:
        # Single-set backwards compatibility
        BTK.main(['--campaign', 'camp1', '--kernel', 'casmi26-rejudge-train-test1'], kernels_dir=tmp)
        k1 = os.path.join(tmp, 'nb_rejudge_train_test1')
        m1 = json.load(open(os.path.join(k1, 'kernel-metadata.json')))
        assert m1['dataset_sources'] == [
            'your-username/casmi26-rejudge-trainset', 'your-username/casmi26-rejudge-fpnet',
            'your-username/casmi26-rejudge-ice', 'your-username/casmi26-rejudge-gl',
            'your-username/casmi26-rejudge-cssm', BTK.WHEEL,
        ]
        # --s2-campaign convenience flag with per-upload campaign string
        s2_c = 'fpnet=camp2,ice=camp2b,gl=camp2,cssm=camp2'
        BTK.main(['--campaign', 'camp1', '--s2-campaign', s2_c, '--kernel', 'casmi26-rejudge-train-test2', '--dress'], kernels_dir=tmp)
        k2 = os.path.join(tmp, 'nb_rejudge_train_test2')
        m2 = json.load(open(os.path.join(k2, 'kernel-metadata.json')))
        expected_s2_sources = [f'your-username/casmi26-rejudge-{x}' for x in BTK.NAMES] + \
                              [f'your-username/casmi26-rejudge-{x}-s2' for x in BTK.NAMES] + [BTK.WHEEL]
        assert m2['dataset_sources'] == expected_s2_sources
        py2 = open(os.path.join(k2, 'casmi26-rejudge-train-test2.py')).read()
        assert "'--campaign', 'camp1'" in py2 and f"'--campaign', '{s2_c}'" in py2 and "'--dress'" in py2
        # Deduplication + explicit multi-set flags
        BTK.main(['--trainset', 'o/t1', '--fpnet', 'o/f1', '--ice', 'o/i1', '--gl', 'o/g1', '--cssm', 'o/c1', '--campaign', 'c1',
                  '--trainset', 'o/t2', '--fpnet', 'o/f1', '--ice', 'o/i2', '--gl', 'o/g2', '--cssm', 'o/c2', '--campaign', 'c2',
                  '--kernel', 'casmi26-rejudge-train-test3'], kernels_dir=tmp)
        k3 = os.path.join(tmp, 'nb_rejudge_train_test3')
        m3 = json.load(open(os.path.join(k3, 'kernel-metadata.json')))
        assert len(m3['dataset_sources']) == len(set(m3['dataset_sources'])) and 'o/f1' in m3['dataset_sources'] and BTK.WHEEL in m3['dataset_sources']
        # Validation errors before writing
        for bad_argv in (
            ['--campaign', 'camp1', '--s2-campaign', 'bad_camp=1=2'],
            ['--campaign', 'camp1', '--trainset', 'o/t1/1'],
            ['--trainset', 'o/t1', '--trainset', 'o/t2', '--fpnet', 'o/f1', '--ice', 'o/i1', '--gl', 'o/g1', '--cssm', 'o/c1',
             '--campaign', 'c1', '--campaign', 'c2'],
            ['--campaign', 'camp1', '--campaign', 'camp2'],
        ):
            try:
                BTK.main(bad_argv + ['--kernel', 'casmi26-rejudge-train-bad'], kernels_dir=tmp)
                raise AssertionError(f'{bad_argv} accepted')
            except SystemExit:
                pass
        assert not os.path.exists(os.path.join(tmp, 'nb_rejudge_train_bad'))


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
    print(f'{len(tests)} passed')
