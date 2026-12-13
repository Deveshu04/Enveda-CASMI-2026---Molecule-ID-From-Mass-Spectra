"""Provenance: original.

Tests of src/casmi_research/rejudge/rejudge_features.py on toy data: python tests/rejudge/test_features.py"""
import ast, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, 'src', 'casmi_research')
REJUDGE = os.path.join(PKG, 'rejudge')
sys.path.insert(0, REJUDGE)
import numpy as np
from rejudge_features import FEATURES, RAW, SIM_FEATURES, assemble, cssm_cosines, fpnet_logits, fpnet_scores

OOF_EVAL = os.path.join(PKG, 'campaigns', 'slots', 'b', 'jobs', 'oof-eval', 'oof_eval.py')
CCO_MASS = 46.041864814


class FakeChem:
    SUM_CCO = 3.0
    FP = {'CCO': np.array([1, 0, 1, 1, 1, 0], np.uint8)}

    def raw_fingerprint(self, s):
        return self.FP.get(s)

    def adduct_index(self, a):
        return {'[M+H]+': 0}.get(a, 7)


class FakeFpnet:
    def prep_peaks(self, mz, it, prec):
        return np.asarray(mz, np.float32), np.asarray(it, np.float32)


class FakeBank:
    """Logits per item (ce, ce_known, n_merged, peaks, prec, adduct_ix, mode), so a test reads back how each item was built."""

    def logits_el(self, items):
        return np.array([[i['ce'], i['ce_known'], i['n_merged'], len(i['mz']), i['prec'], i['adduct_ix'], i['mode']] for i in items],
                        np.float32), None


def fake_merge(pairs):
    mz = np.unique(np.concatenate([np.asarray(m, np.float64) for m, _ in pairs]))
    return mz.astype(np.float32), np.ones(len(mz), np.float32)


def spec(mz, prec=100.0, ce=(20.0,)):
    return dict(mz=[float(x) for x in mz], it=[1.0 / (i + 1) for i in range(len(mz))], prec=prec, adduct='[M+H]+', ce=list(ce))


def oof_eval_functions():
    """`fp_bits` and `tokens`, taken verbatim from oof_eval.py."""
    tree = ast.parse(open(OOF_EVAL, encoding='utf-8').read())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('fp_bits', 'tokens')]
    ns = dict(np=np, FP_BITS=4 * 2048)
    exec(compile(ast.Module(body, []), OOF_EVAL, 'exec'), ns)
    return ns['fp_bits'], ns['tokens']


def test_relative_features_rank_z_gap():
    df = assemble('m', ['CCO', 'CCN', 'CCC'], {'gl': np.array([0.2, 0.5, np.nan])}, 46.04)
    assert df.gl_rank.tolist()[:2] == [2, 1] and np.isnan(df.gl_rank.iloc[2])
    assert abs(df.gl_gap.iloc[1]) < 1e-12 and abs(df.gl_gap.iloc[0] + 0.3) < 1e-12


def test_columns_fixed_order_and_nosim_subset():
    df = assemble('m', ['CCO'], {k: np.array([0.1]) for k in RAW}, 46.04)
    assert list(df.columns[2:]) == FEATURES and set(SIM_FEATURES) < set(FEATURES)
    assert RAW == ['cssm', 'fpnet', 'gl', 'ice'] and SIM_FEATURES == [f + s for f in ('gl', 'ice') for s in ('', '_rank', '_z', '_gap')]


def test_fpnet_scores_dot_and_nan():
    s = fpnet_scores(np.ones(4), ['CCO', 'not_a_smiles'], np.arange(4), FakeChem())
    assert s[0] == FakeChem.SUM_CCO and np.isnan(s[1])


def test_assemble_nan_unparsable_missing_raw_and_empty():
    df = assemble('m', ['CCO', 'not_a_smiles', 'CCN', 'Nc1cc(Br)c(I)cc1SCP(=O)(O)O'],
                  {'cssm': np.array([0.3, 0.1, 0.3, np.inf]), 'fpnet': [1.0, None, 3.0, 2.0]}, 46.0419)
    assert list(df.columns) == ['mid', 'smiles'] + FEATURES and df.mid.tolist() == ['m'] * 4 and df.smiles.iloc[1] == 'not_a_smiles'
    assert df.cssm_rank.tolist()[:3] == [1, 3, 1] and np.isnan(df.cssm.iloc[3]) and np.isnan(df.cssm_rank.iloc[3])
    assert df.cssm_z.iloc[0] > 0 > df.cssm_z.iloc[1] and abs(df.cssm_z.iloc[:3].mean()) < 1e-12
    assert df.fpnet_rank.tolist()[::2] == [3, 1] and np.isnan(df.fpnet_gap.iloc[1]) and df.fpnet_gap.iloc[3] == -1.0
    sim = [c for c in FEATURES if c in SIM_FEATURES]
    assert len(sim) == len(SIM_FEATURES) and df[sim].isna().all().all()
    assert df.loc[1, ['mass_ppm', 'heavy', 'n_N', 'n_O', 'n_S', 'n_P', 'n_hal']].isna().all()
    assert abs(df.mass_ppm.iloc[0] - 1e6 * (CCO_MASS - 46.0419) / 46.0419) < 1e-3 and df.heavy.iloc[0] == 3 and df.n_O.iloc[0] == 1
    assert df.loc[3, ['heavy', 'n_N', 'n_O', 'n_S', 'n_P', 'n_hal']].tolist() == [15, 1, 3, 1, 1, 2]
    empty = assemble('m', [], {'gl': np.zeros(0)}, 46.04)
    assert len(empty) == 0 and list(empty.columns) == ['mid', 'smiles'] + FEATURES
    lone = assemble('m', ['CCO'], {'gl': np.array([np.nan]), 'ice': np.array([0.4])}, float('nan'))
    assert lone.gl_rank.isna().all() and lone.gl_z.isna().all() and np.isnan(lone.mass_ppm.iloc[0])
    assert lone.ice_rank.iloc[0] == 1 and lone.ice_z.iloc[0] == 0 and lone.ice_gap.iloc[0] == 0
    for bad in ({'gl': np.zeros(2)}, {'doc': np.zeros(1)}):
        try:
            assemble('m', ['CCO'], bad, 46.04)
        except ValueError:
            continue
        raise AssertionError(f'{bad} accepted')


def test_fpnet_scores_without_logits_or_candidates():
    assert np.isnan(fpnet_scores(None, ['CCO'], np.arange(4), FakeChem())).all()
    assert fpnet_scores(np.ones(4), [], np.arange(4), FakeChem()).shape == (0,)


def test_fpnet_logits_single_and_merged_views():
    assert fpnet_logits(FakeBank(), [], FakeFpnet(), FakeChem(), fake_merge) is None
    spectra = [spec([50, 60], 100.0, (20.0,)), spec([60, 70, 80], 100.002, (20.0, 40.0, 60.0)), spec([90], 100.004, ())]
    z = fpnet_logits(FakeBank(), spectra, FakeFpnet(), FakeChem(), fake_merge)
    single = np.array([[20, 1, 1, 2, 100.0, 0, 1], [40, 1, 3, 3, 100.002, 0, 1], [0, 0, 1, 1, 100.004, 0, 1]]).mean(0)
    merged = np.array([30, 1, 5, 5, 100.002, 0, 1])
    assert z.dtype == np.float32 and z.shape == (7,) and np.allclose(z, 0.5 * (single + merged), rtol=1e-6, atol=1e-4)
    capped = fpnet_logits(FakeBank(), [spec([50], ce=(20.0, 40.0, 60.0))] * 3, FakeFpnet(), FakeChem(), fake_merge)
    assert abs(capped[2] - 0.5 * (3 + 8)) < 1e-6


def test_cssm_cosines_match_oof_eval_and_nan_cases():
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.join(PKG, 'encoders', 'standalone'))
    from common import CSSM
    torch.manual_seed(0)
    net = CSSM(3, dim=8, d=12, mol_hidden=16, layers=1, heads=2).eval()
    idx = {'[M+H]+': 1}
    spectra = [spec([50.0, 60.0, 99.0, 140.0], 100.0), spec([41.0, 60.0], 100.002, (20.0, 40.0, 60.0))]
    smiles = ['CCO', 'not_a_smiles', 'CCN', 'Oc1ccccc1']
    got = cssm_cosines(net, idx, spectra, smiles)
    fp_bits, tokens = oof_eval_functions()
    ok = [0, 2, 3]
    toks = [tokens(s) for s in spectra]
    bits = torch.from_numpy(np.unpackbits(np.frombuffer(b''.join(fp_bits(smiles[i]) for i in ok), np.uint8).reshape(len(ok), -1),
                                          axis=1)[:, :4 * 2048].astype(np.float32))
    with torch.no_grad():
        e = net(torch.from_numpy(np.stack([t[0] for t in toks])), torch.from_numpy(np.stack([t[1] for t in toks])),
                torch.tensor([t[2] for t in toks], dtype=torch.float32), torch.tensor([idx.get(t[3], 0) for t in toks]),
                torch.from_numpy(np.stack([t[4] for t in toks])))[1]
        ref = (net.embed_mol(bits) @ F.normalize(e.mean(0), dim=0)).numpy().astype(np.float64)
    assert got.dtype == np.float64 and got.shape == (4,) and np.isnan(got[1]) and np.abs(got[ok] - ref).max() < 1e-6
    assert np.isnan(cssm_cosines(net, idx, [], smiles)).all() and len(cssm_cosines(net, idx, [], smiles)) == 4
    assert cssm_cosines(net, idx, spectra, []).shape == (0,) and np.isnan(cssm_cosines(net, idx, spectra, ['not_a_smiles'])).all()


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
    print(f'{len(tests)} passed')
