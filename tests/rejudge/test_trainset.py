"""Provenance: original.

Tests of src/casmi_research/rejudge/trainset.py on toy data: python tests/rejudge/test_trainset.py"""
import os, sys, zlib
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src', 'casmi_research', 'rejudge'))
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula
from trainset import PoolIndex, PubChemTier, candidates, canon_smiles, pick_molecules, pool_same_mass, pubchem_isomers, usable

SMILES = dict(k_e1='CCO', k_e2='CCCO', k_e3='CCCCO', k_e4='c1ccccc1O', k_multi_fold='CC(=O)O', k_x1='CCN', k_n1='OC1CCCCC1',
              k_o1='CC(C)O', k_m1='CCOC', k_o2='CCCCCO', k_o3='NCCO', k_o4='OCC(O)CO', k_null=None)
FS = {k: {zlib.crc32(k.encode()) % 5} for k in SMILES if k != 'k_o1'}
FI = {k: {zlib.crc32(k[::-1].encode()) % 5} for k in SMILES}
FI['k_multi_fold'] = {1, 3}


def row(key, lib, adduct='[M+H]+', mode='positive', ce=(20.0,)):
    return dict(inchikey14=key, ingest_lib=lib, normalized_smiles=SMILES.get(key, 'C'), adduct=adduct, ionization_mode=mode,
                collision_energy_ev=None if ce is None else list(ce), precursor_mz=100.0, ms2_mzs=[50.0, 60.0],
                ms2_normalized_intensities=[1.0, 0.5])


def toy_train():
    return pd.DataFrame([row('a', 'enveda-180'), row('a', 'enveda-180', adduct='[M+Na]+'), row('a', 'enveda-180', mode='negative', ce=(40.0,)),
                         row('a', 'enveda-180', ce=(30.0,)), row('a', 'enveda-180', ce=(20.0, 40.0, 60.0))])


def toy_train_many():
    rows = [row('k_e3', 'enveda-180', ce=(20.0 * (1 + i % 3),)) for i in range(8)]
    rows += [row(k, 'enveda-180') for k in ('k_e1', 'k_e2', 'k_e4', 'k_multi_fold', 'k_x1', 'k_null') for _ in range(2)]
    rows += [dict(row('k_e2', 'enveda-180'), normalized_smiles=None) for _ in range(2)]
    rows += [row('k_x1', 'mona', mode='negative'), row('k_e1', 'enveda-180', adduct='[M+Na]+')]
    rows += [row('k_n1', 'enveda-np-examples'), row('k_n1', 'mona'), row('k_n1', 'mona')]
    rows += [row('k_m1', 'enveda-180'), row('k_m1', 'mona'), row('k_m1', 'massbank'), row('k_m1', 'massbank')]
    rows += [row(k, lib) for k, lib in (('k_o1', 'massbank'), ('k_o2', 'riken'), ('k_o3', 'msdial'), ('k_o4', 'mona'))]
    df = pd.DataFrame(rows)
    df.index = np.arange(100, 100 + len(df))
    return df


def key_of(s):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


def toy_mol(smiles='CCCCO', key14='ALIASKEY00000'):
    m = Chem.MolFromSmiles(smiles)
    return dict(mid='t_' + key14, key14=key14, smiles=smiles, formula=CalcMolFormula(m), mass=CalcExactMolWt(m))


def toy_pc(flat=False, mass=None):
    smis = ['OCCCC', 'CC[C@H](C)O', 'CC(C)CO', 'CC(C)(C)O', 'CCOCC', 'C(C)OCC', 'CCCCN', 'CCCOC']
    mass = np.array([74.0726] * 7 + [80.0]) if mass is None else mass
    raw = [s.encode('ascii') for s in smis]
    off = np.concatenate([[0], np.cumsum([len(b) for b in raw])]).astype(np.int64)
    doc = np.ones(len(smis), np.float16) if flat else np.arange(len(smis), dtype=np.float16) + 1
    return PubChemTier(mass, off, np.frombuffer(b''.join(raw), np.uint8), docs=(doc,))


def toy_pool():
    """The truth's SMILES under a foreign key (the pool's alias-resolved key), a stereo SMILES and an unparsable one."""
    smis = ['CCCCO', 'CCOCC', 'CC(=O)CC', 'C1CCOC1', 'CCC=O', 'C/C=C/CO', 'NOT_A_SMILES']
    keys = ['FOREIGNKEY0001'] + [key_of(s) for s in smis[1:-1]] + ['UNPARSABLE0001']
    return PoolIndex.from_frame(pd.DataFrame(dict(key=keys, smiles=smis, formula=['C4H10O', 'C4H10O', 'C4H8O', 'C4H8O', 'C3H6O', 'C4H8O', 'X'],
                                                  mass=[74.0731, 74.0732, 74.0733, 74.0734, 58.0419, 74.0735, 74.0736],
                                                  doc=[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 10.0])))


def test_usable_filters_adduct_mode_and_energy():
    df = toy_train()
    assert usable(df).tolist() == [True, False, False, False, True]


def test_pick_molecules_halves_caps_and_folds():
    stats = {}
    mols = pick_molecules(toy_train_many(), FS, FI, n_each=3, stats=stats)
    assert sum(m['lib'] == 'enveda-180' for m in mols) == 3 and len(mols) == 6
    assert all(len(m['spectra']) <= 6 for m in mols)
    assert all(m['fold_scaffold'] in range(5) and m['fold_identity'] in range(5) for m in mols)
    assert 'k_multi_fold' not in {m['key14'] for m in mols}
    by = {m['key14']: m for m in mols}
    assert set(by) == {'k_e3', 'k_e2', 'k_e4', 'k_n1', 'k_m1', 'k_o4'}
    assert len(by['k_e3']['spectra']) == 6 and by['k_n1']['lib'] == 'enveda-np-examples' and by['k_m1']['lib'] == 'massbank'
    assert all(m['mid'] == 't_' + m['key14'] and m['formula'] == CalcMolFormula(Chem.MolFromSmiles(m['smiles'])) for m in mols)
    assert by['k_e2']['smiles'] == 'CCCO' and stats['enveda-180']['rejected'] == {'folds': 1, 'truth missing, unparsable or charged': 1}
    later = pick_molecules(toy_train_many(), FS, FI, n_each=1, offset=2)
    assert {m['key14'] for m in later} == {'k_e4', 'k_o4'}


def test_truth_always_in_candidates_and_unique_keys():
    rows = candidates(toy_mol(), toy_pc(), toy_pool(), cap_iso=2, cap_pool=1)
    assert sum(r['src'] == 0 for r in rows) == 1
    assert len({r['key14'] for r in rows}) == len(rows)
    assert sum(r['src'] == 1 for r in rows) == 2 and sum(r['src'] == 2 for r in rows) == 1
    assert key_of('CCCCO') not in {r['key14'] for r in rows if r['src'] != 0}
    truth = next(r for r in rows if r['src'] == 0)
    assert truth['key14'] == 'ALIASKEY00000' and truth['doc'] == 1.0
    assert all(r['formula'] == 'C4H10O' for r in rows if r['src'] == 1)
    assert [zlib.crc32(r['key14'].encode()) for r in rows] == sorted(zlib.crc32(r['key14'].encode()) for r in rows)
    assert {r['smiles'] for r in rows if r['src'] == 1} == {'CCOCC', 'CC(C)(C)O'} and [r['smiles'] for r in rows if r['src'] == 2] == ['CCC(C)=O']
    mass = toy_mol()['mass']
    assert [r[1] for r in pubchem_isomers('C4H10O', mass, toy_pc(), 2)] == ['CC(C)(C)O', 'CCOCC']
    assert [r[1] for r in pubchem_isomers('C4H10O', mass, toy_pc(flat=True), 2)] == ['CC(C)(C)O', 'CCCCO']
    assert [r[:2] for r in pool_same_mass(mass, toy_pool(), 2)] == [(key_of('CCCCO'), 'CCCCO'), (key_of('CCOCC'), 'CCOCC')]


def test_pool_keys_by_rdkit_and_smiles_convention():
    stats = Counter()
    rows = candidates(toy_mol(), toy_pc(), toy_pool(), cap_iso=10, cap_pool=10, stats=stats)
    assert [r['smiles'] for r in rows].count('CCCCO') == 1 and 'FOREIGNKEY0001' not in {r['key14'] for r in rows}
    assert stats['pool unparsable'] == 1 and len({r['key14'] for r in rows}) == len(rows)
    assert not any(c in r['smiles'] for r in rows for c in '@/\\') and 'CCC(C)O' in {r['smiles'] for r in rows if r['src'] == 1}
    alone = candidates(toy_mol(), toy_pc(mass=np.full(8, 80.0)), toy_pool(), cap_iso=10, cap_pool=10)
    assert next(r['doc'] for r in alone if r['src'] == 0) == 9.0 and [r['src'] for r in alone].count(0) == 1
    sec = candidates(toy_mol('CCC(C)O', key_of('CCC(C)O')), toy_pc(), toy_pool(), cap_iso=10, cap_pool=10)
    truth = next(r for r in sec if r['src'] == 0)
    assert truth['smiles'] == canon_smiles('CC[C@H](C)O') == 'CCC(C)O' and truth['doc'] == 2.0
    assert [r['key14'] for r in sec].count(key_of('CCC(C)O')) == 1 and canon_smiles('NOT_A_SMILES') is None


if __name__ == '__main__':
    tests = [f for n, f in sorted(globals().items()) if n.startswith('test_')]
    for f in tests:
        f()
    print(f'{len(tests)} passed')
