# Provenance: original.
# %% [markdown]
# ## Ours: pool insert
#
# Everything above is sanpier's public 0.531 notebook, unchanged. The cell below gives a few fixed ranks of each list to
# the best structures of a candidate pool the pipeline already computed but left out of the final list.

# %%
# ours: pool insert. INS_POOL 'analog': the analog channel's five best structures per molecule (analog_cands.json, by its
# ranker); 'vt': the virtual-tier list (vt_lists.json, in its order). The first left-out structures (metric key not in the
# list) take the ranks INS_SLOTS; the list below them shifts down and is cut at 25. Lists with a library match at or above
# INS_LIB_GUARD keep their list. Any error leaves submission.csv as the pipeline wrote it.
INS_POOL = 'analog'
INS_SLOTS = (3,)
INS_LIB_GUARD = 0.80
INS_MIN_PRED = None            # analog only: ranker score floor of an inserted structure
try:
    import collections as _in_c, json as _in_json
    from rdkit import Chem
    _in_kc = {}
    def _in_key(s):
        if s not in _in_kc:
            m = Chem.MolFromSmiles(s) if s else None
            _in_kc[s] = Chem.MolToInchiKey(m)[:14] if m is not None else None
        return _in_kc[s]
    _in_lib = {}
    _in_ev = ROOT / 'frozen_candidate_evidence.parquet'
    if _in_ev.is_file():
        _in_lib = {str(k): float(v) for k, v in pd.read_parquet(_in_ev, columns=['molecule_id', 'library_max'])
                   .groupby('molecule_id')['library_max'].max().items()}
    if INS_POOL == 'analog':
        _in_A = _in_json.load(open(ROOT / 'analog_cands.json', encoding='utf-8'))
        _in_pools = {}
        for _m, _d in _in_A.items():
            _in_lib[str(_m)] = max(_in_lib.get(str(_m), 0.0), float(_d.get('direct') or 0.0))
            _ks = sorted(_d.get('smiles', {}), key=lambda k: -_d['cands'].get(k, -9.0))
            _in_pools[str(_m)] = [_d['smiles'][k] for k in _ks
                                  if INS_MIN_PRED is None or _d['cands'].get(k, -9.0) >= INS_MIN_PRED]
    else:
        _in_R = _in_json.load(open(ROOT / 'vt_lists.json'))
        _in_pools = {str(_m): list(_d.get('smiles') or []) for _m, _d in _in_R.items()}
    _in_sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    _in_new, _in_st = [], _in_c.Counter()
    for _m, _t in zip(_in_sub.molecule_id, _in_sub.smiles):
        _L = [s for s in _t.split(';') if s]
        if _in_lib.get(str(_m), 0.0) >= INS_LIB_GUARD:
            _in_st['library'] += 1
            _in_new.append(_t)
            continue
        _have = {_in_key(s) for s in _L}
        _left = []
        for s in _in_pools.get(str(_m), []):
            k = _in_key(s)
            if k and k not in _have:
                _have.add(k)
                _left.append(s)
            if len(_left) == len(INS_SLOTS):
                break
        if not _left:
            _in_st['nothing_left'] += 1
            _in_new.append(_t)
            continue
        for _slot, s in zip(INS_SLOTS, _left):
            _L.insert(min(_slot, len(_L) + 1) - 1, s)
        _L = _L[:25]
        assert len(_L) == len(set(_L)) and 1 <= len(_L) <= 25, _m
        _in_st['changed'] += 1
        _in_st['inserted'] += len(_left)
        _in_new.append(';'.join(_L))
    assert len(_in_new) == len(_in_sub)
    _in_sub.assign(smiles=_in_new).to_csv(ROOT / 'submission.csv', index=False)
    print(f'pool insert {INS_POOL} slots {INS_SLOTS} guard {INS_LIB_GUARD} floor {INS_MIN_PRED}: {dict(_in_st)}', flush=True)
except Exception as _e:
    print('pool insert failed, submission.csv unchanged:', repr(_e), flush=True)
