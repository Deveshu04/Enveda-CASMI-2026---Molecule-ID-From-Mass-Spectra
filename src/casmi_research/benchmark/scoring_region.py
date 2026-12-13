# Provenance: adapted from cosmorin, casmi26-0532-repro-iter17-keep1 (community pipeline C17), https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1:
# the scoring block of its e160 cell, decoded from the notebook and dedented, otherwise unchanged.
_dev = 'cuda' if _ig_torch.cuda.is_available() else 'cpu'
_v7_amp = (_dev == 'cuda')
_v7_dtype = _ig_torch.bfloat16 if (_v7_amp and _ig_torch.cuda.is_bf16_supported()) else _ig_torch.float16
_dummy_g = _v6k.smiles_to_graph('C', max_atoms=96)
_gcache, _fcache, _fcache255, _fcache256, _elcache, _ftcache = {}, {}, {}, {}, {}, {}
for _cs in _top25_by_mid.values():
    for _s in _cs:
        if _s not in _fcache:
            _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
            _fcache[_s] = _fi
            _mol = _ig_Chem.MolFromSmiles(str(_s))
            if _fi is not None and _mol is not None:
                _elcache[_s] = _ig_np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=_ig_np.uint8)
            else:
                _elcache[_s] = _ig_np.zeros(1, dtype=_ig_np.uint8)
        if _s not in _gcache:
            _gcache[_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)

# 3A. Score ALL Top-25 candidates with 2-Seed V10-TIMS-FwdFrag-GPS-Rearrange (FINAL + CV Ep20, 14-ch atom-gated)
_v10_out, _v9_out, _cp_out = {}, {}, {}
_v10_accum = {}
for _v10_p in _v10_ckpts:
    _v10ck = _ig_torch.load(_v10_p, map_location=_dev, weights_only=False)
    _v10net = _v10k.V10TimsFwdFragGPS(_v10ck['cfg']).to(_dev)
    _v10net.load_state_dict(_v10ck['state_dict'], strict=True); _v10net.eval()
    with _ig_torch.inference_mode():
        for _mid, _cs in _top25_by_mid.items():
            _rows = _qrows.get(_mid, [])[:32]
            if not _rows: continue
            _gs, _vg = [], []
            for _s in _cs:
                _g = _gcache.get(_s)
                if _g is None: _gs.append(_dummy_g); _vg.append(False)
                else: _gs.append(_g); _vg.append(True)
            if sum(_vg) < 2: continue
            _K = len(_cs)
            _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _H10, _av10, _gm10, _adj10, _ae10 = _v10net.encode_graphs(_gb, edge_drop=0.0)
            _Ag10 = _H10.shape[1]
            _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
            for _s in _cs:
                _fi10 = _fcache.get(_s)
                if _fi10 is not None and len(_fi10['mass']) > 255:
                    if _s not in _fcache255:
                        _fcache255[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                    _fi10 = _fcache255[_s]
                _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _el_l.append(_elcache[_s]); _fn_l.append(_fn)
            _max_k = max(max(_fn_l), 1)
            _mret_t = _ig_torch.zeros((_K, _max_k, _Ag10), dtype=_ig_torch.float32, device=_dev)
            _fft_t = _ig_torch.zeros((_K, _max_k, 11), dtype=_ig_torch.float32, device=_dev)
            _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
            for _ci in range(_K):
                _fn = _fn_l[_ci]
                if _fn > 0:
                    _mret_t[_ci, :_fn, :_Ag10] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag10]).to(_dev)
                    _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                    _fvt_t[_ci, :_fn] = True
            _cgroups = _ig_dd(list)
            for _r in _rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2: continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                    _pol_i = 1 if _pol_f >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                except Exception:
                    continue
            if not _cgroups: continue
            _sc10_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp10 = 0
            for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                    _c10 = _v10net.encode_condition(
                        _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                        _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                        _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                    )
                    _p10 = _v10net.predict_from_graph_tokens(
                        _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                        _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
                _p10_np = _p10.float().cpu().numpy()
                _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(_K)]
                for _mz, _it, _prec in _spl:
                    for _ci in range(_K):
                        if _fn_l[_ci] == 0: continue
                        _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                            _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                        _sc10_tot[_ci] += _c75
                    _nsp10 += 1
            if _nsp10 > 0:
                _acc = _v10_accum.setdefault(_mid, {})
                for _i, _s in enumerate(_cs):
                    if _vg[_i]:
                        _acc[_s] = _acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(_v10_ckpts)
                    elif _s not in _acc:
                        _acc[_s] = None
    del _v10net, _v10ck
    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
_v10_out = _v10_accum
_audit['n_v10_scored'] = len(_v10_out)

# 3B. Score ALL Top-25 candidates with V9-TIMS-FwdFrag-Coalesced (+0.004 causal Public LB proof!)
_v9ck = _ig_torch.load(_v9_hits[0], map_location=_dev, weights_only=False)
_v9net = _v9k.V9TimsFwdFrag(_v9ck['cfg']).to(_dev)
_v9net.load_state_dict(_v9ck['state_dict'], strict=True); _v9net.eval()
with _ig_torch.inference_mode():
    for _mid, _cs in _top25_by_mid.items():
        _rows = _qrows.get(_mid, [])[:32]
        if not _rows: continue
        _gs, _vg = [], []
        for _s in _cs:
            _g = _gcache.get(_s)
            if _g is None: _gs.append(_dummy_g); _vg.append(False)
            else: _gs.append(_g); _vg.append(True)
        if sum(_vg) < 2: continue
        _K = len(_cs)
        _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
            _H9, _av9, _gm9, _adj9 = _v9net.encode_graphs(_gb, edge_drop=0.0)
        _Ag9 = _H9.shape[1]
        _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
        for _s in _cs:
            _fi9 = _fcache.get(_s)
            if _fi9 is not None and len(_fi9['mass']) > 256:
                if _s not in _fcache256:
                    _fcache256[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                _fi9 = _fcache256[_s]
            _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
            _mr_l.append(_mr); _ff_l.append(_ff); _fm_l.append(_fm); _fn_l.append(_fn)
        _max_k = max(max(_fn_l), 1)
        _mret_t = _ig_torch.zeros((_K, _max_k, _Ag9), dtype=_ig_torch.float32, device=_dev)
        _fft_t = _ig_torch.zeros((_K, _max_k, 10), dtype=_ig_torch.float32, device=_dev)
        _fvt_t = _ig_torch.zeros((_K, _max_k), dtype=_ig_torch.bool, device=_dev)
        for _ci in range(_K):
            _fn = _fn_l[_ci]
            if _fn > 0:
                _mret_t[_ci, :_fn, :_Ag9] = _ig_torch.from_numpy(_mr_l[_ci][:, :_Ag9]).to(_dev)
                _fft_t[_ci, :_fn] = _ig_torch.from_numpy(_ff_l[_ci]).to(_dev)
                _fvt_t[_ci, :_fn] = True
        _cgroups = _ig_dd(list)
        for _r in _rows:
            try:
                _prec = float(_r.precursor_mz)
                if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                if len(_mz) != len(_it) or len(_mz) < 2: continue
                _ad = str(getattr(_r, 'adduct', '') or '')
                _aid = _v6k.adduct_to_index(_ad)
                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                _pol_i = 1 if _pol_f >= 0.0 else -1
                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
            except Exception:
                continue
        if not _cgroups: continue
        _sc9_tot = _ig_np.zeros(_K, dtype=_ig_np.float64); _nsp9 = 0
        for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
            _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _c9 = _v9net.encode_condition(
                    _ig_torch.full((_K,), _aid, dtype=_ig_torch.long, device=_dev),
                    _ig_torch.full((_K,), float(_cer), dtype=_ig_torch.float32, device=_dev),
                    _ig_torch.full((_K,), float(_cki), dtype=_ig_torch.float32, device=_dev),
                    _ig_torch.full((_K,), float(_pol_i), dtype=_ig_torch.float32, device=_dev),
                    _ig_torch.ones((_K,), dtype=_ig_torch.float32, device=_dev),
                    _ig_torch.full((_K,), float(_prr), dtype=_ig_torch.float32, device=_dev),
                )
                _p9 = _v9net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                       _ig_torch.from_numpy(_ch_act).to(_dev).unsqueeze(0).expand(_K, -1))
            _p9_np = _p9.float().cpu().numpy()
            for _mz, _it, _prec in _spl:
                for _ci in range(_K):
                    if _fn_l[_ci] == 0: continue
                    _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                        _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                    _sc9_tot[_ci] += _c75
                _nsp9 += 1
        if _nsp9 > 0:
            _v9_out[_mid] = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
del _v9net, _v9ck
if _dev == 'cuda': _ig_torch.cuda.empty_cache()
_audit['n_v9_scored'] = len(_v9_out)

# 3C. Score ALL Top-25 candidates with V7-CrossPhys (Peak-Atom Cleavage Cross-Attention)
_gck = _ig_torch.load(_v7g_hits[0], map_location=_dev, weights_only=True)
_gnet = _v7k.V7GraphXInst(_gck['cfg']).to(_dev); _gnet.load_state_dict(_gck['state_dict'], strict=True); _gnet.eval()
_cpck = _ig_torch.load(_cp_hits[0], map_location=_dev, weights_only=False)
_cphead = _v7c.V7CrossPhysHead(**_cpck['cfg']).to(_dev); _cphead.load_state_dict(_cpck['state_dict'], strict=True); _cphead.eval()
_P_CP = 48
with _ig_torch.inference_mode():
    for _mid, _cs in _top25_by_mid.items():
        _rows = _qrows.get(_mid, [])[:32]
        if not _rows: continue
        _vrecs48 = []
        for _r in _rows:
            try:
                _prec = float(_r.precursor_mz)
                if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                if len(_mz) != len(_it) or len(_mz) < 3: continue
                _add = str(getattr(_r, 'adduct', '') or '')
                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _add)
                _pol_i = 1 if _pol_f >= 0.0 else -1
                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                _meta4 = _v6k.build_meta_v4(_prec, _cev, _cek, _pol_f)
                _aid = _v6k.adduct_to_index(_add)
                _m48, _i48 = _mz, _it
                if len(_m48) > _P_CP:
                    _top = _ig_np.argsort(-_i48)[:_P_CP]; _top.sort()
                    _m48, _i48 = _m48[_top], _i48[_top]
                _L48 = len(_m48); _pk48 = _ig_np.zeros((_P_CP, 4), dtype=_ig_np.float32)
                if _L48 > 0:
                    _pk48[:_L48, 0] = (_m48 / 1000.0).astype(_ig_np.float32)
                    _pk48[:_L48, 1] = _ig_np.sqrt(_ig_np.clip(_i48, 0.0, 1.0)).astype(_ig_np.float32)
                    _pk48[:_L48, 2] = (_ig_np.log1p(100.0 * _ig_np.clip(_i48, 0.0, 1.0)) / _ig_math.log1p(100.0)).astype(_ig_np.float32)
                    _pk48[:_L48, 3] = (_ig_np.maximum(0.0, _prec - _m48) / 1000.0).astype(_ig_np.float32)
                _vrecs48.append((_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add))
                if len(_vrecs48) >= 16: break
            except Exception:
                continue
        if not _vrecs48: continue
        _gs, _vg = [], []
        for _s in _cs:
            _g = _gcache.get(_s)
            if _g is None: _gs.append(_dummy_g); _vg.append(False)
            else: _gs.append(_g); _vg.append(True)
        if sum(_vg) < 2: continue
        _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
            _ha, _av, _, _, _ = _v7c.extract_v7g_graph_tokens(_gnet, _gb)
        _ha_f = _ha.float(); _K = len(_cs); _Ag = _ha_f.shape[1]
        _unseen_f = [s for s in _cs if s not in _ftcache]
        if _unseen_f:
            _ft_arr, _ = _v6k.parse_formula_targets([_identify(s)[1] for s in _unseen_f])
            for _si, _ss in enumerate(_unseen_f): _ftcache[_ss] = _ft_arr[_si]
        _ft_c = _ig_torch.from_numpy(_ig_np.stack([_ftcache[s] for s in _cs], axis=0)).to(_dev, dtype=_ig_torch.float32)
        _x4 = _ig_torch.from_numpy(_ig_np.stack([v[0] for v in _vrecs48])).to(_dev)
        _l4 = _ig_torch.tensor([v[1] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
        _m4 = _ig_torch.from_numpy(_ig_np.stack([v[2] for v in _vrecs48])).to(_dev)
        _a4 = _ig_torch.tensor([v[3] for v in _vrecs48], device=_dev, dtype=_ig_torch.long)
        with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
            _hp_b, _pv_b, _, _, _, _fp_b, _ql_b = _v7c.extract_v7g_tokens(_gnet, _x4, _l4, _m4, _a4)
        _wq4 = _ig_torch.softmax(_ql_b.float(), dim=0).cpu().numpy()
        _sccp = _ig_np.zeros(_K, dtype=_ig_np.float64)
        for _bi, (_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add) in enumerate(_vrecs48):
            _fl1 = (_fp_b[_bi:_bi+1].float() - _ft_c).abs().mean(dim=-1)
            _pf_np = _ig_np.zeros((_K, _P_CP, _Ag, 6), dtype=_ig_np.float32)
            _pp_np = _ig_np.zeros((_K, _P_CP, 4), dtype=_ig_np.float32)
            _ms_np = _ig_np.zeros((_K, 4), dtype=_ig_np.float32)
            _cm_np = _ig_np.zeros((_K, 3), dtype=_ig_np.float32)
            for _ci, _s in enumerate(_cs):
                _fi = _fcache.get(_s)
                _na = min(_Ag, int(_fi['n_atoms'])) if _fi is not None else 0
                _cal, _raw_m, _cov1, _fexp = _mk.score_spectrum_magma_v2(_m48, _i48, _prec, _pol_i, _add, _fi, ppm_sigma=7.0)
                _ms_np[_ci] = [_cal, _raw_m, _cov1, _fexp]
                _nf = float(len(_fi['mass'])) if _fi is not None else 0.0
                _nr = float(_fi['n_rings']) if _fi is not None else 0.0
                _cm_np[_ci] = [_ig_math.log1p(max(_na, 1)) / 4.5, _ig_math.log1p(_nr) / 2.5, _ig_math.log1p(_nf / max(_prec - 55.0, 100.0))]
                if _L48 > 0 and _na > 0:
                    _pf, _pp = _mk.build_peak_atom_cleavage_features(_m48, _prec, _pol_i, _add, _fi, int(_fi['n_atoms']), ppm_sigma=7.0)
                    _pf_np[_ci, :_L48, :_na, :] = _pf[:, :_na, :]; _pp_np[_ci, :_L48, :] = _pp
            _ms_t = _ig_torch.from_numpy(_ms_np).to(_dev); _cm_t = _ig_torch.from_numpy(_cm_np).to(_dev)
            _cphys = _ig_torch.cat([_ms_t, (_fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), _cm_t], dim=-1)
            _hp_r = _hp_b[_bi:_bi+1].float().expand(_K, _P_CP, -1); _pv_r = _pv_b[_bi:_bi+1].expand(_K, _P_CP)
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _scc, _ = _cphead(_hp_r, _pv_r, _ha_f, _av, _ig_torch.from_numpy(_pf_np).to(_dev), _ig_torch.from_numpy(_pp_np).to(_dev), _cphys, _ms_t[:, 0])
            _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()
        _cp_out[_mid] = {_s: (float(_sccp[_i]) if _vg[_i] else None) for _i, _s in enumerate(_cs)}
del _gnet, _gck, _cphead, _cpck
if _dev == 'cuda': _ig_torch.cuda.empty_cache()
_audit['n_cp_scored'] = len(_cp_out)

# 3D. Score ALL Top-25 candidates with 2-Seed V11-MultiSpec-IsomerCrossPhys-GPS (0.60*CV + 0.40*FINAL)
# Reuses _gcache & _fcache (only re-runs enumerate_cleavage_v2(..., max_frags_out=191) for >191-frag mols for bit-exact parity!)
_fcache191 = {}
_v11_sum, _v11_wsum = {}, {}
for _v11_p, _v11_w in _v11_ckpts:
    _v11ck = _ig_torch.load(_v11_p, map_location=_dev, weights_only=False)
    _v11net = _v11k.V11MultiSpecIsomerCrossPhys(_v11ck['cfg']).to(_dev)
    _v11net.load_state_dict(_v11ck['state_dict'], strict=True); _v11net.eval()
    with _ig_torch.inference_mode():
        for _mid, _cs in _top25_by_mid.items():
            _rows = _qrows.get(_mid, [])[:32]
            if not _rows or len(_cs) < 2: continue
            _aids, _pols, _ces, _ceks, _precs, _mzs, _its = [], [], [], [], [], [], []
            for _r in _rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not _ig_np.isfinite(_prec) or _prec <= 0: continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(_ig_np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(_ig_np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2: continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_i = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _aids.append(_aid); _pols.append(_pol_i); _ces.append(_cev); _ceks.append(_cek)
                    _precs.append(_prec); _mzs.append(_mz); _its.append(_it)
                except Exception:
                    continue
            if not _aids: continue
            _gs, _vg = [], []
            for _s in _cs:
                _g = _gcache.get(_s)
                if _g is None: _gs.append(_dummy_g); _vg.append(False)
                else: _gs.append(_g); _vg.append(True)
            if sum(_vg) < 2: continue
            _K = len(_cs)
            _sel = _v11k.select_diverse_spectra_indices(_aids, _pols, _ces, [1]*len(_aids), max_specs=4, rng=None)
            _sps = [(_mzs[i], _its[i], _precs[i], _aids[i], _pols[i], _ces[i], _ceks[i], 1.0) for i in _sel]
            _pk = _v11k.pack_multi_spectra_peaks(_sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            _mpl = max(int(_pk['pk_valid'].sum()), 1)
            _sb = {k: _ig_torch.from_numpy(v[:_mpl]).unsqueeze(0).to(_dev) for k, v in _pk.items()}
            _gb = _v6k.collate_graphs(_gs, _ig_torch.device(_dev))
            _frags = []
            for _s in _cs:
                _fi11 = _fcache.get(_s)
                if _fi11 is not None and len(_fi11['mass']) > 191:
                    if _s not in _fcache191:
                        _fcache191[_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=191, return_masks=True)
                    _fi11 = _fcache191[_s]
                _frags.append(_v11k.build_v11_frag_arrays(_fi11, max_atoms=96, max_frags=192))
            _mf = max(max(f[4] for f in _frags), 1)
            _mr = _ig_torch.zeros((_K, _mf, 96), dtype=_ig_torch.float32, device=_dev)
            _fm = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
            _fc = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.float32, device=_dev)
            _fd = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.uint8, device=_dev)
            _fv = _ig_torch.zeros((_K, _mf), dtype=_ig_torch.bool, device=_dev)
            for _ci, (_a, _b, _c, _d, _fn) in enumerate(_frags):
                if _fn > 0:
                    _mr[_ci, :_fn] = _ig_torch.from_numpy(_a).to(_dev)
                    _fm[_ci, :_fn] = _ig_torch.from_numpy(_b).to(_dev)
                    _fc[_ci, :_fn] = _ig_torch.from_numpy(_c).to(_dev)
                    _fd[_ci, :_fn] = _ig_torch.from_numpy(_d).to(_dev)
                    _fv[_ci, :_fn] = True
            with _ig_torch.autocast(device_type='cuda', dtype=_v7_dtype, enabled=_v7_amp):
                _lg11, _, _ = _v11net.forward_slates(_sb, _gb, _mr, _fm, _fc, _fd, _fv, K=_K, edge_drop=0.0)
            _sc11 = _lg11[0].float().cpu().numpy()
            _acc = _v11_sum.setdefault(_mid, {})
            _wcc = _v11_wsum.setdefault(_mid, {})
            for _i, _s in enumerate(_cs):
                if _vg[_i] and _ig_math.isfinite(float(_sc11[_i])):
                    _acc[_s] = _acc.get(_s, 0.0) + float(_v11_w) * float(_sc11[_i])
                    _wcc[_s] = _wcc.get(_s, 0.0) + float(_v11_w)
                elif _s not in _acc:
                    _acc[_s] = 0.0; _wcc[_s] = 0.0
    del _v11net, _v11ck
    if _dev == 'cuda': _ig_torch.cuda.empty_cache()
_v11_out = {m: {s: (d[s] / _v11_wsum[m][s] if _v11_wsum[m][s] > 0.0 else None) for s in d} for m, d in _v11_sum.items()}
_audit['n_v11_scored'] = len(_v11_out)
