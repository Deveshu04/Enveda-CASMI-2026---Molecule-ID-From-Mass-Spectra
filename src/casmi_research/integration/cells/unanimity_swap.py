# Provenance: original.
# %% [markdown]
# ## Ours: 12-scorer unanimity rank-1 swap
#
# Everything above is cosmorin's public notebook [casmi26-0532-repro-iter17-keep1](https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1), run unchanged except one added line in its ranks 2-25 fusion cell, which keeps the per-candidate scores of its 8 self-trained scorers (`_NEON17_EXPORT`); its authors and component licences are credited in its own cells.
#
# The cell below is ours. On lists that ICEBERG or GLACIER scored and that the fusion did not shield (library match below 0.80), a candidate within the first `U12_DEPTH` ranks (25: the whole top 25; 2: rank 2 only) with the leader's molecular formula and another metric key takes rank 1, and the leader rank 2, when all 8 self-trained scorers and all 4 e160 scorers (V10, V9, V7 CrossPhys, V11) score it above the leader. Per list the candidate with the largest worst-case z margin over the 12 scorers wins; at most `U12_CAP` lists fire, largest margin first. In a commit it is a dry run; any error leaves submission.csv as it was.

# %%
U12_CAP = 25
U12_DEPTH = 25
U12_START_MAX_H = 8.85
import collections as _u12c, json as _u12j, os as _u12o, time as _u12t, traceback as _u12tb
import numpy as _u12np
import pandas as _u12pd


def _u12_zcol(v):
    ok = _u12np.isfinite(v)
    out = _u12np.full(len(v), _u12np.nan)
    if ok.sum() < 2:
        return out
    sd = float(v[ok].std())
    out[ok] = 0.0 if sd < 1e-9 else (v[ok] - float(v[ok].mean())) / sd
    return out


def _u12_fires(lists, X, S, formula, key):
    N = [S.get(n) or {} for n in _C2_NEURAL]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    st, out = _u12c.Counter(exported=len(X)), []
    for mid, (top25, selfm, names, valid) in X.items():
        L = lists.get(mid)
        if not L or L[0] != top25[0] or set(L[:25]) != set(top25):
            st['list_changed'] += 1
            continue
        has_i = any(v is not None for v in (ice.get(mid) or {}).values())
        has_g = any(v is not None for v in (gl.get(mid) or {}).values())
        if not (has_i or has_g):
            st['blind'] += 1
            continue
        if len(names) != 8 or selfm.shape != (len(top25), 8):
            st['self_not_8'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        lead = top25[0]
        fl, kl = formula(lead), key(lead)
        if lead in _C2_BAD or not fl or kl is None or not valid[0]:
            st['lead_unusable'] += 1
            continue
        raw = _u12np.full((len(top25), 12), _u12np.nan)
        raw[:, :8] = _u12np.where(valid[:, None] & _u12np.isfinite(selfm), selfm, _u12np.nan)
        for k, d in enumerate(N4):
            raw[:, 8 + k] = [_c2_f(d.get(s)) for s in top25]
        if not _u12np.isfinite(raw[0]).all():
            st['lead_unscored'] += 1
            continue
        Z = _u12np.stack([_u12_zcol(raw[:, k]) for k in range(12)], axis=1)
        pos = {s: j for j, s in enumerate(top25)}
        best = None
        for s in L[1:min(U12_DEPTH, 25)]:
            j = pos[s]
            if s in _C2_BAD or not _u12np.isfinite(raw[j]).all() or not (raw[j] > raw[0]).all():
                continue
            if formula(s) != fl or key(s) is None or key(s) == kl:
                continue
            m = float((Z[j] - Z[0]).min())
            if best is None or m > best[0]:
                best = (m, s)
        if best is None:
            st['no_unanimous'] += 1
            continue
        st['eligible'] += 1
        out.append(dict(mid=mid, lead=lead, chal=best[1], rank=L.index(best[1]) + 1, margin=round(best[0], 6),
                        branch='ice+gl' if has_i and has_g else ('ice' if has_i else 'gl')))
    out.sort(key=lambda e: (-e['margin'], e['mid']))
    return out, st


def _u12_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _u12t.time()
    el = (t0 - float(g['NB_T0'])) / 3600
    sub_path = _u12o.path.join(work, 'submission.csv')
    sub = _u12pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    lists = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
    audit = dict(cap=U12_CAP, rerun=rerun, session_h=round(el, 3))
    if rerun and el > U12_START_MAX_H:
        audit['reason'] = f'session {el:.2f} h > {U12_START_MAX_H} h'
        print('[u12] NO CHANGE:', audit['reason'], flush=True)
        return audit
    S = g.get('_C2_E160_STATE')
    if not isinstance(S, dict):
        raise RuntimeError('e160 state not exported (_C2_E160_STATE missing)')
    X = g.get('_NEON17_EXPORT')
    if not isinstance(X, dict):
        raise RuntimeError('neon17 export missing (_NEON17_EXPORT)')
    formula, key = _c2_chem()
    fires, st = _u12_fires(lists, X, S, formula, key)
    sel = fires[:U12_CAP]
    picks = {e['mid']: (e['lead'], e['chal']) for e in sel}
    try:
        lib = _c2_libmax(work, g)
        eb, _ = _c2_neural('b', lists, S, lib, C2_LIB_GUARD if rerun else None, formula, key, float('inf'))
        armb = {e['mid'] for e in eb}
        audit['overlap_armb'] = dict(armb_eligible=len(armb), armb_top15=len({e['mid'] for e in eb[:15]} & set(picks)),
                                     any=len(armb & set(picks)))
    except Exception as ex:
        audit['overlap_armb'] = repr(ex)[:200]
    audit.update(stats=dict(st), eligible=len(fires), fired=len(sel), fired_list=sel)

    def _row(m, x):
        if m not in picks:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    res = sub.assign(smiles=[_row(m, x) for m, x in zip(ids, sub.smiles)])
    assert list(res.molecule_id) == list(sub.molecule_id)
    for a, b in zip(sub.smiles, res.smiles):
        assert _u12c.Counter(a.split(';')) == _u12c.Counter(b.split(';')), (a[:80], b[:80])
    assert int(sum(a != b for a, b in zip(sub.smiles, res.smiles))) == len(picks)
    assert all(len(b.split(';')) <= 25 and all(b.split(';')) for a, b in zip(sub.smiles, res.smiles) if a != b)
    audit['seconds'] = round(_u12t.time() - t0, 1)
    _u12j.dump(audit, open(_u12o.path.join(work, 'u12_audit.json'), 'w'), indent=1, default=str)
    summary = _u12j.dumps({k: audit[k] for k in audit if k != 'fired_list'}, default=str)
    if not rerun:
        res.to_csv(_u12o.path.join(work, 'u12_dryrun.csv'), index=False)
        print(f'[u12] commit dry run ok (submission.csv unchanged): would fire {len(picks)} | {summary}', flush=True)
        for e in sel:
            print('[u12]', _u12j.dumps(e, default=str), flush=True)
        return audit
    if not picks:
        print(f'[u12] NO CHANGE (no fire) | {summary}', flush=True)
        return audit
    sub.to_csv(_u12o.path.join(work, 'submission_pre_u12.csv'), index=False)
    tmp = sub_path + '.u12_tmp'
    res.to_csv(tmp, index=False)
    assert _u12pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _u12o.replace(tmp, sub_path)
    print(f'[u12] written: fires {len(picks)} | {summary}', flush=True)
    return audit


try:
    _u12_run()
except Exception:
    _u12tb.print_exc()
    if not IS_RERUN:
        raise
    print('[u12] unexpected error: submission.csv left as it was', flush=True)
