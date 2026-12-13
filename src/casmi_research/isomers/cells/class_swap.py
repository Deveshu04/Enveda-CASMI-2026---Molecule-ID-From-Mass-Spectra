# Provenance: original.
# %% [markdown]
# ## Class swap (ours)
#
# A list with at least two candidates is in class D
# when a rule after the pipeline replaced its rank 1 (seen along `submission_baseline0465.csv`,
# `variants/submission_CUSTOM.csv`, `submission_before_mass_lead.csv`, `submission_before_rr8.csv`,
# `submission_pre_apex_extlib.csv` and the final list), in class E when no rule replaced it and its rank 2 is Engine 2's
# leader, in class O otherwise. Each rule `(class, signal, margin)` swaps rank 1 and rank 2 of the lists of that class
# whose rank 2 beats rank 1 on the signal by more than the margin: `gl` and `ice` from `frozen_candidate_evidence.parquet`,
# `main` (minus Engine 1's rank, so rank 2 must sit higher in Engine 1's list; absent counts as missing) from the same
# file, `neural` (the ensemble `neural_score`) from `neural_candidate_features.parquet`, `gl&neural` both, `gl!neural`
# GLACIER while the neural score prefers rank 1, `frag` the MetFrag-lite score of the pipeline's `frag_rescore.py`
# (default settings, on the spectra Spectral Parallax selects from `effective_query_spectra.parquet`; only when rank 1 and
# rank 2 share a molecular formula), `any` always. Both candidates need a finite value; rules apply in order to the lists
# as they were before this cell, and a list is swapped once at most. Gates `SWAP_GATES` hold a list against every rule:
# `same` unless rank 1 and rank 2 share a molecular formula, `lib` where the molecule's `library_max` reaches 0.9 or the
# external-library rule matched it (`APEX_HITS`), `cons` in class O where rank 1 leads both engines. Public reading of
# `('E', 'gl', 0.0)` on Nov 14: +1 molecule (0.487 to 0.491). If this cell fails, the list before it stays submitted.
# %%
SWAP_RULES = [('E', 'gl', 0.0)]
SWAP_GATES = []
assert all(c in ('D', 'E', 'O') and s in ('gl', 'ice', 'main', 'neural', 'gl&neural', 'gl!neural', 'frag', 'any') for c, s, _ in SWAP_RULES)
assert set(SWAP_GATES) <= {'same', 'lib', 'cons'}
CHAIN = ['submission_baseline0465.csv', 'variants/submission_CUSTOM.csv', 'submission_before_mass_lead.csv',
         'submission_before_rr8.csv', 'submission_pre_apex_extlib.csv']
try:
    for _name in (CHAIN[0], 'submission.csv'):
        if not (ROOT / _name).is_file():
            raise FileNotFoundError(ROOT / _name)
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    chain = [pd.read_csv(ROOT / n, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.str.split(';').str[0].to_dict()
             for n in CHAIN if (ROOT / n).is_file()]
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'engine2_rank', 'main_rank', 'ice', 'gl']
                         + ['library_max'] * ('lib' in SWAP_GATES))
    ev = ev.assign(molecule_id=ev.molecule_id.astype(str), smiles=ev.smiles.astype(str))
    sig = {c: {k: v for k, v in zip(zip(ev.molecule_id, ev.smiles), ev[c].astype(float)) if abs(v) < float('inf')} for c in ('gl', 'ice')}
    sig['main'] = {k: -float(v) for k, v in zip(zip(ev.molecule_id, ev.smiles), ev.main_rank) if v > 0}
    if any('neural' in s for _, s, _ in SWAP_RULES):
        nf = pd.read_parquet(ROOT / 'neural_candidate_features.parquet', columns=['molecule_id', 'smiles', 'neural_ok', 'neural_score'])
        nf = nf[nf.neural_ok.astype(bool)]
        sig['neural'] = {k: v for k, v in zip(zip(nf.molecule_id.astype(str), nf.smiles.astype(str)), nf.neural_score.astype(float))
                         if abs(v) < float('inf')}
    lead = ev[ev.engine2_rank == 1]
    e2_lead = set(zip(lead.molecule_id, lead.smiles))
    both = lead[lead.main_rank == 1]
    cons = set(zip(both.molecule_id, both.smiles))
    if 'same' in SWAP_GATES or any(s == 'frag' for _, s, _ in SWAP_RULES):
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        _forms = {}

        def formula(s):
            if s not in _forms:
                m = Chem.MolFromSmiles(s)
                _forms[s] = CalcMolFormula(m) if m is not None else None
            return _forms[s]
    held_lib, apex_note = set(), ''
    if 'lib' in SWAP_GATES:
        import json
        apex = globals().get('APEX_HITS')
        if apex is None:
            _audit = ROOT / 'apex_extlib_audit.json'
            if not (_audit.is_file() and json.loads(_audit.read_text()).get('hits') == 0):
                apex_note = ' (no APEX_HITS record: lib gate on library_max only)'
        held_lib = {m for m, v in ev.groupby('molecule_id', sort=False).library_max.first().astype(float).items() if v >= 0.9}
        held_lib |= {str(m) for m in (apex or ())}
    if any(s == 'frag' for _, s, _ in SWAP_RULES):
        import sys
        sys.path[:0] = [p for p in (str(ROOT), str(ROOT / 'p2s_code')) if p not in sys.path]
        import frag_rescore
        from parallax_physical import select_spectra
        q = pd.read_parquet(ROOT / 'effective_query_spectra.parquet')
        qmap = {str(m): g for m, g in q.groupby('molecule_id', sort=False)}
        frag_rescore.warmup()
        sig['frag'], framed, fcache = {}, {}, {}

    def beats(mid, a, b, s, margin):
        if s == 'any':
            return True
        if s == 'gl&neural':
            return beats(mid, a, b, 'gl', 0.0) and beats(mid, a, b, 'neural', margin)
        if s == 'gl!neural':
            return beats(mid, a, b, 'gl', margin) and beats(mid, b, a, 'neural', 0.0)
        if s == 'frag' and mid not in framed:
            framed[mid] = False
            try:
                spec = select_spectra(qmap[mid]) if mid in qmap and formula(a) is not None and formula(a) == formula(b) else []
                if spec:
                    sig['frag'].update(zip([(mid, a), (mid, b)], frag_rescore.score_molecule(spec, [a, b], cache=fcache)))
                    framed[mid] = True
            except Exception:
                framed[mid] = None
        x, y = sig[s].get((mid, a)), sig[s].get((mid, b))
        return x is not None and y is not None and y - x > margin

    out, n_class, n_swap, n_held = [], {'D': 0, 'E': 0, 'O': 0}, [0] * len(SWAP_RULES), [0] * len(SWAP_RULES)
    n_gate = {g: [0, 0] for g in SWAP_GATES}
    for mid, text in zip(sub.molecule_id, sub.smiles):
        smis = text.split(';')
        if len(smis) >= 2:
            old = next((c[mid] for c in reversed(chain) if c[mid] != smis[0]), None)
            k = 'D' if old is not None else 'E' if (mid, smis[1]) in e2_lead else 'O'
            n_class[k] += 1
            hit = next((i for i, (c, s, margin) in enumerate(SWAP_RULES) if c == k and beats(mid, smis[0], smis[1], s, margin)), None)
            shut = [g for g in SWAP_GATES if (g == 'same' and (formula(smis[0]) is None or formula(smis[0]) != formula(smis[1])))
                    or (g == 'lib' and mid in held_lib) or (g == 'cons' and k == 'O' and (mid, smis[0]) in cons)]
            for g in shut:
                n_gate[g][0] += 1
                n_gate[g][1] += hit is not None
            if hit is not None and shut:
                n_held[hit] += 1
            elif hit is not None:
                smis[0], smis[1] = smis[1], smis[0]
                n_swap[hit] += 1
        out.append(';'.join(smis))
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(sub.smiles, out)), 'candidates'
    sub.assign(smiles=out).to_csv(ROOT / 'submission_swap.csv', index=False)
    well_formed(ROOT / 'submission_swap.csv', same_candidates=False)
    (ROOT / 'submission_swap.csv').replace(ROOT / 'submission.csv')
    SUBMITTED = f'{SUBMITTED} -> class swap {SWAP_RULES}' + (f' gates {SWAP_GATES}' if SWAP_GATES else '')
    print(f'class swap: {len(chain)} leader files; classes {n_class}; swapped per rule '
          f'{[(f"{c}:{s}>{m}", n) for (c, s, m), n in zip(SWAP_RULES, n_swap)]}'
          + (f'; gates {SWAP_GATES}{apex_note}: held per rule {n_held}, lists closed / swaps held per gate {n_gate}' if SWAP_GATES else '')
          + (f'; frag scored {sum(v is True for v in framed.values())} of {len(framed)} lists, errors {sum(v is None for v in framed.values())}'
             if 'frag' in sig else ''), flush=True)
except Exception as e:
    print(f'class swap {SWAP_RULES} gates {SWAP_GATES} skipped, the list before it stays submitted: {e!r}', flush=True)
