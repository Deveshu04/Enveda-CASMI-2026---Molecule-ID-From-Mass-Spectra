# Provenance: original.
# %% [markdown]
# ## Contrastive vote (ours)
#
# `mid`: rank 1 stays the consensus leader; ranks 2–25 are ordered by
# `1/(k + b) + w_mid/(k + n) + CS_WEIGHT/(CS_OFFSET + c)`, the consensus rule above plus our models' rank `c`.
# With `CS_WEIGHT = 0` this rebuilds the submitted CUSTOM file exactly, which is checked before anything is written.
# `vote`: the submitted order and our order joined by `1/(CS_OFFSET + p) + CS_WEIGHT/(CS_OFFSET + c)` over 0-based
# positions (our LB 0.469 rule on the 0.467 base). Any failure keeps the submitted file.
# %%
CS_MODE, CS_WEIGHT, CS_OFFSET = 'mid', 0.25, 3.0

try:
    assert NEURAL_OK and CONSENSUS_OK and SUBMITTED == VARIANT == 'CUSTOM' and not RESCUE_SLOTS, f'submitted {SUBMITTED}'
    from ranking import rrf_order, stable_rank
    ev = pd.read_parquet(ROOT / 'neural_candidate_features.parquet')
    groups = {str(m): g.sort_values('baseline_rank', kind='stable') for m, g in ev.groupby('molecule_id', sort=False)}
    active = {m for m, g in groups.items() if bool(g.processed.iloc[0]) and bool(g.neural_ok.all())}
    final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    CS = cssm_scores(str(COMP / 'test.parquet'), {m: groups[m].smiles.tolist() for m in active})

    def mid_order(g, cs, w):
        s = g.neural_score.values
        lead = int(rrf_order(s, CUSTOM['w_top'], RRF_OFFSET)[0])
        f = 1 / (RRF_OFFSET + np.arange(1, len(g) + 1)) + CUSTOM['w_mid'] / (RRF_OFFSET + stable_rank(s))
        if w:
            f = f + w / (CS_OFFSET + stable_rank(cs))
        return [lead] + [int(i) for i in np.argsort(-f, kind='stable') if int(i) != lead]

    def mid_lists(w):
        return [';'.join(groups[m].smiles.iloc[mid_order(groups[m], CS[m], w)]) if m in active else t
                for m, t in zip(final.molecule_id, final.smiles)]

    def vote(m, t):
        smis = t.split(';')
        if m not in active or len(smis) < 2:
            return t
        sc = dict(zip(groups[m].smiles, CS[m])); s = np.array([sc[x] for x in smis])
        own = np.empty(len(s)); own[np.argsort(-s, kind='stable')] = np.arange(len(s))
        fused = 1 / (CS_OFFSET + np.arange(len(s))) + CS_WEIGHT / (CS_OFFSET + own)
        return ';'.join(smis[i] for i in np.argsort(-fused, kind='stable'))

    assert mid_lists(0.0) == final.smiles.tolist(), 'zero-weight rebuild differs from the submitted CUSTOM file'
    new = mid_lists(CS_WEIGHT) if CS_MODE == 'mid' else [vote(m, t) for m, t in zip(final.molecule_id, final.smiles)]
    final.assign(smiles=new).to_csv(ROOT / 'submission_contrastive.csv', index=False)
    well_formed(ROOT / 'submission_contrastive.csv')
    shutil.copyfile(ROOT / 'submission_contrastive.csv', ROOT / 'submission.csv')
    SUBMITTED = f'CUSTOM + contrastive {CS_MODE}'
    print(f'contrastive {CS_MODE} (weight {CS_WEIGHT}, offset {CS_OFFSET}, {len(glob.glob("/kaggle/input/**/cssm*.pt", recursive=True))} models): '
          f'{sum(a != b for a, b in zip(new, final.smiles))} of {len(active)} scored lists re-ordered, '
          f'{sum(a.split(";")[0] != b.split(";")[0] for a, b in zip(new, final.smiles))} top-1 changes')
except Exception as e:
    print('contrastive vote skipped, submitted file kept:', repr(e))
