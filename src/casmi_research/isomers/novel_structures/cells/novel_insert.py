# Provenance: original.
# %% [markdown]
# ## Novel-structure insertion (ours)
#
# In lists without a strong library match (`library_max < NOVEL_TAU`), the `NOVEL_MAX` best derivatives that the list
# does not already hold (by InChIKey first block) enter at ranks `NOVEL_AT`, `NOVEL_AT + 1`, ...; ranks above
# `NOVEL_AT` are never touched and the list is cut back to 25. Any failure keeps the submitted file.
# %%
NOVEL_AT, NOVEL_MAX, NOVEL_TAU = 3, 3, 0.9


def key14(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else s


try:
    import json
    analogs = json.load(open(ROOT / 'cssm_pc' / 'analogs.json'))
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    new, n_mol, n_ins = [], 0, 0
    for m, text in zip(sub.molecule_id, sub.smiles):
        smis = text.split(';')
        gen = []
        if m in analogs and lib_max.get(m, 1.0) < NOVEL_TAU:
            have = {key14(s) for s in smis}
            gen = [s for s, k, _ in analogs[m] if k not in have][:NOVEL_MAX]
        if gen:
            at = min(NOVEL_AT - 1, len(smis))
            smis = (smis[:at] + gen + smis[at:])[:25]
        n_mol += bool(gen); n_ins += len(gen)
        new.append(';'.join(smis))
    sub.assign(smiles=new).to_csv(ROOT / 'submission_novel.csv', index=False)
    well_formed(ROOT / 'submission_novel.csv', same_candidates=False)
    shutil.copyfile(ROOT / 'submission_novel.csv', ROOT / 'submission.csv')
    SUBMITTED = f'{SUBMITTED} + novel {NOVEL_MAX} at rank {NOVEL_AT}'
    print(f'novel-structure insertion: {len(analogs)} molecules with derivatives, {n_mol} lists received {n_ins} structures'
          + f' at ranks {NOVEL_AT}+')
except Exception as e:
    print('novel-structure insertion skipped, submitted file kept:', repr(e))
