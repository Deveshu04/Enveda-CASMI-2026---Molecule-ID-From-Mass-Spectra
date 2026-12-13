# Provenance: original.
# %% [markdown]
# ## Library search by molecule (ours)
#
# Measurement version of a channel with no trained model. Training structures within 10 ppm of a molecule's mass are ranked by the
# votes of its spectra, each voting for the structure holding its most similar library spectrum (entropy similarity). 'full' submits
# these lists alone. 'cl' and 'base' look only at molecules where this rank 1 differs from the final list's and its margin reaches
# `CL_MARGIN`: the row keeps one candidate, this channel's or the list's, so the two scores count who is right where they disagree.
# 'swap' is not a measurement: on those molecules this rank 1 moves to the top of the final list. Any failure keeps the submitted file.
# %%
CL_MODE, CL_MARGIN = 'full', 0.0
CL_CODE = {}
try:
    import json
    os.makedirs('/tmp/code', exist_ok=True)
    for name, text in CL_CODE.items():
        open('/tmp/code/' + name, 'w', encoding='utf8').write(text)
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    only = None if IS_RERUN else list(sub.molecule_id[:12])
    json.dump(dict(test=str(COMP / 'test.parquet'), train=str(COMP / 'train.parquet'), out='/tmp/code/clean_library.json', workers=4, only=only), open('/tmp/code/cl_cfg.json', 'w'))
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    proc = subprocess.run([sys.executable, 'clean_library.py', 'cl_cfg.json'], cwd='/tmp/code', env=env, capture_output=True, text=True, timeout=3600)
    print(proc.stdout[-800:], proc.stderr[-800:] if proc.returncode else '', flush=True)
    found = json.load(open('/tmp/code/clean_library.json'))
    json.dump(found, open(ROOT / 'clean_library.json', 'w'))

    def _cl_key(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m)[:14] if m is not None else s

    pick, n_differ = [], 0
    for m, text in zip(sub.molecule_id, sub.smiles):
        r = found.get(m)
        if CL_MODE == 'full':
            pick.append(';'.join(r['smiles']) if r else 'CCO')
            continue
        first = text.split(';')[0]
        differ = bool(r) and r['margin'] >= CL_MARGIN and _cl_key(r['smiles'][0]) != _cl_key(first)
        n_differ += differ
        if CL_MODE == 'swap':
            top = _cl_key(r['smiles'][0]) if differ else None
            pick.append(';'.join(([r['smiles'][0]] + [s for s in text.split(';') if _cl_key(s) != top])[:25]) if differ else text)
        else:
            pick.append((r['smiles'][0] if CL_MODE == 'cl' else first) if differ else 'CCO')
    sub.assign(smiles=pick).to_csv(ROOT / 'submission.csv', index=False)
    well_formed(ROOT / 'submission.csv', same_candidates=False)
    SUBMITTED = f'{SUBMITTED} -> library search {CL_MODE} {CL_MARGIN}'
    print(f'library search {CL_MODE}: {len(found)} molecules with candidates, {n_differ} kept where the two rank 1 differ', flush=True)
except Exception as e:
    print('library search skipped, submitted file kept:', repr(e), flush=True)
