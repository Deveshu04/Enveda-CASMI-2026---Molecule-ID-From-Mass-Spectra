# Provenance: original.
# %% [markdown]
# ## MIST scores for same-formula candidates (ours)
#
# MIST (Goldman et al., coleygroup; MIST_CFG names the encoders: 'msg' and 'canopus' are those of the FRIGID checkpoints, allowed
# by the hosts in topic 746430, the others ours, retrained on the competition's data with src/casmi_research/encoders/mist/mist_train.py) predicts a molecular
# fingerprint from peaks annotated with subformulas of the candidate's formula, a view our contrastive models do not have. Its
# cosine to each candidate's Morgan fingerprint joins the same-formula overlay below. It runs in its own process, so
# its pinned packages stay away from the pipeline; any failure leaves the overlay as it was.
# %%
MIST_CFG = dict(encoders=['msg', 'canopus'])
MIST_CODE = {}
OV_MS = {}
try:
    import json
    from statistics import median
    os.makedirs('/tmp/code', exist_ok=True)
    for name, text in MIST_CODE.items():
        open('/tmp/code/' + name, 'w', encoding='utf8').write(text)
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
    ms_lists = {m: t.split(';') for m, t in zip(sub.molecule_id, sub.smiles) if t.count(';') and (lib_max.get(m, 1.0) < 0.9 or not IS_RERUN)}
    subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, "/tmp/code"); import frigid_gen; frigid_gen.install_site()'], check=True)
    json.dump(dict(MIST_CFG, lists=ms_lists, test=str(COMP / 'test.parquet'), out='/tmp/code/mist.json'), open('/tmp/code/mist_cfg.json', 'w'))
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    proc = subprocess.run([sys.executable, 'mist_score.py', 'mist_cfg.json'], cwd='/tmp/code', env=env, capture_output=True, text=True, timeout=3600)
    print(proc.stdout[-600:], proc.stderr[-800:] if proc.returncode else '', flush=True)
    OV_MS = {m: np.array([np.nan if v is None else v for v in vals], float) for m, vals in json.load(open('/tmp/code/mist.json')).items()}
    if not IS_RERUN:      # visible molecules are training copies with the answer first: a sanity check of the direction
        pct = [float((v[np.isfinite(v)] < v[0]).mean()) for v in OV_MS.values() if np.isfinite(v[0])]
        print(f'mist: rank-1 candidate beats this share of its formula group: {pct}, median {median(pct) if pct else None}', flush=True)
except Exception as e:
    OV_MS = {}
    print('mist skipped:', repr(e), flush=True)
