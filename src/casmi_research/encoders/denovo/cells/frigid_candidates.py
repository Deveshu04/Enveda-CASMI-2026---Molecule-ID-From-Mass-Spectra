# Provenance: original.
# %% [markdown]
# ## De novo candidates from FRIGID (ours)
#
# More than 40% of test molecules have no answer anywhere in the list above, and the structures our other channels
# leave out reach few of them. FRIGID (Bohde et al., ICML 2026, code and checkpoints from the Coley group, allowed by the
# hosts in topic 746430) generates structures from the spectrum itself: a MIST encoder predicts a Morgan fingerprint from
# formula-annotated peaks and a diffusion decoder writes molecules from that fingerprint and the formula. FRIGID_CFG names the
# encoders: 'msg' and 'canopus' are those of the checkpoints, the others ours, retrained on the competition's data with
# src/casmi_research/encoders/mist/mist_train.py. Where no library spectrum matches strongly, it runs on the formulas of the list's leading candidates,
# pass by pass until the time budget ends, with each encoder separately and one process per GPU, so its pinned packages stay
# away from the pipeline.
# Structures are ordered by Tanimoto to the predicted fingerprint. Any failure keeps the submitted file.
# %%
FRIGID_TAU, FRIGID_HOURS, FRIGID_AT, FRIGID_MAX, FRIGID_MIN_SIM = 0.9, 3.0, 3, 1, 0.5
FRIGID_SMOKE = 3
FRIGID_PASSES = [(0, 96), (1, 48), (2, 48)]      # (position of the formula, attempts per encoder)
FRIGID_RANKED = False                            # the formulas come from src/casmi_research/baseline/formula/formula_rank.py instead of the list's leading candidates
FRIGID_CFG = dict(encoders=['msg', 'canopus'], randomness=10.0, n_required=25, batch_size=48)
FRIGID_CODE = {}


def _frigid_key(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else s


try:
    import glob, json
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    torch.cuda.empty_cache()
    os.makedirs('/tmp/code', exist_ok=True)
    for name, text in FRIGID_CODE.items():
        open('/tmp/code/' + name, 'w', encoding='utf8').write(text)
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
    ranked = {}
    if FRIGID_RANKED:
        model = glob.glob('/kaggle/input/**/formula_model.txt', recursive=True)[0]
        pc_mass = glob.glob('/kaggle/input/**/pc_mass.npy', recursive=True)[0]
        only = None if IS_RERUN else list(sub.molecule_id[:12])
        json.dump(dict(test=str(COMP / 'test.parquet'), pc_mass=pc_mass, model=model, out='/tmp/code/formulas.json', only=only), open('/tmp/code/formula_cfg.json', 'w'))
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        proc = subprocess.run([sys.executable, 'formula_rank.py', 'formula_cfg.json'], cwd='/tmp/code', env=env, capture_output=True, text=True, timeout=3600)
        print(proc.stdout[-600:], proc.stderr[-800:] if proc.returncode else '', flush=True)
        ranked = json.load(open('/tmp/code/formulas.json'))
        json.dump(ranked, open(ROOT / 'formulas.json', 'w'))
    jobs = []
    for m, text in zip(sub.molecule_id, sub.smiles):
        forms = []
        for s in text.split(';') if text.count(';') else []:
            mol = Chem.MolFromSmiles(s)
            f = CalcMolFormula(mol) if mol is not None else None
            if f and f not in forms and not set('+-') & set(f):
                forms.append(f)
        forms = ranked.get(m, forms)
        if forms and (lib_max.get(m, 1.0) < FRIGID_TAU or not IS_RERUN):
            jobs.append((m, forms))
    jobs = jobs if IS_RERUN else jobs[:FRIGID_SMOKE]
    tasks = [[m, forms[i], e, attempts] for i, attempts in FRIGID_PASSES for m, forms in jobs if i < len(forms) for e in FRIGID_CFG['encoders']]
    budget = min(FRIGID_HOURS * 3600, 8.5 * 3600 - (time.time() - NB_T0))
    if tasks:
        subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, "/tmp/code"); import frigid_gen; frigid_gen.install_site()'], check=True)
    n_gpu = max(1, torch.cuda.device_count()) if tasks else 0
    procs = []
    for g in range(n_gpu):
        json.dump(dict(FRIGID_CFG, tasks=tasks[g::n_gpu], test=str(COMP / 'test.parquet'), out=f'/tmp/code/frigid_{g}.json', budget=budget), open(f'/tmp/code/cfg_{g}.json', 'w'))
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        env['CUDA_VISIBLE_DEVICES'] = str(g)
        procs.append(subprocess.Popen([sys.executable, 'frigid_driver.py', f'cfg_{g}.json'], cwd='/tmp/code', env=env, stdout=open(ROOT / f'frigid_{g}.txt', 'w'), stderr=subprocess.STDOUT))
    print(f'frigid: {len(jobs)} molecules, {len(tasks)} tasks on {n_gpu} GPUs, budget {budget / 3600:.2f} h', flush=True)
    t_end = time.time() + budget + 600
    for p in procs:
        try:
            p.wait(timeout=max(1, t_end - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
    gen = {}
    for g in range(n_gpu):
        print(open(ROOT / f'frigid_{g}.txt').read()[-400:], flush=True)
        for m, rows in json.load(open(f'/tmp/code/frigid_{g}.json')).items():
            gen.setdefault(m, []).extend(rows)
    json.dump(gen, open(ROOT / 'frigid.json', 'w'))
    new, n_lists, n_new = [], 0, 0
    for m, text in zip(sub.molecule_id, sub.smiles):
        have, fresh = {_frigid_key(s) for s in text.split(';')}, []
        for s, f, e, n, v in sorted(gen.get(m, []), key=lambda r: -r[4]):
            k = _frigid_key(s)
            if k not in have and v >= FRIGID_MIN_SIM:
                have.add(k); fresh.append(s)
        n_new += len(fresh)
        n_lists += bool(fresh)
        smis = text.split(';')
        new.append(';'.join((smis[:FRIGID_AT - 1] + fresh[:FRIGID_MAX] + smis[FRIGID_AT - 1:])[:25]) if fresh else text)
    sub.assign(smiles=new).to_csv(ROOT / 'submission_frigid.csv', index=False)
    well_formed(ROOT / 'submission_frigid.csv', same_candidates=False)
    shutil.copyfile(ROOT / 'submission_frigid.csv', ROOT / 'submission.csv')
    SUBMITTED = f'{SUBMITTED} + FRIGID at {FRIGID_AT} max {FRIGID_MAX} sim {FRIGID_MIN_SIM}'
    print(f'frigid: {n_new} new structures in {n_lists} lists; submitted {SUBMITTED}', flush=True)
except Exception as e:
    print('frigid skipped, submitted file kept:', repr(e), flush=True)
