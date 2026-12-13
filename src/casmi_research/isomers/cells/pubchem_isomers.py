# Provenance: original.
# %% [markdown]
# ## PubChem structures ranked by MIST, then by simulated spectra (ours)
#
# For molecules without a strong library match (`library_max` below PCSIM_TAU; in the commit run every processed molecule, so
# that the code runs), MIST ranks the PubChem structures of the list's leading formulas (PCSIM_FORMS of them) within the
# precursor window as in the MIST PubChem cell (src/casmi_research/encoders/mist/mist_pubchem.py). Its best PCSIM_K structures, one per InChIKey first
# block, are simulated by ICEBERG (the pipeline's casmi26-iceberg package, run as the pipeline runs it) at the adduct and
# collision energy of each covered spectrum ([M+H]+ and [M+Na]+, positive mode) and ranked by the mean entropy similarity to
# the measured spectra. Molecules go smallest window first, split over the GPUs with one simulator process each, within
# PCSIM_HOURS and never past PCSIM_END hours after the notebook started; whatever is done by then is used. The first PCSIM_N
# simulator-ranked structures that the final list leaves out enter it at rank PCSIM_AT, the list's own candidates from that
# rank on move down, and the list is cut at 25. Any failure keeps the submitted file.
# %%
PCSIM_TAU, PCSIM_K, PCSIM_FORMS, PCSIM_HOURS, PCSIM_END, PCSIM_MIST_SHARE = 0.9, 150, 2, 2.5, 8.25, 0.4
PCSIM_AT, PCSIM_N = 3, 10
PCSIM_CFG = dict(encoders=['msg', 'canopus'], workers=4)
PCSIM_CODE = {}


def _pcs_key(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else s


def _pcs_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    import glob, json
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    T_PCS = time.time()
    t_end = T_PCS + max(0.0, min(PCSIM_HOURS * 3600, PCSIM_END * 3600 - (T_PCS - NB_T0)))
    torch.cuda.empty_cache()
    code = '/tmp/pcsim_code'
    os.makedirs(code, exist_ok=True)
    for name, text in PCSIM_CODE.items():
        open(os.path.join(code, name), 'w', encoding='utf8').write(text)
    sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    ev = pd.read_parquet(ROOT / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib_max = ev.groupby('molecule_id', sort=False).library_max.first().astype(float).to_dict()
    pc = json.load(open(ROOT / 'pc_lists.json'))
    test = pd.read_parquet(COMP / 'test.parquet')
    covered = set(test.molecule_id[(test.ionization_mode == 'positive') & test.adduct.isin(['[M+H]+', '[M+Na]+'])].astype(str))
    pc_mass = np.load(os.path.join(os.path.dirname(sorted(glob.glob('/kaggle/input/**/pc_smiles.npy', recursive=True))[0]), 'pc_mass.npy'), mmap_mode='r')
    jobs = []
    for m, text in zip(sub.molecule_id, sub.smiles):
        forms = []
        for s in text.split(';') if text.count(';') else []:
            mol = Chem.MolFromSmiles(s)
            f = CalcMolFormula(mol) if mol is not None else None
            if f and f not in forms and not set('+-') & set(f):
                forms.append(f)
            if len(forms) == PCSIM_FORMS:
                break
        if forms and m in covered and m in pc and pc[m].get('target') and (lib_max.get(m, 1.0) < PCSIM_TAU or not IS_RERUN):
            t = float(pc[m]['target'])
            jobs.append([m, t, forms, int(np.searchsorted(pc_mass, t * (1 + 1e-5), 'right') - np.searchsorted(pc_mass, t * (1 - 1e-5), 'left'))])
    jobs.sort(key=lambda j: j[3])
    print(f'pcsim: {len(jobs)} molecules, windows {[j[3] for j in jobs][:12]}..., budget {(t_end - T_PCS) / 3600:.2f} h', flush=True)

    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {code!r}); import frigid_gen; frigid_gen.install_site()'], check=True)
    mist_budget = PCSIM_MIST_SHARE * (t_end - time.time())
    json.dump(dict(PCSIM_CFG, top=3 * PCSIM_K, jobs=[j[:3] for j in jobs], test=str(COMP / 'test.parquet'), out=f'{code}/mist.json', budget=mist_budget),
              open(f'{code}/mist_cfg.json', 'w'))
    t0 = time.time()
    try:
        proc = subprocess.run([sys.executable, 'mist_pubchem.py', 'mist_cfg.json'], cwd=code, env=env, capture_output=True, text=True, timeout=mist_budget + 300)
        print(proc.stdout[-1500:], proc.stderr[-1000:] if proc.returncode else '', flush=True)
    except subprocess.TimeoutExpired:
        print('pcsim: MIST stage stopped at its budget', flush=True)
    try:
        mist = json.load(open(f'{code}/mist.json'))
    except Exception as e:
        mist = {}
        print('pcsim: no MIST output', repr(e), flush=True)
    t_mist = time.time() - t0
    cands, cos, lists_now = {}, {}, dict(zip(sub.molecule_id.astype(str), sub.smiles))
    for m, *_ in jobs:
        seen, keep = set(), []
        for s, f, v in mist.get(m, []):
            k = _pcs_key(s)
            if k not in seen:
                seen.add(k); keep.append(s); cos[(m, s)] = v
            if len(keep) == PCSIM_K:
                break
        if keep:
            cands[m] = keep
    print(f'pcsim: MIST ranked {len(mist)} molecules in {t_mist:.0f}s, {sum(map(len, cands.values()))} structures to simulate', flush=True)

    pkg = os.path.dirname(sorted(glob.glob('/kaggle/input/**/casmi26-iceberg/**/ice_runner.py', recursive=True), key=len)[0])
    ice_fuse = _pcs_module('pcsim_fuse', os.path.join(pkg, 'fuse.py'))
    ice_rt = _pcs_module('pcsim_ice_runner', os.path.join(pkg, 'ice_runner.py'))
    site = '/kaggle/working/ice_site'
    if not os.path.exists(os.path.join(site, '.ice_site_ok')):
        site = '/tmp/pcsim_ice_site'
        ice_rt.install_site(pkg, site, print)
    items = ice_fuse.build_ice_input(test, {m: cands[m] for m, *_ in jobs if m in cands})
    gpus = max(1, torch.cuda.device_count())
    budget = t_end - time.time() - 150
    procs = []
    for g in range(gpus):
        wd = f'{code}/ice{g}'
        os.makedirs(wd, exist_ok=True)
        json.dump(items[g::gpus], open(f'{wd}/in.json', 'w'))
        procs.append(subprocess.Popen([sys.executable, os.path.join(pkg, 'ice_runner.py'), pkg, f'{wd}/in.json', f'{wd}/out.json', '--device', 'cuda',
                                       '--budget', str(max(budget, 1.0)), '--site', site, '--threads', '2', '--chunk-jobs', '1500'],
                                      cwd=wd, env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f'{wd}/log.txt', 'w'), stderr=subprocess.STDOUT))
    for p in procs:
        try:
            p.wait(timeout=max(30.0, t_end - time.time() - 30))
        except subprocess.TimeoutExpired:
            p.kill()
    t_ice = time.time() - t0 - t_mist
    ice, metas = {}, []
    for g in range(gpus):
        wd = f'{code}/ice{g}'
        try:
            ice.update(json.load(open(f'{wd}/out.json')))
        except Exception as e:
            print(f'pcsim: gpu {g} output unreadable', repr(e), flush=True)
        metas.append(json.load(open(f'{wd}/out.json.meta.json')) if os.path.exists(f'{wd}/out.json.meta.json') else {})
        print(f'pcsim gpu {g}:', {k: metas[-1].get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred', 'n_pred_fail', 't_load',
                                                                 't_pred', 'pred_per_s', 'seconds', 'max_mem_gb', 'rdkit', 'device')}, flush=True)
        print(open(f'{wd}/log.txt').read()[-1200:], flush=True)
        shutil.copyfile(f'{wd}/log.txt', ROOT / f'pcsim_ice{g}.log')

    merged, n_lists, n_new, n_sim_mols, in_list, detail = [], 0, 0, 0, collections.Counter(), {}
    for m, text in zip(sub.molecule_id, sub.smiles):
        sc = ice.get(m, {})
        ranked = sorted((s for s in cands.get(m, []) if sc.get(s) is not None), key=lambda s: -sc[s])
        fresh = []
        if ranked:
            listed = {k: i + 1 for i, k in reversed(list(enumerate(_pcs_key(s) for s in text.split(';'))))}
            keys = [_pcs_key(s) for s in ranked]
            have = set(listed)
            for s, k in zip(ranked, keys):
                if k not in have and len(fresh) < 25:
                    have.add(k); fresh.append(s)
            n_sim_mols += 1
            in_list[listed.get(keys[0], 0)] += 1
            detail[m] = [[s, cos[(m, s)], sc[s], listed.get(k, 0)] for s, k in zip(ranked, keys)]
        n_new += len(fresh)
        n_lists += bool(fresh)
        old = text.split(';')
        merged.append(';'.join((old[:PCSIM_AT - 1] + fresh[:PCSIM_N] + old[PCSIM_AT - 1:])[:25]) if fresh and PCSIM_AT > 0 else text)
    json.dump(dict(jobs=jobs, detail=detail, metas=metas, t_mist=t_mist, t_ice=t_ice), open(ROOT / 'pcsim.json', 'w'))

    n_pred, n_cand = sum(x.get('n_pred', 0) for x in metas), sum(x.get('n_scored', 0) for x in metas)
    rates = [x.get('pred_per_s') for x in metas]
    per_cand = []
    for it in ice_fuse.build_ice_input(test, {m: ['C'] for m in test.molecule_id.astype(str).unique()}):
        conds = {(sp['adduct'], ice_rt.instr_token(sp), ice_rt.ce_bucket(ice_rt.spectrum_ce(sp))) for sp in it['spectra']}
        if conds:
            per_cand.append(sum(1 if np.isfinite(c[2]) else len(ice_rt.SUM_CE) for c in conds))
    per_cand_all = float(np.mean(per_cand)) if per_cand else float('nan')
    gpu_rate = sum(r for r in rates if r) or float('nan')
    load = max([x.get('t_load', 0) for x in metas] + [0])
    mist_per_mol = t_mist / max(len(mist), 1)
    for n_hidden in (200, 250):
        sim_s = n_hidden * PCSIM_K * per_cand_all / gpu_rate + load
        print(f'pcsim projection, {n_hidden} weak-library molecules at K={PCSIM_K}: MIST {n_hidden * mist_per_mol / 60:.0f} min + simulation '
              f'{sim_s / 60:.0f} min on {gpus} GPU(s) = {(n_hidden * mist_per_mol + sim_s) / 3600:.2f} h (budget {PCSIM_HOURS} h)', flush=True)
    print(f'pcsim measured: {len(cands)} molecules sent, {n_sim_mols} simulated, {n_cand} structures scored, {n_pred} predictions '
          f'({n_pred / max(n_cand, 1):.2f} per structure here, {per_cand_all:.2f} over all covered test molecules), '
          f'{[r for r in rates]} predictions/s per GPU, MIST {mist_per_mol:.1f} s per molecule, simulation stage {t_ice:.0f}s wall', flush=True)
    print('pcsim: final-list rank of the simulator\'s best structure (0 = not in the list):', dict(sorted(in_list.items())), flush=True)

    if PCSIM_AT > 0:
        sub.assign(smiles=merged).to_csv(ROOT / 'submission_pcsim.csv', index=False)
        well_formed(ROOT / 'submission_pcsim.csv', same_candidates=False)
        shutil.copyfile(ROOT / 'submission_pcsim.csv', ROOT / 'submission.csv')
        n_moved = sum(a != b for a, b in zip(merged, sub.smiles))
        SUBMITTED = f'{SUBMITTED} + PubChem MIST-ICEBERG insertion (up to {PCSIM_N} at rank {PCSIM_AT}, {n_moved} lists changed)'
    print(f'pcsim: {n_new} new structures in {n_lists} lists; submitted {SUBMITTED}; {(time.time() - T_PCS) / 60:.1f} min, '
          f'{(time.time() - NB_T0) / 3600:.2f} h since notebook start', flush=True)
except Exception as e:
    import traceback
    print('pcsim skipped, submitted file kept:', repr(e), traceback.format_exc()[-1500:], flush=True)
