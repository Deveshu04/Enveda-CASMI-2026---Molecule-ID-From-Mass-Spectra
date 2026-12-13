# Provenance: original.
# %% [markdown]
# ## Forward-simulator re-scoring of isomers
#
# ICEBERG and GLACIER (ms-pred, MassSpecGym checkpoints) predict each top candidate's spectrum at the query's adduct
# and collision energy; the entropy similarity to the observed spectra re-orders candidates that share a molecular
# formula: fused = z(ranker) + λ·z(ICEBERG) + λ·z(GLACIER), within the group and its original slots. Both cover
# positive [M+H]+ / [M+Na]+ spectra and need a GPU; without one the ranker order is kept.
# %%
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

def formula(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else smi

SIM_LAM, SIM_TOP = 0.5, 60
pkg = glob.glob('/kaggle/input/**/ice_runner.py', recursive=True)
if torch.cuda.is_available() and pkg:
    ICE_PKG = os.path.dirname(min(pkg, key=len))
    GL_PKG = os.path.dirname(min(glob.glob('/kaggle/input/**/gl_runner.py', recursive=True), key=len))
    sys.path[:0] = [ICE_PKG, GL_PKG]
    import fuse as ice_fuse, gl_fuse
    torch.cuda.empty_cache()
    test_df = pd.read_parquet(TEST)
    order = sorted(RANKED, key=lambda m: -len(RANKED[m][0]))
    items = ice_fuse.build_ice_input(test_df, {m: RANKED[m][0][:SIM_TOP] for m in order})
    items = [it for it in items if it['spectra']]
    log(f'simulators: {len(items)} molecules with covered spectra')
    ICE = ice_fuse.run_ice(ICE_PKG, items, workdir='/tmp/ice_work', device='cuda', budget_s=2700,
                           site='/tmp/ice_site')
    GL = gl_fuse.run_gl(GL_PKG, items, workdir='/tmp/gl_work', device='cuda', budget_s=2400,
                        site='/tmp/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
    log(f'ICEBERG scored {sum(any(v is not None for v in d.values()) for d in ICE.values())} molecules, '
        f'GLACIER {sum(any(v is not None for v in d.values()) for d in GL.values())}')
    for m, (smis, keys, sc) in RANKED.items():
        forms = [formula(x) for x in smis]
        perm = gl_fuse.rerank_multi(smis, keys, sc, forms, [ICE.get(m, {}), GL.get(m, {})], [SIM_LAM, SIM_LAM], top_n=SIM_TOP)
        RANKED[m] = ([smis[i] for i in perm], [keys[i] for i in perm], [sc[i] for i in perm])
else:
    log('simulators skipped (no GPU or packages)')

# %%
ids = pd.read_csv(SAMPLE).molecule_id
sub = pd.DataFrame({'molecule_id': ids, 'smiles': [';'.join(RANKED[m][0][:25]) if m in RANKED and RANKED[m][0] else 'CCO' for m in ids]})
sub.to_csv('submission.csv', index=False)
log(f'submission written: {len(sub)} molecules, mean guesses {sub.smiles.str.count(";").add(1).mean():.1f}')
