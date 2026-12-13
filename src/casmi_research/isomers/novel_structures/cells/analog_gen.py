# Provenance: original.
# %% [markdown]
# ## Biosynthetic derivatives of contrastive parents (novel structures)
#
# A structure in no database is often one or two common biosynthetic steps (hydroxylation, methylation, glycosylation,
# acylation, prenylation, sulfation, redox) away from a known one. Parents are known structures whose mass differs
# from the query's neutral mass by such steps; the products whose exact mass matches the query within tolerance are
# the candidates.
# %%
import itertools, subprocess, sys
try:
    from rdkit import Chem
except ImportError:
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
           if f'cp{sys.version_info.major}{sys.version_info.minor}-' in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

MONO = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100, 'Cl': 34.96885268}
_HEX, _PEN, _DHX, _GLA = 'C1OC(CO)C(O)C(O)C1O', 'C1OCC(O)C(O)C1O', 'C1OC(C)C(O)C(O)C1O', 'C1OC(C(=O)O)C(O)C(O)C1O'
_OH = '[OX2H1;!$(OC=O):1]'
TRANSFORMS = {
    'hydroxy_ar': ('[cH:1]>>[c:1]O', dict(O=1)),
    'hydroxy_al': ('[CX4;H1,H2,H3;!$(C[O,N,S]):1]>>[C:1]O', dict(O=1)),
    'methyl_O': (_OH + '>>[O:1]C', dict(C=1, H=2)),
    'methyl_N': ('[NX3;H1,H2;!$(NC=O):1]>>[N:1]C', dict(C=1, H=2)),
    'methyl_ar': ('[cH:1]>>[c:1]C', dict(C=1, H=2)),
    'methoxy_ar': ('[cH:1]>>[c:1]OC', dict(C=1, H=2, O=1)),
    'acetyl_O': (_OH + '>>[O:1]C(C)=O', dict(C=2, H=2, O=1)),
    'acetyl_N': ('[NX3;H1,H2;!$(NC=O):1]>>[N:1]C(C)=O', dict(C=2, H=2, O=1)),
    'hexose_O': (_OH + '>>[O:1]' + _HEX, dict(C=6, H=10, O=5)),
    'pentose_O': (_OH + '>>[O:1]' + _PEN, dict(C=5, H=8, O=4)),
    'deoxyhexose_O': (_OH + '>>[O:1]' + _DHX, dict(C=6, H=10, O=4)),
    'glucuronide_O': (_OH + '>>[O:1]' + _GLA, dict(C=6, H=8, O=6)),
    'hexose_C': ('[cH:1]>>[c:1]' + _HEX, dict(C=6, H=10, O=5)),
    'sulfate_O': (_OH + '>>[O:1]S(=O)(=O)O', dict(S=1, O=3)),
    'prenyl_ar': ('[cH:1]>>[c:1]CC=C(C)C', dict(C=5, H=8)),
    'prenyl_O': ('[OX2H1;$(Oc):1]>>[O:1]CC=C(C)C', dict(C=5, H=8)),
    'malonyl_O': (_OH + '>>[O:1]C(=O)CC(=O)O', dict(C=3, H=2, O=3)),
    'coumaroyl_O': (_OH + '>>[O:1]C(=O)C=Cc1ccc(O)cc1', dict(C=9, H=6, O=2)),
    'caffeoyl_O': (_OH + '>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1', dict(C=9, H=6, O=3)),
    'feruloyl_O': (_OH + '>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1', dict(C=10, H=8, O=3)),
    'galloyl_O': (_OH + '>>[O:1]C(=O)c1cc(O)c(O)c(O)c1', dict(C=7, H=4, O=4)),
    'carboxy_ar': ('[cH:1]>>[c:1]C(=O)O', dict(C=1, O=2)),
    'amino_ar': ('[cH:1]>>[c:1]N', dict(N=1, H=1)),
    'chloro_ar': ('[cH:1]>>[c:1]Cl', dict(Cl=1, H=-1)),
    'reduce_CC': ('[C:1]=[C:2]>>[C:1][C:2]', dict(H=2)),
    'reduce_CO': ('[#6:3][CX3:1](=[O:2])[#6:4]>>[#6:3][C:1]([O:2])[#6:4]', dict(H=2)),
    'oxidize_CC': ('[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[C:1]=[C:2]', dict(H=-2)),
    'oxidize_CO': ('[CX4;H1:1][OX2H1:2]>>[C:1]=[O:2]', dict(H=-2)),
    'demethyl_O': ('[O:1][CH3]>>[O:1]', dict(C=-1, H=-2)),
    'demethyl_N': ('[N:1][CH3]>>[N:1]', dict(C=-1, H=-2)),
    'dehydroxy_ar': ('[c:1][OH]>>[c:1]', dict(O=-1)),
    'dehydroxy_al': ('[CX4:1][OH]>>[C:1]', dict(O=-1)),
    'deacetyl_O': ('[O:1]C(=O)[CH3]>>[O:1]', dict(C=-2, H=-2, O=-1)),
    'dehexose': ('[O:1]' + _HEX + '>>[O:1]', dict(C=-6, H=-10, O=-5)),
    'depentose': ('[O:1]' + _PEN + '>>[O:1]', dict(C=-5, H=-8, O=-4)),
    'dedeoxyhexose': ('[O:1]' + _DHX + '>>[O:1]', dict(C=-6, H=-10, O=-4)),
    'deglucuronide': ('[O:1]' + _GLA + '>>[O:1]', dict(C=-6, H=-8, O=-6)),
    'desulfate': ('[O:1]S(=O)(=O)[OH]>>[O:1]', dict(S=-1, O=-3)),
    'deprenyl': ('[c:1]CC=C(C)C>>[c:1]', dict(C=-5, H=-8)),
    'decarboxy': ('[#6:1]C(=O)[OH]>>[#6:1]', dict(C=-1, O=-2)),
    'demethoxy': ('[c:1]O[CH3]>>[c:1]', dict(C=-1, H=-2, O=-1)),
}
_RXN = {}
STEP_MASS = {n: sum(MONO[e] * k for e, k in d.items()) for n, (_, d) in TRANSFORMS.items()}
COMBOS = [((n,), m) for n, m in STEP_MASS.items()] + \
         [((a, b), STEP_MASS[a] + STEP_MASS[b]) for a, b in itertools.combinations_with_replacement(STEP_MASS, 2)]
COMBO_MASS = np.sort(np.array([m for _, m in COMBOS]))


def _apply(mol, name, cap):
    if name not in _RXN: _RXN[name] = AllChem.ReactionFromSmarts(TRANSFORMS[name][0])
    out, seen = [], set()
    try:
        prods = _RXN[name].RunReactants((mol,))
    except Exception:
        return out
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m); s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s not in seen:
            seen.add(s); out.append(m)
            if len(out) >= cap: break
    return out


def delta_matches(delta, tol):
    """Boolean mask: which mass differences can be bridged by one or two transformations."""
    j = np.clip(np.searchsorted(COMBO_MASS, delta), 1, len(COMBO_MASS) - 1)
    return np.minimum(np.abs(COMBO_MASS[j] - delta), np.abs(COMBO_MASS[j - 1] - delta)) <= tol


def derivatives(smiles, target, tol, max_products=300, budget=800):
    """Products of one or two transformations of `smiles` whose exact mass is within tol of `target`."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return []
    delta = target - Descriptors.ExactMolWt(mol)
    out = {}
    for combo, m in COMBOS:
        if abs(m - delta) > tol: continue
        mols = [mol]
        for depth, name in enumerate(combo):
            nxt = []
            for x in mols[:24]:
                nxt.extend(_apply(x, name, 32 if depth == 0 else 16)); budget -= 1
            mols = nxt
            if not mols or budget <= 0: break
        for x in mols:
            s = Chem.MolToSmiles(x)
            if s != smiles and s not in out and abs(Descriptors.ExactMolWt(x) - target) <= tol:
                out[s] = combo
        if len(out) >= max_products or budget <= 0: break
    return list(out)[:max_products]
