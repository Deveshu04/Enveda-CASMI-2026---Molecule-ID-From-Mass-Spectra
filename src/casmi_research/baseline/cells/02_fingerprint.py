# Provenance: original.
# %% [markdown]
# ## Molecular fingerprint
#
# The network predicts, and candidates are scored on, Morgan r2, Morgan r3, atom-pair and topological-torsion
# fingerprints (2048 bits each).
# %%
from rdkit.Chem import rdFingerprintGenerator

FP_BITS = 4 * 2048
_GENS = None

def fingerprint(m):
    global _GENS
    if _GENS is None:
        _GENS = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
                 rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048),
                 rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
                 rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)]
    return np.packbits(np.concatenate([g.GetFingerprintAsNumPy(m) for g in _GENS]).astype(np.uint8)).tobytes()
