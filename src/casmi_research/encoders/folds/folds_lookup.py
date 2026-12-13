"""Provenance: original.

Cluster key and fold of any structure, from the dataset your-username/casmi26-folds (format: docs/03-contrastive-encoders.md).

    from folds_lookup import FoldMap
    fm = FoldMap('/kaggle/input/casmi26-folds')
    fm.cluster(smiles)            # 'S:<generic scaffold of the cluster centroid>', 'A:<key>' (acyclic) or 'X:<key>'
    fm.fold(smiles)               # crc32(cluster) % 5
    fm.cluster_many(smiles_list)  # list of keys

A structure in the table (by RDKit InChIKey first block, or a training inchikey14) gets its stored cluster. Otherwise its
generic Murcko scaffold: a scaffold in the table gives that scaffold's cluster; an unknown scaffold joins the most similar
scaffold centroid with Morgan r2 2048 Tanimoto >= 0.6, else it is a cluster of its own ('S:' + its scaffold). An acyclic
structure joins the most similar acyclic centroid with Tanimoto >= 0.6, else 'A:' + its key.
"""
import os, zlib
import numpy as np

NFOLD, NINNER, T_CLUSTER, T_NEAR, FP_BITS = 5, 10, 0.6, 0.8, 2048


def fold_of(cluster):
    return zlib.crc32(cluster.encode()) % NFOLD


def inner_of(cluster):
    return zlib.crc32(('inner:' + cluster).encode()) % NINNER == 0


def mol_of(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    return Chem.MolFromSmiles(smiles) if smiles else None


def key_of(m):
    from rdkit import Chem
    try:
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else ''
    except Exception:
        return ''


def scaffold_of(m):
    """(generic Murcko scaffold SMILES or '' when acyclic, the mol fingerprinted for it or None)."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        core = MurckoScaffold.GetScaffoldForMol(m)
    except Exception:
        return 'M:' + Chem.MolToSmiles(m), m
    if core.GetNumAtoms() == 0:
        return '', None
    try:
        g = MurckoScaffold.MakeScaffoldGeneric(core)
        s = Chem.MolToSmiles(g)
        g2 = Chem.MolFromSmiles(s)
        if g2 is not None:
            return s, g2
    except Exception:
        pass
    return 'M:' + Chem.MolToSmiles(core), core


_GEN = None


def morgan(m):
    """Morgan radius 2, 2048 bits, packed into 32 uint64 words."""
    global _GEN
    if _GEN is None:
        from rdkit.Chem import rdFingerprintGenerator
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    return np.packbits(_GEN.GetFingerprintAsNumPy(m).astype(np.uint8)).view(np.uint64)


POPC8 = np.array([bin(i).count('1') for i in range(256)], np.uint16)


def tanimoto_many(fp, block, block_pc=None):
    """Tanimoto of one packed fingerprint against a block of them (rows of uint64 words)."""
    a, b = fp.view(np.uint8), block.view(np.uint8).reshape(len(block), -1)
    inter = POPC8[b & a].sum(1, dtype=np.int64)
    union = (POPC8[b].sum(1, dtype=np.int64) if block_pc is None else block_pc) + int(POPC8[a].sum()) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


class FoldMap:
    def __init__(self, folder):
        import pandas as pd
        s = pd.read_parquet(os.path.join(folder, 'structures.parquet'), columns=['key', 'inchikey14', 'cluster'])
        self.by_key = dict(zip(s.key, s.cluster))
        tr = s[s.inchikey14 != '']
        self.by_key.update(zip(tr.inchikey14, tr.cluster))
        sc = pd.read_parquet(os.path.join(folder, 'scaffolds.parquet'), columns=['scaffold', 'cluster'])
        self.by_scaffold = dict(zip(sc.scaffold, sc.cluster))
        z = np.load(os.path.join(folder, 'centroids.npz'))
        fp, ccl, kind = z['fp'].reshape(len(z['cluster']), -1), z['cluster'], z['kind']
        self.cent = {}
        for k in ('S', 'A'):
            sel = kind == k
            self.cent[k] = (np.ascontiguousarray(fp[sel]), POPC8[fp[sel]].sum(1, dtype=np.int64), ccl[sel])

    def _nearest(self, fp, kind, fallback):
        block, pc, names = self.cent[kind]
        if not len(names):
            return fallback
        t = tanimoto_many(fp, block, pc)
        i = int(t.argmax())
        return str(names[i]) if t[i] >= T_CLUSTER else fallback

    def cluster(self, smiles=None, mol=None, key=None):
        m = mol if mol is not None else mol_of(smiles)
        if key is None:
            key = key_of(m) if m is not None else ''
        if key and key in self.by_key:
            return self.by_key[key]
        if m is None:
            return 'X:' + (key or (smiles or ''))
        sc, sm = scaffold_of(m)
        if sc:
            if sc in self.by_scaffold:
                return self.by_scaffold[sc]
            return self._nearest(morgan(sm), 'S', 'S:' + sc)
        return self._nearest(morgan(m), 'A', 'A:' + key)

    def cluster_many(self, smiles):
        return [self.cluster(s) for s in smiles]

    def fold(self, smiles=None, mol=None, key=None):
        return fold_of(self.cluster(smiles, mol, key))
