# Provenance: original.
# %% [markdown]
# ## Contrastive spectrum–structure scores (ours)
#
# Each model embeds a spectrum and a candidate fingerprint in one space; a candidate's score is the cosine between
# the molecule's mean spectrum embedding and its embedding, averaged over the models.
# %%
import glob, sys, subprocess, numpy as np, pandas as pd, torch
from numba import njit, prange
try:
    from rdkit import Chem
except ImportError:
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
           if f'cp{sys.version_info.major}{sys.version_info.minor}-' in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    from rdkit import Chem
