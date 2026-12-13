# Provenance: original.
# %% [markdown]
# # CASMI 2026 — retrieval + learned re-ranking
#
# Every scored molecule is matched against a candidate pool (train structures + COCONUT) restricted
# by neutral mass. Candidates are scored from two spectral evidence channels and re-ranked by a
# LightGBM lambdarank model trained on held-out simulations of the test setting:
#
# * **library match** — modified cosine between the query and library consensus spectra
# * **analog propagation** — a candidate inherits the spectral similarity of its structural neighbours
#
# %%
import os, re, glob, sys, time, subprocess, pickle
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange

T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

ON_KAGGLE = os.path.exists('/kaggle/input')
def find(name, root='/kaggle/input' if ON_KAGGLE else 'data'):
    hits = glob.glob(f'{root}/**/{name}', recursive=True)
    if not hits: raise FileNotFoundError(name)
    return min(hits, key=len)

try:
    from rdkit import Chem, RDLogger
except ImportError:
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
           if f'cp{sys.version_info.major}{sys.version_info.minor}-' in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

