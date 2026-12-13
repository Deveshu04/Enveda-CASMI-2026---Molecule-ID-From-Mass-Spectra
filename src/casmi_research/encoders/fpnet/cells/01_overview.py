# Provenance: original.
# %% [markdown]
# # CASMI 2026 — spectrum → fingerprint network (training)
#
# Trains the fingerprint predictor used by the retrieval ranker. Structures that fall into the
# validation fold (`crc32(inchikey14) % 40 == 0`) or belong to `enveda-np-examples` are never trained on,
# so the ranker can be validated on molecules the network has not seen.
# %%
import os, glob, time, zlib, json
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from multiprocessing import Pool
from numba import njit, prange

T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.0f}s]', *a, flush=True)

TRAIN = glob.glob('/kaggle/input/**/train.parquet', recursive=True)[0]
BUDGET = float(os.environ.get('BUDGET_H', 2.5)) * 3600
BATCH, LR = 512, 4e-4

