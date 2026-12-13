"""Provenance: original.

Arm b's rule (four neural scorers agree, fused margin of the six scores > t) on bench_r1: the threshold, how often it
fires when the answer is missing from the list, and what a cap of 15 lists leaves of it.

    python src/casmi_research/benchmark/swap_threshold.py runs/bench_r1/bench_r1.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location('bench', Path(__file__).with_name('bench_r1_analysis.py'))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

COLS, W, AGREE = list(B.PROD6), list(B.PROD6.values()), [2, 3, 4, 5]
LISTS = dict(right=62 / 127, second=8 / 127, missing=50 / 127)


def absent(M):
    """Best agreed margin over the decoy leader when the truth is taken out of the list."""
    R = []
    for m in M:
        s = m['Z'] @ np.asarray(W)
        c = [i for i in m['pool'] if i not in (m['t'], m['decoy']) and (m['Z'][i, AGREE] > m['Z'][m['decoy'], AGREE]).all()]
        R.append(max((s[i] for i in c), default=-np.inf) - s[m['decoy']] if c else -np.inf)
    return np.array(R)


def main(path):
    df = pd.read_csv(path)
    df['truth'] = df.truth.astype(bool)
    M = B.molecules(df, COLS)
    rng = np.random.default_rng(0)
    for name, keep in (('enveda-180', lambda x: x == 'enveda-180'), ('enveda-np-examples', lambda x: x == 'enveda-np-examples'),
                       ('both', lambda x: x.startswith('enveda'))):
        S = [m for m in M if keep(m['lib'])]
        R, A = B.margins(S, W, AGREE), absent(S)
        print(f'\n== {name}: {len(S)} molecules')
        for t in (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            v, h, f = B.net(R, t)
            a = np.mean(A > t)
            wrong = np.mean((R[:, 1] > t) & (R[:, 2] == 0))
            fires = 400 * (LISTS['right'] * f + LISTS['second'] * (h + wrong) + LISTS['missing'] * a)
            print(f'   t {t:4.2f}  net {v:+.2f}  h {h:.3f}  f {f:.4f}  fires when missing {a:.3f}  expected fires of 400: {fires:5.1f}')
        hits, losses = [], []
        for _ in range(400):
            kind = rng.choice(3, size=127, p=[LISTS['right'], LISTS['second'], LISTS['missing'] + 7 / 127])
            pick = rng.integers(0, len(S), 127)
            kind4, pick4 = np.r_[kind, rng.choice(3, size=273, p=[LISTS['right'], LISTS['second'], LISTS['missing'] + 7 / 127])], np.r_[pick, rng.integers(0, len(S), 273)]
            mg = np.where(kind4 == 0, R[pick4, 0], np.where(kind4 == 1, R[pick4, 1], A[pick4]))
            top = [i for i in np.argsort(-mg)[:15] if mg[i] > 0]
            hits.append(sum(kind4[i] == 1 and R[pick4[i], 2] > 0 and i < 127 for i in top))
            losses.append(sum(kind4[i] == 0 and i < 127 for i in top))
        print(f'   cap 15: expected answers lifted to rank 1 in the scored subset {np.mean(hits):.2f}, right leaders displaced {np.mean(losses):.2f}')


if __name__ == '__main__':
    main(sys.argv[1])
