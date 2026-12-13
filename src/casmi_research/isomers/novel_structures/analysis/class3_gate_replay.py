"""Provenance: original.

Replay insertion rules for the contrastive analogue channel on class3_gate.json.

Database situation: the answer is one of the window structures. Novel situation: it is not, and it can only come
from the channel. Window and generated structures are merged by contrastive score, with generated structures
penalised by delta; at most n_max of them enter the 25-list. MRR@25 per situation, and the mix that a given class-3
share implies.
"""
import sys, json, numpy as np

D = json.load(open(sys.argv[1]))


def rr(truth, window, gen, delta, n_max):
    g = sorted(gen, reverse=True)[:n_max]
    allc = [(s, 0) for s in window] + [(s - delta, 1) for s in g]
    t_s, t_gen = truth
    if t_s is None: return 0.0
    above = sum(1 for s, src in allc if s > (t_s - delta if t_gen else t_s))
    return 1 / (above + 1) if above < 25 else 0.0


def evaluate(delta, n_max):
    db, nov = [], []
    for m in D:
        win = [s for _, s in m['window']]; gen = [g[1] for g in m['generated']]
        db.append(rr((m['truth_score'], False), win, gen, delta, n_max))
        nov.append(rr((m['truth_score'] if m['truth_generated'] else None, True), win, gen, delta, n_max))
    return np.mean(db), np.mean(nov)


base_db, _ = evaluate(np.inf, 0)
print(f'{len(D)} molecules; truth generated {np.mean([m["truth_generated"] for m in D]):.3f}; '
      f'window size median {np.median([len(m["window"]) for m in D]):.0f}; generated median {np.median([len(m["generated"]) for m in D]):.0f}')
print(f'no channel: database MRR {base_db:.3f}, novel MRR 0.000')
print(f'{"delta":>6} {"n_max":>5} {"database":>9} {"novel":>7}   mix 20% / 35% / 50% novel')
for n_max in (3, 5, 10, 25):
    for delta in (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15):
        a, b = evaluate(delta, n_max)
        mix = [(1 - f) * a + f * b for f in (0.2, 0.35, 0.5)]
        print(f'{delta:6.2f} {n_max:5d} {a:9.3f} {b:7.3f}   ' + ' / '.join(f'{x:.3f}' for x in mix)
              + '   (no channel ' + ' / '.join(f'{(1 - f) * base_db:.3f}' for f in (0.2, 0.35, 0.5)) + ')')
