"""Provenance: original.

Ordering of the generated structures: own contrastive score alone, or with the evidence of the parents that
produced them (best parent score, number of parents), on the molecules whose answer was generated.

    python src/casmi_research/isomers/novel_structures/analysis/class3_rerank.py <class3_gate_own.json>
"""
import sys, json, numpy as np

D = [m for m in json.load(open(sys.argv[1])) if m['truth_generated']]


def ranks(a, b):
    out = []
    for m in D:
        t = m['truth_score'] + a * m['truth_parent'][0] + b * np.log(m['truth_parent'][1])
        g = [s + a * p + b * np.log(n) for _, s, p, n in m['generated']]
        out.append(1 + sum(x > t for x in g))
    return np.array(out)


print(f'{len(D)} molecules with the answer generated')
for a in (0.0, 0.25, 0.5, 1.0):
    for b in (0.0, 0.01, 0.02, 0.05):
        r = ranks(a, b)
        print(f'parent {a:4.2f} count {b:4.2f}: top1 {np.mean(r == 1):.3f} top3 {np.mean(r <= 3):.3f} MRR@25 {np.mean(np.where(r <= 25, 1 / r, 0)):.3f}')
